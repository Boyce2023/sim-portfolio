# V23 大 QMT 半自动执行器三轮魔鬼审计与终审验收报告

`总结论：第十五轮独立冷眼总审（Round 15 Zero-Defect Convergence Auditor）全量复核第十四轮 1 项改动（R14-P1-1：_inspect_live_buy_commit_cash 与 basket_ref_avail），确认 ciccwm_etf_smoke_test_v1.py（509 行，21,457 字节）连续七轮保持 0 新缺陷；但在《反攻》多股篮子与单票 57/54 解冻滞后及全 3 腿重启 53 退回现金守恒路径上新揪出并当场修平 1 项真实 P1 实盘缺陷（R15-P1-1：m_dAvailable 解冻滞后 1 秒且账户有凑手零头时误锁缩水预算并下 10% 残废小单，及全 3 腿重启后 53 退回现金先于 57 导致重试腿超 1/3 越权加仓）；同步补充 R15_01 与 R15_02 回归单测，目前 v23_bigqmt_semi_auto_executor.py（3,403 行，149,350 字节）、ciccwm_etf_smoke_test_v1.py（509 行，21,457 字节）与 test_v23_executor_suite.py（4,296 行）通过全部 121 项单测（121/121 PASS）且 GBK/Py3.6.8 AST/ruff 全门禁全绿，按铁律回报 FOUND 1 BUG -> NEED ROUND 16 CONVERGENCE。`

> 终审对象：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（中金财富大 QMT Python 3.6.8 内置执行器）；基准文档：[strategy_astock.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/strategy_astock.md)、[V23_QMT_EXECUTOR_FULL_AUDIT.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/V23_QMT_EXECUTOR_FULL_AUDIT.md)、[round2_microstructure_audit.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/round2_microstructure_audit.md)；全回归套件：[test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)。

## 一、三轮缺陷总台账（共揪出并修平 `33` 项：`17` P0 + `12` P1 + `4` P2）

### 1. Round 1（初版审计与 `v23` 架构重构：`15` 项 = `6 P0 + 5 P1 + 4 P2`）

| 编号 | 级别 | 核心根因 | 落地修法 | 验收状态 |
|---|---|---|---|---|
| `P0.1` | P0 | 异步 `passorder` 后盲目置 `sent=True`，`09:26` 预埋触 2% 笼子拒单后永久锁死 | 默认 `BUY_OPEN_PRE_BURY=False` 改 `09:30` 按实时卖一发单；保留 `True` 模式并增 `57/54` 2 秒复核自动重发（上限 2 次） | 已修补验证（`R_P0_1a/b/c`） |
| `P0.2` | P0 | 高开越过 `SELL_PRE_LIMIT_TP_PX` 超 `1.84%` 时 `floor_ok=False` 整天静默漏单 | 非一字涨停且 `ref_p >= SELL_PRE_LIMIT_TP_PX` 时立刻按 2% 卖笼子底格止盈兑现；封死一字涨停则抱至开板 | 已修补验证（`R_P0_2`） |
| `P0.3` | P0 | `14:56:48` 先撤 `TP_TAG` 后因 `14:56:50` 截止线丢单；`DRY_RUN` 缺第 2 步日志 | 对首次发单 `sell_attempts==0` 放行至 `14:59:58`；未解冻持续补撤 `TP_TAG`；补齐 `DRY_RUN` 演练日志 | 已修补验证（`R_P0_3a/b/c`） |
| `P0.4` | P0 | 一进二 `10:30` VWAP 写成 15 分钟连续误斩；`14:55` 真阳免死一次性锁死不防跳水 | `10:30` 改状态锁单次快照；`KEEP_TRUE_YANG` 与 `DROP_1_5` 持续盯盘至 `14:56:35`，`14:56:40` 才锁留仓 | 已修补验证（`R_P0_4a/b`） |
| `P0.5` | P0 | 科创板 `688/689` 买单按 `100` 股起买引发交易所 `>=200` 股废单锁死 | `_calc_buy_shares` 与 `_send_order` 强制 `688/689` `>=200` 股（`200` 到 `299` 股准买 `200` 股），并加手续费缓冲 | 已修补验证（`R_P0_5`, `C12`） |
| `P0.6` | P0 | 缺乏多股篮子数据结构，完全不支持 V23.0 第 8 策略《反攻》 | 新增 `BUY_MODE="BASKET"` 与 `SELL_BASKET`（`OPEN_CLEAR` / `CLOSE_CLEAR`），实现 Top 3 `1/3` 等权买与让路清仓 | 已修补验证（`R_P0_6a/b/c`） |
| `P1.1` | P1 | `14:30` 炸板抢跑仅查日内 `high>=zt`，未核验 `10:30` 是否封死 | 在 `10:30` 快照同步记录 `zt_at_1030`，默认仅 `zt_at_1030==True` 触发 `14:30` 炸板抢跑 | 已修补验证（`R_P1_1`） |
| `P1.2` | P1 | `_cancel_orders` 漏掉部成 `55` 与未报 `48`，导致部分成交余股冻结漏撤 | `_CANCELABLE_STATUSES` 扩充为 `(48, 49, 50, 52, 55)` 全覆 | 已修补验证（`R_P1_2`） |
| `P1.3` | P1 | `OPEN_DIRECT` 漏填开盘参考价退回涨停价盲扫 | `BUY_OPEN_REF_PX<=0` 硬拦截拒单（不退回涨停），明确 `+3.5%` / `+0.5%` 容忍上限 | 已修补验证（`R_P1_3`） |
| `P1.4` | P1 | 换仓等待未覆盖盘中卖点；真阳免死跨策略条件过严 | 任意 `SELL_CODE` / `SELL_BASKET` 持仓均锁买；细化高标 `PURE_YANG`、连板 `BOARD_YANG`、一进二 `PCT_ONLY` | 已修补验证（`R_P1_4a/b`） |
| `P1.5` | P1 | `BUY_CANCEL_HHMM` 易忘改；`SELL_ZT_PX=0` 时一字涨停保护失效 | 策略自动推导撤单时间（`1130`/`1030`/`1455`）与由昨收自动推导涨跌停价 | 已修补验证（`R_P1_5`） |
| `P2.1` | P2 | Python 内置 `round()` 银行家舍入致 `.xx5` 跌停价算少 `0.01` 元 | 全面替换 `_round2` 标准四舍五入（`math.floor(x*100+0.5+1e-9)/100`） | 已修补验证（`R2_01`/`R_P2_1_2`） |
| `P2.2` | P2 | `_is_sealed_dt` 未校验 `ask1>0`，空快照误判封死跌停 | 强制核验 `last_px>0` 与 `ask1>0` 且 `ask1<=dt+0.005` 与 `bid1_vol<=0` | 已修补验证（`R_P2_1_2`） |
| `P2.3` | P2 | 卖单 `57` 废单干等 `12` 秒才追卖 | 检测 `SELL_TAG` 新增 `57` 废单次秒立刻重发（最多 3 次） | 已修补验证（`R_P2_3`） |
| `P2.4` | P2 | 卖旧换新持仓清零与可用资金到账存在 `1` 到 `4` 秒微竞态 | 核对预计回笼资金到账或等待结算缓冲再开新单 | 已修补验证（`R_P2_4`） |

### 2. Round 2（微观结构与柜台订单流审计：`10` 项 = `5 R2 P0 + 5 R2 P1`）

| 编号 | 级别 | 核心根因 | 落地修法 | 验收状态 |
|---|---|---|---|---|
| `R2 P0 1` | P0 | `SELL_GUARD_START_HHMM` 默认 `1345` 误杀其余 6 路非连板策略 | `13:45` 护利分支硬锁仅 `s_2to3` / `s_3to4` / `s_4to5` 生效，其余自动屏蔽并单次提示 | 已修补验证（`R2_11`） |
| `R2 P0 2` | P0 | 买单部成 `55` 后误置 `done=True`，致 `10:30` / `11:30` 过点漏撤余股 | `_check_buy_slot_health` 确认已无活跃委托才置 `done=True`；`ORDER` 空表延迟绝不盲重发 | 已修补验证（`R2_05`, `R2_06`） |
| `R2 P0 3` | P0 | 盘中重启丢管活买单、《反攻》已买 `2/3` 后预算二次缩水、在途卖单失管 | 重启精确区分活跃接管（`done=False`）与已成拦截；按未买腿重算总额；恢复 `tick['high']` 与在途卖单 | 已修补验证（`R2_09`, `R2_14`） |
| `R2 P0 4` | P0 | 《反攻》同秒 3 腿并发异步 `m_dAvailable` 滞后致超买，且 `0.1%` 缓冲不够券商 `0.3%` 预冻结 | 引入 `committed_cash` 与 `basket_ref_avail` 本地扣减；手续费缓冲提至 `max(10.0, avail*0.003)` | 已修补验证（`R2_08`） |
| `R2 P0 5` | P0 | `14:57` 至 `15:00` 收盘集合竞价禁撤期死循环调 `cancel()` 且仍按 `2%` 笼子报废单 | `_cancel_orders` 于 `14:57` 至 `15:00` 硬禁撤单；状态机停撤并按 `dt_floor` 无笼子报收盘集合竞价 | 已修补验证（`R2_03`, `R2_14`） |
| `R2 P1 1` | P1 | 卖单笼子缺 `bid1` 未退回 `ask1`、`1.80/3.20` 低价笼子与盘口含 `None` 抛 `TypeError` | 补全 `bid1 → ask1 → last → open → lastClose` 与 `_first_pos`/`_first_vol` 防 `None` | 已修补验证（`R2_02`） |
| `R2 P1 2` | P1 | `_calc_vwap` 未按涨跌停物理夹逼，超涨停脏数触发 `10:30` 误斩 | 自适应手/股 100 倍并按 `pre_close` 与 10%/20% 涨跌停物理区间夹逼校验 | 已修补验证（`R2_01`） |
| `R2 P1 3` | P1 | 跨 `11:30` 至 `13:00` 午休 `5400` 秒计入 `12` 秒追卖计时致 `13:00:01` 误撤；非交易时段越界 | 新增 `_to_trading_sec` 折叠午休 `5400` 秒；`on_timer` 封死午休与 `>=15:00:00` | 已修补验证（`R2_12`） |
| `R2 P1 4` | P1 | 大额旧仓卖后资金延迟 `>2` 秒到账时，旧 `2` 秒兜底拿账户零头抢买 | 预计回笼较大时换仓兜底缓冲延至 `12` 秒（到账仍 `0` 秒放行） | 已修补验证（`R2_10`） |
| `R2 P1 5` | P1 | 空 `OrderSysID` 用列表索引易漂移、多行持仓截断、追撤未剔除 `BUY_TAG`、停牌腿处理 | `_order_key` 改稳态字段组合签名；持仓累加；`exclude_tag=BUY_TAG`；去重保序 | 已修补验证（`R2_04`, `R2_07`, `R2_13`） |

### 3. Round 3（软件工程混沌压测与终审验收：`8` 项 = `6 R3 P0 + 2 R3 P1`）

| 编号 | 级别 | 位置与根因 | 落地修法 | 验收状态 |
|---|---|---|---|---|
| `R3 P0 1` | P0 | `L197` 至 `L445` 等处直接 `float(tk.get(...))` 与 `math.floor`，遇 `NaN`/`Inf`/负数/字符串/`[None]`/非列表或 `get_full_tick` 异常直接崩溃，且 `askVol=[None]` 返回 `0.0` 伪造封死涨停 | 新增 `_safe_float` / `_safe_pos_float` / `_safe_nonneg_float` / `_safe_int` / `_get_ticks_safe`，`_round2` 免疫 `NaN`/`Inf`，`_first_vol` 对 `[None]` / 负值返回安全默认 `1.0` | 已修补验证（`R3_01`） |
| `R3 P0 2` | P0 | `L524` 至 `L605`, `L1105`, `L1304`, `L1381`, `L1622`：`get_trade_detail_data` 返回 `None` 或抛异常时直接返回 `(0,0)` / `False`，导致已持仓卖单被永久置 `sell_done=True`、换仓放行或买单重复下单，且 `m_dAvailable=NaN` 绕过资金门槛 | 新增 `_get_pos_volumes_safe` 与 `_has_order_with_statuses_safe` 返回 `query_ok`；查询异常或 `m_nVolume` 非法时绝不置 `sell_done=True`、绝不开新买单、绝不放行换仓；`m_nCanUseVolume` 负值钳位为 `0`，`m_dAvailable` 过滤 `NaN`/`Inf`/负值 | 已修补验证（`R3_02`） |
| `R3 P0 3` | P0 | `L653`, `L794`, `L1472`, `L1967`：`cancel()` 抛异常中断后续撤单；`10:30` VWAP 首单 `passorder` 抛异常时因 `vwap_checked_1030=True` 且 `sell_active=False` 致全天丢单；`on_timer` 无顶层异常保护 | `cancel()` 改为单笔独立 `try/except`；`_trigger_sell_chase_slot` 在首次 `passorder` 失败时仍激活 `sell_active=True` 由状态机 `2` 秒后自动重发（上限 `5` 次）；买单异常 `2` 秒退避上限 `5` 次；`on_timer` 增加顶层安全捕获 | 已修补验证（`R3_03`） |
| `R3 P0 4` | P0 | `L1215`：一进二 `10:30` VWAP 与 `zt_at_1030` 窗口仅 `10:30:00` 到 `10:30:20`，QMT 网卡顿跳过即永久漏斩并连带破坏 `14:30` 炸板抢跑 | 保留单次快照状态锁 `vwap_checked_1030`，将卡顿追补窗口安全放宽至 `10:30:00` 至 `10:35:00`（`10:38` 洗盘仍免疫，`13:00` 午后重启不误补拍） | 已修补验证（`R3_04`） |
| `R3 P0 5` | P0 | `L1803` 至 `L1965`：启动 `init()` 缺乏参数互斥与防手误拦截，同时填 `BUY_CODE` 与 `BUY_BASKET`、漏写 `.SH`、小写 `.sh`、策略名拼错、误填客户号 `23270291` 或 6 位时间 `134500` 会静默失效或越界 | 在 `init()` 新增 `_validate_config()` 启动硬门禁（`config_blocked=True`）：对上述 `11` 类人为粘贴错误立刻打醒目 `[HARD BLOCK]` 日志并全策略拒单停机 | 已修补验证（`R3_05`） |
| `R3 P0 6` | P0 | `L136`, `L1967`, `L2024`：仅靠模块级全局 `_G_STATE` 原地修改，多 `ContextInfo` 实例共存或策略热重载存在状态串扰风险 | 每次 `init(ContextInfo)` 新建独立状态字典绑定至 `ContextInfo._v23_state`，`on_timer(ContextInfo)` 动态同步对应上下文状态，并保护 `set_account` | 已修补验证（`R3_06`） |
| `R3 P1 1` | P1 | `L785`, `L956`, `L1196`, `L1993`：`DRY_RUN=True` 在零持仓试跑卖出策略时因 `can_sell=0` 刷屏报错或静默退出；买单超时撤单缺演练日志；`14:57` 未撤 `TP_TAG` 演练与实盘口径略异 | 新增 `_dry_sell_shares` 对 `DRY_RUN` 零持仓按 `100/200` 股完整演练挂单与追卖；补齐 `[DRY_RUN演练超时撤单]` 与 `[DRY_RUN演练撤单]`；对齐 `14:57` `TP_TAG` 禁撤口径 | 已修补验证（`R3_07`） |
| `R3 P1 2` | P1 | `L1494`, `L773`：《反攻》篮子中单腿开盘即一字涨停未主动跳过仍占格排队；`PCT_ONLY` 在 `pre_close<=0` 时无条件返回 `True` 存在盲留风险 | `_execute_open_direct_for_slot` 检测 `open_ref_px >= zt - 0.005` 时单腿跳过且不阻塞其余腿；`PCT_ONLY` 缺 `pre_close` 时退回校验 `last > open` | 已修补验证（`R3_08`） |

## 二、V23.0 8 大策略 + 附·独立五板完整步骤与代码行号对照表

| 策略（顺位与 ID） | 核心交易步骤 | 对应参数配置 | 执行器核心函数与精确行号 | 覆盖状态 |
|---|---|---|---|---|
| **1. 一进二**（`s_1to2`） | 买点 A：周一断层 `09:25` 直买（`09:30` 实时买一扫入） | `BUY_MODE="OPEN_DIRECT"`, `BUY_STRATEGY="s_1to2"`, `BUY_OPEN_REF_PX` | `_execute_open_direct_for_slot`（`L1481` 至 `L1591`）、`_check_buy_single`（`L1602` 至 `L1651`） | 100% 覆盖 |
| 1. 一进二 | 买点 B：盘中 `11:30` 前突破单及超时自动撤单 | `BUY_MODE="BREAKOUT"`, `BUY_STRATEGY="s_1to2"`, `BUY_CANCEL_HHMM=0`（自动 `1130`） | `_resolve_buy_cancel_hhmm`（`L722` 至 `L731`）、`_check_buy_single`（`L1652` 至 `L1691`）、`on_timer`（`L1988` 至 `L2000`） | 100% 覆盖 |
| 1. 一进二 | 卖点 A：未封二板次日 `09:25` 斩或留 `14:55` | `SELL_0925_CUT_BELOW` + `SELL_1455_MODE="CLOSE_NOT_ZT"` | `_check_sell_single` 卖点 1（`L1157` 至 `L1163`）与卖点 7（`L1261` 至 `L1265`） | 100% 覆盖 |
| 1. 一进二 | 卖点 B/C：`10:30` 单次 VWAP 判定（含 `10:35` 抗抖动）+ `14:30` 炸板抢跑 | `SELL_1030_VWAP_CUT=True`, `SELL_1430_ZHA_BAN_RUN=True`, `SELL_1430_REQUIRE_1030_ZT=True` | `_calc_vwap`（`L406` 至 `L432`）、卖点 4（`L1215` 至 `L1227`）、卖点 5（`L1229` 至 `L1239`） | 100% 覆盖 |
| 1. 一进二 | 卖点 D：满 3 板首断收涨 `>=+2%` 免死 `1` 天，盯盘至 `14:56:35` | `SELL_1455_MODE="KEEP_TRUE_YANG"`, `SELL_1455_YANG_MIN_PCT=2.0`, `SELL_1455_YANG_SUBMODE="AUTO"` | `_check_true_yang_exempt`（`L763` 至 `L782`）、卖点 7（`L1266` 至 `L1281`） | 100% 覆盖 |
| **2. 二进三**（`s_2to3`） | 买点：`09:25` `[-6.5%, +2.5%]` 非一字直买 | `BUY_MODE="OPEN_DIRECT"`, `BUY_STRATEGY="s_2to3"`, `BUY_OPEN_REF_PX` | `_execute_open_direct_for_slot`（`L1481` 至 `L1591`） | 100% 覆盖 |
| 2. 二进三 | 卖点：`>+9.2%` 非一字止盈 + `13:45` 摸 `+8.5%` 破 `+6.5%` 护利 + 首真阳免死 + 未封清 | `SELL_0925_TP_ABOVE`, `SELL_GUARD_START_HHMM=1345`, `SELL_GUARD_ACTIVATE_PCT=8.5`, `SELL_GUARD_FLOOR_PCT=6.5` | 卖点 2（`L1165` 至 `L1171`）、卖点 6（`L1241` 至 `L1259`）、卖点 7（`L1261` 至 `L1281`） | 100% 覆盖 |
| **3. 三进四**（`s_3to4`） | 买点 A/B：`>=+6.5%` 直买或 `10:30` 前突破单 | `BUY_MODE="OPEN_DIRECT"` 或 `"BREAKOUT"`, `BUY_STRATEGY="s_3to4"`（自动 `1030` 撤） | `_resolve_buy_cancel_hhmm`（`L727` 至 `L728`）、`_check_buy_single`（`L1643` 至 `L1691`） | 100% 覆盖 |
| 3. 三进四 | 卖点：未封次日清留 + 7 因子 `13:45` 护利（`7.0`/`5.0`）+ 真阳免死与跌停顺延 | `SELL_GUARD_FLOOR_PCT=7.0` 或 `5.0`, `_is_sealed_dt` | 卖点 6（`L1241` 至 `L1259`）、`_trigger_sell_chase_slot` DtDefer（`L797` 至 `L802`） | 100% 覆盖 |
| **4. 四进五**（`s_4to5`） | 买点：`[+2.0%, +7.5%]` Pos5 直买；卖点：未封清留 + `13:45` 护利 + `E4_DtDefer` 跌停顺延 | `BUY_STRATEGY="s_4to5"`, `SELL_STRATEGY="s_4to5"`, 次日顺延用 `SELL_0925_CUT_BELOW=9999` | `_check_sell_single` 卖点 1/6/7（`L1157` 至 `L1281`）、`_maintain_active_sell_slot`（`L889` 至 `L1068`） | 100% 覆盖 |
| **附·独立五板**（`s_5ban`） | 买点：`<=+5.5%` 非一字直买；卖点：第 2 到 4 天预挂 `95%` 线（高开越线直兑/一字续抱）+ 到期 `14:55` 先撤后清 | `BUY_STRATEGY="s_5ban"`, `SELL_STRATEGY="s_5ban"`, `SELL_PRE_LIMIT_TP_PX`, `SELL_1455_MODE` | 卖点 3（`L1173` 至 `L1210`）、`_check_pre_tp_health`（`L1071` 至 `L1101`）、`_trigger_sell_chase_slot`（`L804` 至 `L826`） | 100% 覆盖 |
| **5. 超跌撬板**（`s_pry`） | 买点：`[0%, +5%]` 直买；卖点：D0 跌停 / `<5` 涨停 `9999` 全清、T+1 `DROP_1_5`、T+2 到 T+4 阶梯预挂止盈 | `SELL_0925_CUT_BELOW=9999`, `SELL_1455_MODE="DROP_1_5"`, `SELL_PRE_LIMIT_TP_PX` | 卖点 1（`L1157` 至 `L1163`）、卖点 3（`L1173` 至 `L1210`）、卖点 7 `DROP_1_5`（`L1282` 至 `L1296`） | 100% 覆盖 |
| **6. 20cm 深水低开**（`s_20cm` / `s_20cm_deepopen`） | 买点：`[-10%, -3%]` 科创板 `>=200` 股校验 + `09:30` 实时买一扫入；卖点：四分支动态卖树与 `inst_dt` 预挂止盈（屏蔽 `13:45` 护利） | `BUY_STRATEGY="s_20cm_deepopen"`, `SELL_PRE_LIMIT_TP_PX`, `SELL_1455_MODE` | `_calc_buy_shares`（`L435` 至 `L501`）、卖点 3（`L1173` 至 `L1210`）、卖点 6 屏蔽分支（`L1256` 至 `L1259`） | 100% 覆盖 |
| **7. 高标首阴**（`s_high`） | 买点：平红直买 / 绿开 `11:30` 突破；卖点：`93%` 缓冲预挂 + `09:25` 极高开止盈 + `PURE_YANG` 真阳免死 | `BUY_STRATEGY="s_high"`, `SELL_0925_TP_ABOVE`, `SELL_PRE_LIMIT_TP_PX`, `SELL_1455_MODE="KEEP_TRUE_YANG"` | `_check_true_yang_exempt`（`L763` 至 `L771`）、卖点 2/3/7（`L1165` 至 `L1281`） | 100% 覆盖 |
| **8. 反攻**（`s_fangong`） | Top 3 `1/3` 等权买（`+0.5%` 容忍 + 单腿一字涨停跳过 + 异步资金本地扣减）；遇前 7 出票 `09:25 OPEN_CLEAR` 让路换仓；第 5 日 `14:55 CLOSE_CLEAR` | `BUY_MODE="BASKET"`, `BUY_BASKET`, `BUY_BASKET_REF`, `SELL_BASKET`, `SELL_BASKET_MODE` | `_check_buy_basket`（`L1694` 至 `L1790`）、`_check_sell_basket`（`L1299` 至 `L1366`）、`_is_swap_cleared_and_settled`（`L1369` 至 `L1428`） | 100% 覆盖 |

## 三、明日（2026 年 12 月 2 日）实盘安全首测顶部参数块标准模板

> 操作铁律：首单先保持 `DRY_RUN = True` 运行 `10` 秒核对启动日志无 `[HARD BLOCK]` 且心跳正常，再改 `DRY_RUN = False` 实盘委托。开盘参考价 `BUY_OPEN_REF_PX` 务必在 `09:25:05` 集合竞价结果出来后填入真实开盘价（留 `0.0` 将触发硬拦截防盲扫涨停）。

### 模板 A：明日首推主线小额安全首测（`688592.SH 司南导航`，科创板最低 `200` 股或 `<=10,000` 元）

```python
DRY_RUN = True                    # 第1遍先 True 核对日志, 确认无误后改 False 实盘
ACCOUNT_ID = "18890995"           # 中金财富普通股票资金账号 (勿填客户号 23270291)
TRADE_DATE = "2026-12-02"         # 当日交易日锁

BUY_MODE = "OPEN_DIRECT"
BUY_STRATEGY = "s_20cm_deepopen"
BUY_CODE = "688592.SH"
BUY_TRIGGER_PX = 0.0
BUY_LIMIT_PX = 25.50              # 昨收 21.25 的 20cm 涨停价
BUY_OPEN_REF_PX = 0.0             # [必填] 09:25填入正式开盘价(甜区 19.13 到 20.61)
BUY_OPEN_MAX_CHASE_PCT = 3.5
BUY_OPEN_PRE_BURY = True          # 默认 True: 09:26 黄金+1.5%(+0.06)预埋 + 09:30 双保险A/B
BUY_CANCEL_HHMM = 0
BUY_CASH_RATIO = 0.995
BUY_MIN_CASH = 20000.0
BUY_MAX_CASH = 10000.0            # 小额试单方案1: 最多花1万元; 若用方案2固定股数则改0.0
BUY_FIXED_SHARES = 200            # 小额试单方案2: 硬锁科创板最小200股(约4000元); 改0则按BUY_MAX_CASH=10000算
BUY_BASKET = []
BUY_BASKET_REF = {}
BUY_BASKET_MAX_CHASE_PCT = 0.5

SELL_CODE = ""
SELL_BASKET = []
```

### 模板 B：全仓实盘标准模板（按明日五梯队顺位择一粘贴：`688592.SH` ＞ `002197.SZ` ＞ `000525.SZ` ＞ `000158.SZ`）

1. **全仓实盘 `688592.SH 司南导航`（`20cm` 二梯队，甜区 `[-10%, -3%]` 入选时）**：将模板 A 中 `BUY_MAX_CASH = 0.0`、`BUY_FIXED_SHARES = 0`、`DRY_RUN = False`、`BUY_OPEN_REF_PX = 09:25 实际开盘价` 即可。
2. **全仓实盘 `002197.SZ 证通电子`（附·独立五板，须 `09:25` 开盘 `<= 9.91` 且非一字）**：

```python
DRY_RUN = False
ACCOUNT_ID = "18890995"
TRADE_DATE = "2026-12-02"
BUY_MODE = "OPEN_DIRECT"
BUY_STRATEGY = "s_5ban"
BUY_CODE = "002197.SZ"
BUY_LIMIT_PX = 10.33              # 昨收 9.39 的 10cm 涨停价
BUY_OPEN_REF_PX = 0.0             # [必填] 09:25填入正式开盘价(须 <= 9.91 且 < 10.33)
BUY_OPEN_PRE_BURY = True
BUY_MAX_CASH = 0.0
BUY_FIXED_SHARES = 0
```

3. **全仓实盘 `000525.SZ 红太阳`（一进二周三盘中突破，仅前序直买均空仓且过早盘总分时）**：

```python
DRY_RUN = False
ACCOUNT_ID = "18890995"
TRADE_DATE = "2026-12-02"
BUY_MODE = "BREAKOUT"
BUY_STRATEGY = "s_1to2"
BUY_CODE = "000525.SZ"
BUY_TRIGGER_PX = 0.0              # [必填] 09:25后填入 min(5.18, max(_round2(op*1.012), 5.02))
BUY_LIMIT_PX = 5.18               # 昨收 4.71 的 10cm 涨停价
BUY_CANCEL_HHMM = 0               # 自动推导为 1130 撤单
BUY_MAX_CASH = 0.0
BUY_FIXED_SHARES = 0
```

4. **全仓实盘 `000158.SZ 常山北明`（四进五 `Pos5`，仅前 3 梯队全空且过 `114` 分开盘 `[+2.0%, +7.5%]` 时）**：

```python
DRY_RUN = False
ACCOUNT_ID = "18890995"
TRADE_DATE = "2026-12-02"
BUY_MODE = "OPEN_DIRECT"
BUY_STRATEGY = "s_4to5"
BUY_CODE = "000158.SZ"
BUY_LIMIT_PX = 20.33              # 昨收 18.48 的 10cm 涨停价
BUY_OPEN_REF_PX = 0.0             # [必填] 09:25填入正式开盘价(18.85 到 19.87)
BUY_OPEN_PRE_BURY = True
BUY_MAX_CASH = 0.0
BUY_FIXED_SHARES = 0
```

## 四、最终自动化校验结果

1. **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
2. **字符与编码门禁（`T00a`）**：首行 `#encoding:gbk`，`88,860` 字节严格 `GBK` 双向编解码逐字节一致，零波浪号、em dash、en dash 等禁用符号；`v22` 原文件与 `_archive` 备份逐字节未改动（`T00c`）。
3. **Python 3.6.8 AST 与沙箱合规（`T00b` + `R3_06`）**：
   • `AnnAssign = 0`、函数参数与返回值类型注解 = `0`、`JoinedStr`（f 字符串）= `0`、`NamedExpr`（walrus）= `0`、类型按位或 `BitOr = 0`、内置 `round() = 0`；
   • 仅导入 `datetime` 与 `math`，零外网请求、零本地磁盘文件读写、零 `eval`/`exec`；
   • `ContextInfo._v23_state` 多实例隔离与 `init()` 重载全量清零验证通过。
4. **全量仿真单测结果**：**`Total = 73 | PASS = 73 | FAIL = 0`**（Round 1 `51` 项 + Round 2 `14` 项 + Round 3 魔鬼压测与端到端全天仿真 `8` 大组 `R3_01` 至 `R3_08`）。

## 五、第四轮零缺陷收敛终审（Round 4）与 `09:26` 抢跑预埋升级明细

> 本轮发现并修平 **`5` 项真实缺陷（`3` P0 + `2` P1）** 及 **`1` 项实盘盘口升级（`09:26` `+1.5%`/`+0.06` 预埋 + `09:30` 双保险 A/B）**，全部已在 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`2,406` 行，`105,001` 字节，严格 `GBK`）落地，并在升级版 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（升级至真实大 QMT `11` 参 `passorder` 与中文 `m_strOptName` 仿真口径）通过 **`83/83 PASS`**（建议再跑第五轮独立收敛验证）。

### 1. 第四轮揪出并修平的 5 项新缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R4 P0 1` | P0 | `passorder` 沿用旧 `10` 参漏传第 `10` 参 `userOrderId`，依迅投官方文档 `strategyName` 仅用于局部过滤，真实 `Order.m_strRemark` 需由 `userOrderId` 填入，而 `m_strOptName` 为中文「限价买入/卖出」，实盘中会导致 `_order_remark` 失配、`TP_TAG` 漏撤与 `57` 重试失效 | 升级标准 **`11` 参 `passorder(..., tag, 2, tag, ContextInfo)`**（全 tag `<=15` 字严格小于 `24` 上限）；`_order_key` 补齐 `m_strOrderRef`；`MockBroker` 同步对齐 `11` 参校验与中文 `m_strOptName` | `R4_01` |
| `R4 P0 2` | P0 | `_maintain_active_sell_slot` 中 `sell_attempts >= 1 and hhmmss >= 145650` 置于 `hhmmss >= 145700` 之前，若首笔卖单于 `14:56:48` 撤单追卖并在 `>=14:56:50` 或 `>=14:57:00` 解冻，`14:57` 无笼子收盘集合竞价分支彻底成为死代码导致隔夜漏卖 | 将 `hhmmss >= 145700` 收盘集合竞价分支提至最前优先执行；`14:56:50` 至 `14:56:59` 仅禁止撤掉在途活单，若已无在途卖单且 `can_sell > 0` 立即放行补单 | `R4_02` |
| `R4 P0 3` | P0 | `_trigger_sell_chase_slot` 在 `can_sell == 0` 时调用忽略 `query_ok` 的 `_has_active_order`（及重启恢复多处复用），当 `ORDER` 查询瞬态返回 `None` 或抛异常时误判无挂单，永久置 `sell_done = True` 杀掉全天卖出 | 全面替换成 `_has_order_with_statuses_safe` 并校验 `ok_tp`/`ok_sl`，查单失败立刻暂缓等待下秒重试，绝不误终结 | `R4_03` |
| `R4 P1 1` | P1 | ① `init()` 直接赋值 `ContextInfo._v23_state` 在严格 `__slots__` / C++ 封装对象上会抛 `AttributeError` 中断定时器注册；② 过买入截止时间（如 `11:35` 重启）若柜台仍挂在途 `50/55` 买单，先置 `canceled=True` 导致下午漏撤 | ① 新增 `_CTX_STATES` 模块字典按 `id(ContextInfo)` 兜底并 `try/except` 保护属性绑定；② 过截止点置 `canceled` 前先查柜台活单并立即补撤（避开午休与 `14:57` 禁撤） | `R4_04` |
| `R4 P1 2` | P1 | ① `_validate_config()` 放行字符串数字/字符串 `HHMM`/`None` 致运行时抛 `TypeError`；② `_get_avail_cash()` 多账号未命中仍兜底 `accts[0]`；③ `09:26` 预埋未拉 `lastClose` 在 `BUY_LIMIT_PX=0` 时漏拦一字涨停；④ `11:30:00` 整点未封死新单；⑤ `cancel()` 返回 `False` 未核验与深夜 `DRY_RUN` 缺待机提示 | 补齐全部数值/布尔/整型严格类型校验；多账号未命中返回 `0` 保护；`09:26` 拉取 `tick` 校验一字涨停；封死 `11:30:00` 发单；校验 `cancel() is False` 并补齐 `[DRY_RUN待机]` 单次提示 | `R4_05`, `R4_06`, `R4_10` |

### 2. `09:26` 黄金 `+1.5%` 抢跑预埋与 `09:30` 双保险闭环（默认 `BUY_OPEN_PRE_BURY = True`）

1. **`09:26` 黄金甜点预埋价（`_calc_pre_bury_buy_px`）**：统一按 `min(zt_px, max(open_ref * 1.015, open_ref + 0.06), open_ref * (1 + max_chase_pct / 100))` 计算，既排在 `09:30:00.000` 券商暂存队头秒发，又可扛住开盘 `-0.45%` 波动不撞 `2%` 笼子（`BASKET` `+0.5%` 自动取 `min` 不超限；有旧仓待卖换股时严禁抢预埋，等旧仓回笼结算后再买）。
2. **`09:30` 双保险闭环（`R4_07` 至 `R4_10`）**：
   - **保险 A**：开盘暴砸超 `-0.5%` 触 `2%` 笼子成 `57` 废单时，`09:30:02` 自动读更低 `ask1` 重发（并清除 `pre_buried` 标记防串扰）。
   - **保险 B**：开盘冲超 `+1.5%` 致 `09:26` 预埋单悬为 `50`/`55` 未全成且实时 `ask1 <= open_ref * (1 + max_chase_pct / 100)` 时，`09:25` 至 `09:30:02` 严禁撤单，满 `09:30:03` 触发最多 `1` 次撤追（`chase_used=True`），等待委托完全离场确认后精确扣除已成股数与已花金额（覆盖 `55` 到 `53` 部撤、`56` 竞态全成、`BUY_MAX_CASH`、`BUY_FIXED_SHARES` 与 `BUY_CASH_RATIO < 1.0`），绝不超买与漏追。

### 3. 最新全量回归结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **结果**：**`Total = 83 | PASS = 83 | FAIL = 0`**（Round 1 `51` + Round 2 `14` + Round 3 `8` + Round 4 `10`；`GBK` 往返一致、Python `3.6.8` AST 零错误、`v22` 原件与备份零改动）。

## 六、第五轮大 QMT 真机实盘暗雷融合加固（Round 5）

> 本轮对照 [QMT_REALWORLD_PITFALLS_AND_FULL_AUTO_ROADMAP.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/QMT_REALWORLD_PITFALLS_AND_FULL_AUTO_ROADMAP.md) 核查结果，在 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,028` 行，`130,773` 字节，严格 `GBK` 编码）一次性落地全部 `5` 项真机实盘暗雷修补，并在 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py) 新增 `R5_01` 至 `R5_08` 高保真混沌测试，全套跑通 **`91/91 PASS / 0 FAIL`**。

### 1. 第五轮修平的 5 项真机实盘高危隐患

| 编号 | 级别 | 真机实盘隐患根因 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R5-P0-1` | P0 | 断线重连瞬间 `POSITION` 短暂返回空列表 `[]`，旧逻辑见单帧 `tot<=0` 即永久置 `sell_done=True` 并放行换仓 | 新增 `_is_account_online(ContextInfo)` 交叉校验 `ACCOUNT` 是否匹配 `ACCOUNT_ID`；卖出槽位引入 `zero_pos_streak` 计数与 `_get_sold_vol_safe`（`DEAL` 与已成卖单增量化核对），仅 `account_online==True` 且连续 `>=3` 次确认 `tot==0`（或成交已覆盖原持仓 `peak_pos`）才锁 `sell_done=True`，中间恢复 `tot>0` 立刻清零计数；`_is_swap_cleared_and_settled` 同步要求 `account_online` 且连续 `>=2` 次在线归零（或成交已覆盖）加资金到位才放行买入 | `R5_01`, `R5_02` |
| `R5-P0-2` | P0 | `ContextInfo._v23_state` 受 `000300.SH` 主图逐分笔 `handlebar` 深拷贝回滚影响，存在把 `sent=True` 冲回 `False` 引发双倍买入风险 | 彻底清除全代码所有 `ContextInfo._v23_state` 读写与绑定，状态全权托管给模块级 `_CTX_STATES[id(ContextInfo)]` 与 `_G_STATE`，每次 `init(ContextInfo)` 按上下文全量重建清零，100% 免疫 C++ 引擎属性回滚 | `R3_06`, `R5_03` |
| `R5-P1-1` | P1 | `init()` 仅调官方不推荐的 `set_universe`，非主图股票冷启或未切全推通道可能断流；且未校验 `timetag`/`time` 日期，昨日旧 `high` 会污染 `intraday_high` 并误触条件单 | 新增 `_subscribe_realtime_quotes` 在 `init()` 对全量去重标的逐个调用 `ContextInfo.subscribe_quote(code, tick, , 0)`（按需平滑回退 `subscribe_whole_quote` 与 `set_universe`）；新增 `_parse_tick_timestamp` 与 `_is_tick_fresh_today`（兼容 `"20261202 ..."` 串与 `13`/`10` 位时间戳，无时间戳 mock 默认放行），明确早于 `TRADE_DATE` 的旧快照拒绝写入 `intraday_high` 且拒绝触发买卖条件单（单次日志告警） | `R5_04`, `R5_05` |
| `R5-P1-2` | P1 | 柜台同步/异步预检拒单走 `orderError_callback` 且不进 `ORDER` 列表，导致买/卖槽位卡死 `sent=True`；`_cancel_orders` 回退伪属性 `m_strOrderID` 且 `48/49` 空合同号未拦截 | 新增顶层 `orderError_callback(ContextInfo, passorderInfo, msg="")`（兼容同步 `inflight_order` 与异步槽位匹配），打醒目 `[ORDER_ERROR_CALLBACK]` 日志并在 `2` 秒退避与 `5` 次上限内受控恢复，绝不盲目雪崩重发；`_cancel_orders` 严格仅取非空 `m_strOrderSysID`（空串打日志等待回报不调 `cancel`），并严格校验 `cancel(...) is not False` | `R5_06`, `R5_07` |
| `R5-P1-3` | P1 | Windows 默认每周校时易滞后 `2` 至 `5` 秒撞 `09:30` / `14:57` 禁撤线；`run_time` 起点写死 `"2026-01-01 09:25:30"` 在部分客户端版本偶发偏移 | 新增 `_check_clock_drift` 当当日行情含有效时间戳时每 `60` 秒核对 `abs(tick_ts - local_now_ts)`，偏差 `>2.0` 秒打 `[CLOCK DRIFT WARNING]` 醒目提醒（绝不阻断交易）；`init()` 中 `run_time` 第 3 参改按当日 `_today_str()` 动态生成 `"{0} 09:25:30"` | `R5_08` |

### 2. 第五轮最终全量验收结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与 AST 门禁**：首行 `#encoding:gbk`，`130,773` 字节严格 `GBK` 双向往返一致；Python `3.6.8` AST 零类型注解、零 f 字符串、零海象运算符、零内置 `round()`、零额外包导入、零 `_v23_state` 引用；`v22` 原件与备份逐字节未改动。
- **全量回归结果**：**`Total = 91 | PASS = 91 | FAIL = 0`**（Round 1 `51` + Round 2 `14` + Round 3 `8` + Round 4 `10` + Round 5 `8`）。


## 七、第六轮独立冷眼总审（Round 6：`FOUND 7 BUGS -> NEED ROUND 7 CONVERGENCE`）

> 本轮以零偏见冷眼审查第 4、5 轮新增补丁及 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)，共揪出并当场修平 **`7` 项真实缺陷（`v23` `2` P0 + `4` P1，`etf_smoke` `1` P0 复合缺陷）**，同步补充 `R6_01` 至 `R6_08` 回归测试并跑通 **`99/99 PASS / 0 FAIL`**。按守门员铁律，凡发现并修补缺陷须提交 **Round 7 终极复核收敛**。

### 1. 第六轮揪出并修平的 7 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R6-P0-1` | P0 | 双保险 B `chase_pending` 两个极高危漏洞：① 断线瞬间 `ACCOUNT=[]`/`ORDER=[]`/`POSITION=[]` 返空让 `has_live=False` 且 `term_keys=[]`，误提前切入 `chase_mode=True` 并绕过防重门禁引发**二次重买/超买**；② 撤单 `50->54` 后 `m_dAvailable` 解冻滞后 1 秒时，`_calc_buy_shares` 算得 `0` 股后触发 `if slot["chase_mode"]: slot["done"]=True` 永久杀单，或 `BUY_CASH_RATIO<1.0` 时按剩余零头缩水买 | `chase_pending` 强制校验 `_is_account_online(ContextInfo)` 与 `len(term_keys)>0 or tot_new>0`；增加最长 `5` 秒 `chase_thaw_ts` 等候资金解冻达 `target_cash`；仅当理论剩余预算/股数上限本身不足 1 手（`_should_stop_chase_on_zero_shares`）才置 `done=True`，绝不因柜台资金回笼延迟误杀 | `R6_01` |
| `R6-P0-2` | P0 | `on_timer` 与截止清理分支在过买入截止时间（如 `10:30`/`11:30`）时，若遇断线、`ORDER` 失败、`m_strOrderSysID` 为空或 `cancel()` 返回 `False`，仍无条件置 `canceled=True` 与 `chase_pending=False`，导致在途活买单整天遗漏未撤 | 抽出共用门禁 `_try_cancel_timeout_buy`，非 `DRY_RUN` 且 `<14:57` 时必须 `_is_account_online` 且查单 `ord_ok=True` 且（无活单或 `cancel` 真正成功 `c>0`）才置 `canceled=True`，否则次秒继续补撤 | `R6_02` |
| `R6-P1-1` | P1 | `_is_sell_row` 未先判断显式买方标识 `m_nOffsetFlag==48` 与 `m_nOpType==23`，遇缺 `BUY_TAG`/缺 `"买"` 字样但 `m_nDirection==49` 的行会误把买入当卖出；`init()` 查 `DEAL` 异常时 `base_sold_vol=0` 可能误用启动前旧卖单覆盖 `peak_pos` | `_is_sell_row` 优先校验 `m_nOpType`（`23->False`, `24->True`）与 `m_nOffsetFlag`（`48->False`, `49->True`），再兜底 `m_nDirection==49`，并兼容 `m_strOrderRemark`；`init()` `sv_ok=False` 时置 `base_sold_vol=None` 懒初始化 | `R6_03` |
| `R6-P1-2` | P1 | `orderError_callback` 缺乏顶层异常防护；`_code6` 未兼容 `SZ000001`/`SH600000` 前缀；`c6==""` 时 `BUY_BASKET` 会污染未发或已成腿；方向全未知且无代码时误落入卖出分支并卡死买单；`opType=24` 缺 `userOrderId` 时漏解 `TP_TAG`；同票换仓空买误拦卖 | 全程 `try/except` 保护；新增 `_norm_err_code6` 支持 `SH/SZ` 前缀并同步扫描 `str(passorderInfo)`；`BUY_BASKET` 仅匹配 `sent and not done and not canceled` 槽位；同票换仓仅当 `matched_buy` 非空才提前返回；恢复 `opType=24` 对未撤 `TP_TAG` 的匹配 | `R6_04` |
| `R6-P1-3` | P1 | `_parse_tick_timestamp` 漏解析 QMT `stime` 格式 `"20261202093001.500"`；`_is_tick_fresh_today` 会把未初始化哨兵 `"19700101 08:00:00"` 误判为昨日旧行情拦单；`_check_clock_drift` 在 `09:25` 至 `09:29` 竞价停顿和 `13:00` 午休开盘瞬间误刷 300s/5400s 偏差告警 | 新增 14 位加小数分片解析；将 `< "2000-01-01"` 日期视作零值哨兵放行；将 `_check_clock_drift` 限缩在连续竞价盘中时段（`09:30:00` 至 `11:30:00` 与 `13:00:05` 至 `14:59:58`） | `R6_05` |
| `R6-P1-4` | P1 | `run_time` 起点写死 `"{0} 09:25:30"`（及 `etf_smoke` 的 `09:25:00`），若 `09:15` 预演或 `09:25:05` 启动会被当成未来时间干等，无 `[DRY_RUN待机]` 心跳 | 核实讯投官方文档确认 `run_time` 须传当日过去时间才秒级立启，统一改为当日 `"{0} 00:00:00"`，全天候启动秒级出心跳且由 `on_timer` 时窗门禁严守 `09:25:30` / `09:30:00` | `R6_07`, `R6_08` |
| `R6-ETF-1` | P0 | `ciccwm_etf_smoke_test_v1.py` 存在 6 处实盘漏洞：`orderError_callback` 仅 2 参遇实盘 3 参必报 `TypeError` 且不解锁状态机；忽略 `timetag` 隔日校验；`POSITION==[]` 断线误判清仓；重启未防重复买入且 `_poll_order` 混用当日旧单；多账号未匹配回退 `accts[0]`；零报价兜底按跌停发卖单 | 升级为 `509` 行防弹版：3 参 `orderError_callback` + `inflight_order` 同步/异步恢复、`timetag/time` 日期新鲜度拦截、`_is_account_online` 与双帧归零防误锁、`init()` 快照 `baseline_oids` 与防重复买入、严格 `ACCOUNT_ID` 匹配与空盘口跳过、统一 `00:00:00` 定时器起点 | `R6_08` |

### 2. 第六轮最新全量验收结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与 AST 门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,170` 行、`137,599` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,456` 字节）均严格 `GBK` 双向编解码一致、`Python 3.6.8` AST 零错误、零 `_v23_state`、零未定义变量、零禁用字符。
- **全量回归结果**：**`Total = 99 | PASS = 99 | FAIL = 0`**（前五轮 `91` 项 + 第六轮新增 `R6_01` 至 `R6_08` 含 `ciccwm_etf_smoke_test_v1.py` 完整离线仿真）。
## 八、第七轮冷眼总审（Round 7：`FOUND 4 BUGS -> NEED ROUND 8 CONVERGENCE`）

> 本轮由 Round-7 Zero-Defect Gatekeeper 独立全量复核第六轮全部补丁、3,170 行 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)、509 行 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py) 及全部 6 项极端边角场景，新揪出并当场修平 **`4` 项真实缺陷（`2` P1 + `2` P2）**，同步补充 `R7_01` 至 `R7_04` 回归单测，全量套件升至 **`103/103 PASS / 0 FAIL`**。按铁律本次修补后须进 **Round 8 最终零缺陷收敛复核**。

### 1. 第七轮揪出并修平的 4 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R7-ETF-1` | P1 | `ciccwm_etf_smoke_test_v1.py` `L341` 沿用 `v23` 外层 `113005 < hhmmss < 130000` 却缺失 `v23` 内层 `113000..113005` 禁发单门禁，致 `11:30:00` 午盘休市后至 `11:30:05` 仍向柜台发新买/卖单，实盘触发 `57` 非交易时间废单并直接置 `cash_done=True` 弃卖留仓 | 收紧为 `(113000 <= hhmmss < 130000)` 休市禁单门禁，严守 `11:30:00` 准点停单并在 `13:00:00` 恢复 | `R7_01` |
| `R7-P1-1` | P1 | `v23` `_check_buy_slot_health` `L2351` 在 `has_live=False` 后调用 `_inspect_orders`，因 `_ACTIVE_OR_FILLED_STATUSES` 含终结成单 `56`/`53` 使 `active_cnt>0` 提前返回，导致正常全成买单永不置 `done=True`：`BASKET` 已成腿仍暴露给无代码 `orderError_callback` 累加报错，且过截止点误打印「自动放弃未触发买单」并空耗每秒查单 | 在 `active_cnt>0` 分支显式复核 `(48, 49, 50, 51, 52, 55, 255)`，仅确认无在途或未知状态单（确认为 `56`/`53` 终结）时立即置 `done=True` 与 `order_error_pending=False` | `R7_02` |
| `R7-P2-1` | P2 | `_validate_config` 对非字典类型的 `BUY_BASKET_REF` / `SELL_BASKET_REF`（如误填 `[]` 或字符串）未在 `init()` 硬拦截，且 `_check_buy_basket` 与 `_check_sell_basket` 直接调 `.get()` 会在运行期抛 `AttributeError` | `_validate_config` 对非 `dict` 类型追加 `errs` 硬拦截，并在运行时读写点补充 `isinstance(..., dict)` 防御 | `R7_03` |
| `R7-P2-2` | P2 | `_check_buy_basket` `L2726` 在 `on_timer` `L3040` 已对 `sent`/`chase_pending` 执行超时撤单后，若断线或 `cancel()` 返回 `False` 会同秒二次重调 `_try_cancel_timeout_buy` 翻倍报错；另 `orderError_callback` `L1279` 存在未用循环变量 `sc`（`ruff B007`） | `L2726` 增加 `(not slot["sent"]) and (not slot["chase_pending"])` 去重门禁对齐单票分支；`L1279` 改 `_sc` 令 `ruff` 全项清零 | `R7_03` |

### 2. 六大重点边角实证复核结论（全部 PASS）

1. **边角 1（`base_sold_vol=None` 算术安全）**：全代码所有读取处（`L907` 与 `L2145`）均先判断 `is not None` 再转 `int` 相减，实盘 `init()` `DEAL`/`ORDER` 离线返回 `None` 后连续归零切换零 `TypeError`（`R7_04`）。
2. **边角 2（`chase_thaw_ts` 午休折叠与 5 秒满后余额续买）**：统一使用 `_trading_now_sec()` 折叠午休 `5400` 秒；若 5 秒解冻到期可用资金仍略低于 `target_cash`（如差 10 元或不足全额）但够 1 手，则按剩余可用资金正常补买绝不弃单；若理论预算本身够 1 手而实时资金暂不足 1 手，`_should_stop_chase_on_zero_shares` 返回 `False` 继续等待（`R7_04`）。
3. **边角 3（`11:30` 断线拖到 `13:00:01` 补撤与 `14:57` 禁撤）**：`11:30:00..11:30:05` 断线不置 `canceled=True`，`13:00:01` 恢复在线首秒即由 `on_timer` 调 `_try_cancel_timeout_buy` 成功补撤；`>=14:57:00` 遵守收盘集合竞价禁撤（`R7_04`）。
4. **边角 4（`01:50` / `08:50` 深夜早盘零刷屏）**：双脚本 `run_time` 均为 3 参 `"%Y-%m-%d 00:00:00"`；`01:50` / `08:50` 演练与实盘连跑心跳过滤，其中 `v23` `DRY_RUN=True` 仅打 1 次 `[DRY_RUN待机]`（实盘 0 条），`etf_smoke` `init()` 后 0 日志（`R7_04`）。
5. **边角 5（默认参数与 `strategy_astock.md` 一致性）**：顶部默认 `DRY_RUN=True`、`ACCOUNT_ID="18890995"`、`TRADE_DATE="2026-12-02"`、`BUY_OPEN_PRE_BURY=True`、`BUY_MODE="NONE"`、`SELL_CODE=""`、`SELL_BASKET=[]`、加价上限 `+3.5%` / `+0.5%`、护利 `1345` / `+8.5%` / `+6.5%` 及各策略撤单时间与 [strategy_astock.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/strategy_astock.md) 100% 一致，`_validate_config()` 零错误零警告（`R7_04`）。
6. **边角 6（静态全检 + `GBK` + Python 3.6.8 AST）**：`v23`（3,180 行 / 138,126 字节）与 `etf_smoke`（509 行 / 21,457 字节）均严格 `GBK` 双向字节一致、Python 3.6.8 AST 零违规、全部 32/34/27 个状态字典键与函数签名 100% 闭环、`ruff`（含 `B` 与 `F` 除 QMT 注入名外）0 报错。

### 3. 第七轮最终全量验收结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **全量回归结果**：**`Total = 103 | PASS = 103 | FAIL = 0`**（前六轮 `99` 项 + 第七轮 `R7_01` 至 `R7_04`）。
- **状态裁决**：**`FOUND 4 BUGS -> NEED ROUND 8 CONVERGENCE`**
## 九、第八轮独立冷眼总审（Round 8：`FOUND 2 BUGS -> NEED ROUND 9 CONVERGENCE`）

> 本轮由 Round-8 Convergence Auditor 独立全量复核第七轮全部 4 项修补、`v23_bigqmt_semi_auto_executor.py`、`ciccwm_etf_smoke_test_v1.py`（509 行）及全量端到端状态机，确认第七轮 4 项修补未引入任何次生缺陷，`ciccwm_etf_smoke_test_v1.py` 与 `R7-P1-1`（`53`/`56` 区分 `chase_pending`）均通过实盘路径检验；但在大 QMT 异步撤单过渡态与断线交错场景中新揪出并当场修平 **`2` 项真实缺陷（`1 P0 + 1 P2`）**，同步补充 `R8_01` 与 `R8_02` 高保真回归单测并清除测试集 `ruff` 残留告警，全套件升至 **`105/105 PASS / 0 FAIL`**。按铁律本次修补后须提交 **Round 9 最终零缺陷收敛签发**。

### 1. 第七轮 4 项修补专项复核结论（全部安全无次生漏洞）

1. **`R7-P1-1`（买单 `53`/`56` 终结与保险 B）**：`chase_pending=True` 由 `_check_buy_slot_health` 入口分支先行拦截并完整读取 `53` 已成股数与金额转入 `chase_mode=True` 补追；非 `chase_pending` 下终态 `53`/`56` 复核无 `(48, 49, 50, 51, 52, 55, 255)` 活单后置 `done=True`，不阻塞 `255` 未知态，也不破坏保险 B 撤追闭环。
2. **`R7-ETF-1`（`ciccwm_etf_smoke_test_v1.py` 时窗与卖单闭环）**：`113000 <= hhmmss < 130000` 严密封死 `11:30:00` 午盘休市零发单、`09:30` 前零误触发、`14:57` 停表止单；`0.001` 精度笼子、`baseline_oids` 防重复买入、`3` 参 `orderError_callback` 与双帧归零无死锁。
3. **`R7-P2-1` / `R7-P2-2`**：`BUY_BASKET_REF` / `SELL_BASKET_REF` 在 `_validate_config()` 拦截非 `dict` 并于运行期安全回退；`_check_buy_basket` 增加 `(not slot["sent"]) and (not slot["chase_pending"])` 后不再与 `on_timer` 同秒重复撤单。

### 2. 第八轮新揪出并修平的 2 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R8-P0-1` | P0 | `_maintain_active_sell_slot` 与 `_trigger_sell_chase_slot` 在 `can_sell == 0` 时存在三处致命误锁 `sell_done=True` 漏洞：① 连续竞价（`14:55` 撤 `TP_TAG` 后）若撤单回报滞后处于 `51`（已报待撤）超 `6` 秒、或遇 `48/49`/`255`/`cancel()==False`/`ORDER` 异常/断线，`_cancel_orders` 连续 `3` 次返回 `0` 后直接置 `sell_done=True` 永久放弃清仓；② `14:57` 收盘竞价期未校验 `_is_account_online` 且将待撤过渡态 `51/52/255` 与未撤活单 `48/49/50/55` 混同，致 `14:56:48` 撤单跨 `14:57` 解冻后永失无笼子跌停价报单机会；③ `_trigger_sell_chase_slot` 遇断线 `tot>0, can_sell==0` 单帧 `ORDER=[]` 即误锁 `sell_done=True` | 新增 `_ACTIVE_OR_UNKNOWN_STATUSES`、`_CLOSING_HOLD_STATUSES=(48,49,50,55)` 与 `_CLOSING_TRANSIT_STATUSES=(51,52,255)`；连续竞价仅在账户在线、查单成功且无任何在途/待撤/未知卖单时才计 `thaw_miss_cnt`；`14:57` 期仅对未撤活单 `48/49/50/55` 停撤锁单，对待撤 `51/52/255` 与断线继续等待解冻并立发无笼子 `dt_floor` 收盘卖单；`_trigger_sell_chase_slot` 缺在线状态时暂缓等待下秒 | `R8_01` |
| `R8-P2-1` | P2 | `on_timer` 篮子超时撤单分支直接遍历未去重 `BUY_BASKET`（若配置含重复代码且 `cancel()` 返回 `False` 会同秒重调两次）；`test_v23_executor_suite.py` 存在 `2` 处未用变量（`out_e`, `oid_good`）触发 `ruff F841` | `on_timer` 篮子超时撤单增 `seen_bt` 去重；清理测试集 `2` 处 `F841` 令全部 `3` 份脚本 `ruff` 零告警 | `R8_02` |

### 3. 第八轮全量验证结果

- **运行命令**：`python3 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与静态门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,232` 行、`141,001` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向编解码一致、`Python 3.6.8` AST 零违规（零注解/f-string/海象/内置 `round()`）、零 `_v23_state`、三文件 `ruff` 全零告警、`v22` 原件与备份零改动。
- **全量回归结果**：**`Total = 105 | PASS = 105 | FAIL = 0`**（前七轮 `103` 项 + 第八轮 `R8_01`、`R8_02`）。
- **状态裁决**：**`FOUND 2 BUGS -> NEED ROUND 9 CONVERGENCE`**
## 十、第九轮独立冷眼总审（Round 9：`FOUND 3 BUGS -> NEED ROUND 10 CONVERGENCE`）

> 本轮由 Round-9 Zero-Defect Convergence Auditor 独立通览 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（全量 `3,232` 行逐行精审）、[ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（全量 `509` 行）及 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)。确认第八轮 `R8-P0-1`（`51` 待撤/断线防误锁）与 `R8-P2-1`（篮子超时去重）核心闭环稳健，`ciccwm_etf_smoke_test_v1.py` 五项硬检全绿（`0` 新缺陷）；但在大 QMT `48/49` 本地未报过渡态跨 `14:57` 收盘竞价、卖单 `57` 废单次秒重发额度统计、以及 `orderError_callback` 篮子去重与保险 B 过渡标记上新揪出并当场修平 **`3` 项真实缺陷（`1 P0 + 1 P1 + 1 P2`）**，同步补充 `R9_01` 至 `R9_03` 回归单测，全套件升至 **`108/108 PASS / 0 FAIL`**。按铁律本次修补后须提交 **Round 10 最终零缺陷收敛签发**。

### 1. 第八轮修补与全脚本复核结论

1. **`R8-P0-1`（`14:55` 撤止盈 -> `14:56:48` 撤卖单 -> `14:57` 收盘集合竞价 -> `14:59:59`）**：`51`/`52`/`255` 在途待撤与 `ACCOUNT=[]`/`ORDER=[]` 断线均不再触发 `thaw_miss_cnt` 误锁，`14:57:00` 优先于 `14:56:50` 停撤保护且解冻后立即报 `dt_floor` 无笼子收盘卖单；但 `48`/`49` 原被归入 `_CLOSING_HOLD_STATUSES` 会引发次生锁死（已于 `R9-P0-1` 修正）。
2. **`ciccwm_etf_smoke_test_v1.py`（509 行）**：`0.001` 元精度 `_round3`、`100` 份硬上限、T+0 买卖与资金回笼闭环、断线 `POSITION==[]` 防误锁、`11:30–13:00` 午休禁单及 `3` 参 `orderError_callback` 全数过关，**0 新缺陷**。
3. **买入/回调/容错基线**：`OPEN_DIRECT`/`BREAKOUT`/`BASKET`、`09:26` `+1.5%` 预埋与 `09:30` 双保险 A/B、科创板 `>=200` 股与手续费缓冲、换仓门禁、`11` 参 `passorder`、`cancel` 非空 `m_strOrderSysID` 与 `bool` 校验、`subscribe_quote` 与 `timetag` 新鲜度、`NTP` 时钟告警及纯 `_CTX_STATES` 零 `_v23_state` 均已逐行核验通过。

### 2. 第九轮新揪出并修平的 3 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R9-P0-1` | P0 | `_CLOSING_HOLD_STATUSES` 原含 `48`（未报）与 `49`（待报），且 `_trigger_sell_chase_slot` 在 `14:57` `TP_TAG` 检查直接用 `_ACTIVE_ORDER_STATUSES`（含 `48/49/51/52`）：大 QMT `14:57` 发单后本地挂起 `48/49`（尚未获交易所确认 `50` 且已冻结 `can_sell=0`）超 `2` 秒即误锁 `sell_done=True` 与 `sell_attempts=99`；若该 `48/49` 单次秒遭网关/交易所拒为 `57` 废单或触发异步 `orderError_callback`，`57` 次秒重发与 `orderError` 恢复均被 `sell_done=True` 彻底封死，致 `14:57` 收盘清仓永久失手 | 将 `_CLOSING_HOLD_STATUSES` 收缩为已确权在途终态 `(50, 55)`，将 `48, 49` 迁入 `_CLOSING_TRANSIT_STATUSES = (48, 49, 51, 52, 255)`，并同步修正 `_trigger_sell_chase_slot` `14:57` `TP_TAG` 核验逻辑：`48/49` 在 `14:57` 静默等待不撤单也不重复发单，待确权 `50/55` 再锁 `sell_done`，一旦转 `57/54` 立即次秒重发 `dt_floor` | `R9_01` |
| `R9-P1-1` | P1 | `_maintain_active_sell_slot` 中 `57` 废单次秒重发（`L1549`）错误累加 `sell_attempts += 1`（而 `sell_error_pending` 已用先减后加净 `0` 保护），且同步发单失败分支（`L1552`）未回退 `sell_attempts`：① 快速下砸连续撞 `2%` 笼子 `2` 次 `57` 废单即把 `3` 次追卖额度直接清零，彻底丧失后续 `12` 秒防跳水追卖；② 当 `sell_attempts == 3` 遇第 `3` 波 `57` 废单且次秒重发同步预检失败时，`handled_oids` 已吞掉旧单而 `sell_attempts >= 3`（`L1589`）永久阻断 `2` 秒重发与 `14:57` 收盘兜底 | 移除 `57` 废单次秒重发成功路径的 `sell_attempts += 1`（由 `handled_oids` 与 `sell_reject_cnt < 3` 独立防重控频，不侵占 `12` 秒主动追卖波次）；若 `57` 重发同步 `_send_order` 返回 `False` 且 `sell_attempts > 0`，立即执行 `sell_attempts -= 1` 确保 `2` 秒重试与 `14:57` 收盘清仓绝对可达 | `R9_02` |
| `R9-P2-1` | P2 | ① `orderError_callback` 遍历 `BUY_BASKET`（`L1259`）与 `SELL_BASKET`（`L1279`）未去重，配置含重复代码时单次回调对同一槽位双倍累加 `send_err_cnt` / `sell_send_err_cnt`（提前触发 `5` 次熔断）；② `_check_buy_slot_health` 保险 B 从 `chase_pending` 解冻切入 `chase_mode` 时（`L2344`）置 `sent=False` 但未清零 `order_error_pending`，致解冻等待期内若落入无代码错误标记会污染新追单 | ① `orderError_callback` 新增 `seen_eb` / `seen_es` 去重字典，对齐 `on_timer` 与篮子主循环唯一口径；② `chase_pending` 转入 `chase_mode` 时显式复位 `slot["order_error_pending"] = False` | `R9_03` |

### 3. 第九轮全量验证结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与静态门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,249` 行、`141,856` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向字节一致、`Python 3.6.8` AST 零违规（零注解/f-string/海象/内置 `round()`）、零 `_v23_state`、三文件 `ruff` 全零告警、`v22` 原件与备份零改动。
- **全量回归结果**：**`Total = 108 | PASS = 108 | FAIL = 0`**（前八轮 `105` 项 + 第九轮 `R9_01`、`R9_02`、`R9_03`）。
- **状态裁决**：**`FOUND 3 BUGS -> NEED ROUND 10 CONVERGENCE`**
## 十一、第十轮独立冷眼总审（Round 10：`FOUND 2 BUGS -> NEED ROUND 11 CONVERGENCE`）

> 本轮由 Round 10 Zero-Defect Convergence Auditor 独立全量复核 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（原 `3,249` 行，修补后 `3,262` 行、`142,368` 字节）、[ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行）及 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（原 `108` 项，扩至 `110` 项）。确认第九轮 `R9-P0-1`、`R9-P1-1` 与 `R9-P2-1` 核心逻辑本身零次生回归，`ciccwm_etf_smoke_test_v1.py` 维持 **0 新缺陷**，V23.0 8 策略加独立五板及顶部默认参数与 [strategy_astock.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/strategy_astock.md) 完全一致；但在 `sell_attempts == 3` 叠加 `14:57` 收盘竞价与跌停封死恢复边界、以及买入未知态 `255` 的重启与超时门禁上新揪出并当场修平 **`2` 项真实 P1 缺陷**，同步补齐 `R10_01` 与 `R10_02` 并清理 `test_v23_executor_suite.py` `L437` `W293` 空白符告警，全量测试升至 **`110/110 PASS / 0 FAIL`**。按铁律本次修补后须提交 **Round 11 最终零缺陷收敛签发**。

### 1. 第九轮 3 项改动与全矩阵复核结论

1. **`R9-P0-1`（`_CLOSING_HOLD_STATUSES = (50, 55)` vs `_CLOSING_TRANSIT_STATUSES = (48, 49, 51, 52, 255)`）**：`14:57` 期间 `48`/`49`/`51`/`52`/`255` 均安全等待确权与解冻，确权 `50`/`55` 立即锁 `sell_done=True` 不撤单，转 `57`/`54` 后不阻断次秒重发或补报跌停价。
2. **`R9-P1-1` 与 `R9-P2-1`**：`57` 废单次秒重发不误耗 `sell_attempts`，同步发单失败回退 `sell_attempts`；`orderError_callback` 对 `BUY_BASKET` / `SELL_BASKET` 经 `seen_eb` / `seen_es` 去重且不遗漏；`chase_pending` 转 `chase_mode` 时正确清零 `order_error_pending`；全脚本无未初始化字典键与残留 `_v23_state` 引用。
3. **`ciccwm_etf_smoke_test_v1.py`（509 行）与策略默认参数**：ETF 冒烟脚本 0 新缺陷；`v23` 顶部默认 `DRY_RUN=True`、`ACCOUNT_ID="18890995"`、`BUY_OPEN_PRE_BURY=True`、各策略撤单时间与护利隔离全数对齐。

### 2. 第十轮新揪出并修平的 2 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R10-P1-1` | P1 | `_maintain_active_sell_slot` 存在三处耦合漏卖漏洞：① `sell_attempts >= 3` 早退门禁（原 `L1605`）置于 `14:57` 收盘集合竞价分支（原 `L1612`）之前，当连续追卖满 3 波且第 3 波遭 `57` 废单（同时前期已满 `sell_reject_cnt == 3`）或遭 `54` 意外撤单而 `can_sell > 0` 且无任何活单时，会永久阻断 `14:57` 无笼子跌停价兜底清仓；② `57` 废单重发（原 `L1553`）先将 oid 写入 `handled_oids` 再检查 `_is_sealed_dt`，瞬间封死跌停开板后永失次秒重发（`sell_attempts == 3` 时连带永久锁死）；③ `sell_error_pending`（原 `L1583`）在检查 `_is_sealed_dt` 与查单成功前即提前清零标记，跌停开板后丢失异步恢复机会 | ① 将 `sell_send_err_cnt >= 5` 提至最前，将 `14:57` 无笼子收盘集合竞价分支移至 `sell_attempts >= 3` 连续追卖上限之前（对 `sell_attempts >= 3` 新增 `closing_auction_tried` 单次防护，既有 `50/55` 仍原地锁定 `sell_done=True` 不加单）；② 在 `57` 重发与 `sell_error_pending` 分支均先判断 `_is_sealed_dt` 与 `ok_sl_err` 后再标记 `handled_oids` 或清零 `sell_error_pending`，确保跌停开板首秒立即恢复卖出 | `R10_01` |
| `R10-P1-2` | P1 | ① `_check_buy_single`（原 `L2699`）与 `_check_buy_basket`（原 `L2814`）重启防重接管时 `has_live_b` 查 `_ACTIVE_ORDER_STATUSES`（不含 `255`），而 `has_any_b` 查 `_ACTIVE_OR_FILLED_STATUSES`（含 `255`），导致重启时若买单处于未知态 `255` 会落入 `has_any_b` 分支被误锁 `slot["done"] = True`，进而跳过后续 `10:30`/`11:30`/`14:55` 超时撤单；② `_try_cancel_timeout_buy`（原 `L2648`）过截止时间遇 `255` 时因 `has_live_b == False` 直接置 `canceled = True` 弃单，一旦 `255` 随后落盘为 `50` 活单将全天漏撤 | ① 将 `_check_buy_single` 与 `_check_buy_basket` 的 `has_live_b` 统一改查 `_ACTIVE_OR_UNKNOWN_STATUSES`（含 `255`），确保 `255` 按在途活单接管并保持监控（`done=False`）；② `_try_cancel_timeout_buy` 增查状态 `255`，若非 `14:57` 禁撤期且存在 `255` 委托则返 `False` 暂缓置 `canceled=True`，待转为 `50` 后立即撤单或转为终态后安全收口 | `R10_02` |

### 3. 第十轮全量验证结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与静态门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,262` 行、`142,368` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向字节一致、`Python 3.6.8` AST 零违规（零注解/f-string/海象/内置 `round()`）、零 `_v23_state`；三份脚本（含清理 `W293` 后的 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)）`ruff`（`E,F,W,B`）全零告警；`v22` 原件与备份逐字节未改动。
- **全量回归结果**：**`Total = 110 | PASS = 110 | FAIL = 0`**（前九轮 `108` 项 + 第十轮 `R10_01`、`R10_02`）。
- **状态裁决**：**`FOUND 2 BUGS -> NEED ROUND 11 CONVERGENCE`**
## 十二、第十一轮独立冷眼总审（Round 11：`FOUND 3 BUGS -> NEED ROUND 12 CONVERGENCE`）

> 本轮由 Round 11 Zero-Defect Convergence Auditor 独立全量终审 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（原 `3,262` 行，修补后 `3,274` 行、`143,135` 字节）、[ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节，连续三轮 **0 新缺陷**）及 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（`3,824` 行，扩至 `113` 项单测）。第十轮改动核心路径正常，但全状态机冷血扫雷揪出并修平 **`3` 项真实缺陷（`1 P0 + 2 P1`）**，同步补齐 `R11_01` 至 `R11_03` 回归单测，全量跑通 **`113/113 PASS / 0 FAIL`**，按铁律提交 **Round 12 终极收敛签发**。

### 1. 第十轮 2 项改动与必核 4 项复核结论

1. **`closing_auction_tried` 与 `14:57` 路径**：`_new_sell_slot()` 正确初始化为 `False`；`14:57` 同步发单失败保持 `False` 允许 `2` 秒重试，遇 `57` 废单且 `sell_reject_cnt < 3` 时正常次秒重发，满上限且遇 `54` 时有效限次；唯当 `sell_attempts == 3` 进 `14:57` 首单发出后遭异步 `orderError_callback` 且在 `+2` 秒恢复发单同步失败（`sell_attempts` 回退至 `3` 且 `sell_last_send_failed=True`）时，原 `L1658` 会误截断重试（已纳入 `R11-P1-2` 修复）。
2. **跌停封死 `5` 分钟与开板恢复**：`_is_sealed_dt(tk, dt_floor)` 先于写入 `handled_oids` 与清零 `sell_error_pending` 执行，跌停期间零日志刷屏、零恢复键丢失，开板首秒立即恢复发单。
3. **买入状态 `255` 与 `ciccwm_etf_smoke_test_v1.py`**：`_check_buy_single` / `_check_buy_basket` / `_try_cancel_timeout_buy` 对 `255` 买单均正确接管并暂缓超时放弃，恢复为 `50`/`56`/`54` 后无缝衔接；`ciccwm_etf_smoke_test_v1.py`（`509` 行）逐行核查确认 **0 新缺陷**。

### 2. 第十一轮新揪出并修平的 3 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R11-P0-1` | P0 | `_check_buy_slot_health` 双保险 B `chase_pending` 分支（原 `L2273`）仍查 `_ACTIVE_ORDER_STATUSES`（不含 `255`）：当预埋单已部成（`tot_new > 0`）后撤单过渡为未知态 `255`，`has_live` 误判 `False` 且 `L2287` 因 `tot_new > 0` 提前放行切入 `chase_mode=True`，而 `L2722` 对 `chase_mode=True` 跳过防重门禁；一旦原 `255` 委托随后全成 `56`，次秒会按剩余预算发出第二笔买单造成最高 `180%` 重复超买；同时等待 `255`/`51` 期间 `L2280` 空耗 `chase_cancel_retry` 至 `3` 次导致死锁 | 将 `L2273` 改查 `_ACTIVE_OR_UNKNOWN_STATUSES` 涵盖 `255`；仅在 `_has_order_with_statuses_safe(..., _CANCELABLE_STATUSES)` 确认为真可撤状态时才调用 `_cancel_orders` 并递增 `chase_cancel_retry` | `R11_01` |
| `R11-P1-1` | P1 | `_maintain_active_sell_slot` 中 `57` 废单次秒重发（原 `L1551`）依赖 `_inspect_orders` 返回的 `active_cnt == 0`，而 `_inspect_orders` 将终结态 `53`（部成已撤）与 `56` 计入 `active_cnt`：当首波卖单 `12` 秒撤追成 `53`（未进 `handled_oids`），后续补单遇 `57` 废单时因 `active_cnt >= 1` 永久阻塞次秒重发；若恰逢 `sell_attempts == 3` 更会锁死全天卖单直至 `14:57` | 保持 `_inspect_orders` 对买入端与预挂止盈的既有语义不变，在 `L1551` 至 `L1556` 改用 `_has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)` 独立确认确无在途/未知卖单后立刻触发 `57` 次秒重发 | `R11_02` |
| `R11-P1-2` | P1 | ① 卖出重启恢复（原 `L1884`、`L2115`）、预挂止盈防重（原 `L1940`）、`sell_error_pending`（原 `L1584`）与 `can_sell > 0` 追卖（原 `L1758`）仍查 `_ACTIVE_ORDER_STATUSES` 遗漏 `255`，致过早盘 `09:35` 窗口重启遇 `255` 转 `57` 丢单、预挂止盈双挂或延迟期重卖；② `14:57` 首单触发 `closing_auction_tried=True` 后若遇异步 `orderError_callback` 且恢复发单同步失败（`sell_attempts` 回退至 `3` 且 `sell_last_send_failed=True`），原 `L1658` 误拦后续 `2` 秒重试 | ① 将上述全部状态检查统一升级为 `_ACTIVE_OR_UNKNOWN_STATUSES`（`can_sell > 0` 分支显式拦截 `255` 暂缓重发）；② `L1658` 增加 `(not slot.get("sell_last_send_failed"))` 放行条件确保同步失败可继续重试至 `5` 次上限 | `R11_03` |

### 3. 第十一轮全量验证结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与静态门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,274` 行、`143,135` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向字节一致、`Python 3.6.8` AST 零违规（零注解/f-string/海象/内置 `round()`）、零 `_v23_state`；三份脚本按 `ruff --select E,F,W,B --ignore E501`（`v23`/`etf` 排除 QMT 运行期注入内置名 `get_trade_detail_data`/`cancel`/`passorder`）全零告警；`v22` 原件与备份逐字节未改动。
- **全量回归结果**：**`Total = 113 | PASS = 113 | FAIL = 0`**（前十轮 `110` 项 + 第十一轮 `R11_01`、`R11_02`、`R11_03`）。
- **状态裁决**：**`FOUND 3 BUGS -> NEED ROUND 12 CONVERGENCE`**

## 十三、第十二轮系统性状态码闭环总审（Round 12：`FOUND 3 BUGS -> NEED ROUND 13 CONVERGENCE`）

> 本轮由 Round 12 Systematic Closure Auditor 执行全文件状态码元组与调用点系统性通扫，逐一审计 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（原 `3,274` 行，修补后 `3,288` 行、`143,848` 字节）中全部 `_ACTIVE_ORDER_STATUSES`、`_ACTIVE_OR_UNKNOWN_STATUSES`、`_ACTIVE_OR_FILLED_STATUSES`、`_CANCELABLE_STATUSES`、`_CLOSING_HOLD_STATUSES`、`_CLOSING_TRANSIT_STATUSES` 与 `_inspect_orders` 调用点，复核 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节，连续四轮 **0 新缺陷**）及 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（扩至 `3,976` 行、`116` 项单测）。第十一轮 `R11-P0-1`、`R11-P1-1`、`R11-P1-2` 零次生回归；系统性状态码矩阵通扫新揪出并修平 **`3` 项真实 P1 缺陷**，全部回归测试跑通 **`116/116 PASS / 0 FAIL`**，按铁律提交 **Round 13 最终零缺陷收敛签发**。

### 1. 第十一轮 3 项改动与状态码矩阵复核结论

1. **`R11-P0-1` / `R11-P1-1` / `R11-P1-2` 零次生回归**：双保险 B `chase_pending` 对未知态 `255` 正确拦截不重复下单且不消耗 `chase_cancel_retry`；卖出 `57` 次秒重发不再受早期 `53` 终结单阻塞；卖出与预挂止盈重启恢复、`sell_error_pending` 及 `14:57` 异步报错后同步失败重试闭环均正常工作。
2. **全量状态码元组分布核验**：经全局通扫后，全脚本所有未终结活单判定（除 `_try_cancel_timeout_buy` 显式拆分 `_ACTIVE_ORDER_STATUSES` + `(255,)` 打日志与 `_maintain_active_sell_slot` 显式前置 `(255,)` 拦截外）已 100% 收敛到 `_ACTIVE_OR_UNKNOWN_STATUSES`（含 `255`）；全部 3 处 `_inspect_orders` 调用点均已彻底免疫终结态 `53`/`56` 阻塞。
3. **`ciccwm_etf_smoke_test_v1.py`（509 行）**：全量核对 `_ACTIVE_STATUSES`、`_ACTIVE_OR_FILLED`、`baseline_oids`、3 参 `orderError_callback`、午休 `113000 <= hhmmss < 130000` 及 `0.001` 精度笼子，连续四轮 **0 新缺陷**。

### 2. 第十二轮系统性通扫揪出并修平的 3 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R12-P1-1` | P1 | `_CANCELABLE_STATUSES`（原 `L77`）仍残留 `52`（`部成待撤`，与 `51` 同属已发撤单过渡态）：当部成 `55` 委托撤单转入 `52` 且柜台确认滞后超 `2` 秒时，双保险 B `chase_pending`（`L2289`）误判仍可撤单，重复调 `_cancel_orders` 并每 `2` 秒空耗 `chase_cancel_retry` 至 `3` 次上限（若撤单失败回退 `55` 即死锁）；卖单及买单超时撤单路径亦会对 `52` 误发撤单请求 | 将 `_CANCELABLE_STATUSES` 收紧为 `(48, 49, 50, 55)`（排除待撤 `51`/`52` 与未知 `255`），同步更新 `_cancel_orders` 文档与 `MockBroker.cancel` 沙箱对齐实盘语义 | `R12_01` |
| `R12-P1-2` | P1 | `_maintain_active_sell_slot` 在 `can_sell > 0` 路径（原 `L1768` 至 `L1783`）查得 `has_tp_live` 或 `has_sl_live` 后，仅在 `c_tp > 0` 或 `c_st > 0` 时 `return`：若遇 `SELL_TAG` 或 `TP_TAG` 处于待撤 `51`/`52`（`POSITION` 提前解冻但 `ORDER` 尚未转 `54`/`53`）、或 `48`/`49` 尚未分配合同号 `m_strOrderSysID`、或 `cancel()` 返回 `False`，`_cancel_orders` 返回 `0`，函数直接穿透至 `L1788` 发出重复卖单 | 对齐 `can_sell == 0` 与 `14:57` 口径：一旦 `ok_tp` / `ok_sl` 确认存在活跃或待撤 `TP_TAG` / `SELL_TAG` 委托，无论 `_cancel_orders` 返回值是否大于 `0`，均按 `2` 秒退避刷新 `sell_last_ts` 并直接 `return`，彻底封死同刻重卖 | `R12_02` |
| `R12-P1-3` | P1 | ① `_check_pre_tp_health`（原 `L1818` 至 `L1820`）未先核验 `_ACTIVE_OR_UNKNOWN_STATUSES` 且直接依赖 `_inspect_orders` 返回的 `active_cnt`（含终结态 `53`/`56`）：当预挂止盈 `TP_TAG` 部分成交并撤单转成 `53`（余股仍可卖）时，`active_cnt >= 1` 永久早退锁死 `pre_tp_sent=True`，令盘口失去止盈挂单保护且 `[卖点 3]` 越线兑现永久失灵，亦阻断后续 `57`/`orderError` 恢复；② `_check_buy_slot_health`（原 `L2415`、`L2442`）外层仍查 `_ACTIVE_ORDER_STATUSES`（缺 `255`）且混用硬编码元组，与 `_try_cancel_timeout_buy` 多单并发 `255` 收口存在局部缝隙 | ① `_check_pre_tp_health` 先以 `_has_order_with_statuses_safe(..., _ACTIVE_OR_UNKNOWN_STATUSES)` 拦截真在途及 `ORDER` 查询异常，再在 `can_tp > 0` 时通过 `_inspect_orders(..., include_53_as_can=True)` 将未处理 `53` 纳入撤单重试解锁并清零 `pre_tp_error_pending`；② 统一 `_check_buy_slot_health` `L2425`/`L2452` 为 `_ACTIVE_OR_UNKNOWN_STATUSES`，重试解锁同时清零 `order_error_pending` / `sell_error_pending`，`_try_cancel_timeout_buy` 补齐 `has_unk_b` 并发防漏拦截 | `R12_03` |

### 3. 第十二轮全量验证结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与静态门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,288` 行、`143,848` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向字节一致、`Python 3.6.8` AST 零违规（零注解/f-string/海象/内置 `round()`）、零 `_v23_state`；三份脚本按 `ruff --select E,F,W,B --ignore E501`（`v23`/`etf` 排除 QMT 运行期注入内置名 `get_trade_detail_data`/`cancel`/`passorder`）全零告警；`v22` 原件与备份逐字节未改动。
- **全量回归结果**：**`Total = 116 | PASS = 116 | FAIL = 0`**（前十一轮 `113` 项 + 第十二轮 `R12_01`、`R12_02`、`R12_03`）。
- **状态裁决**：**`FOUND 3 BUGS -> NEED ROUND 13 CONVERGENCE`**

## 十四、第十三轮独立冷眼总审（Round 13：`FOUND 2 BUGS -> NEED ROUND 14 CONVERGENCE`）

> 本轮由 Round 13 Zero-Defect Convergence Auditor 独立复核第十二轮 `R12-P1-1` / `R12-P1-2` / `R12-P1-3` 全闭环，并逐行穿刺 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（原 `3,288` 行，修补后 `3,289` 行、`143,811` 字节）、[ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节，连续五轮 **0 新缺陷**）及 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（扩至 `4,058` 行、`118` 项单测）。第十二轮 3 项改动本身零次生回归；但在跨时窗/异常态状态机终审中新揪出并当场修平 **`2` 项真实 P1 缺陷**，同步补齐 `R13_01` 与 `R13_02` 并跑通 **`118/118 PASS / 0 FAIL`**，按铁律回报 **`FOUND 2 BUGS -> NEED ROUND 14 CONVERGENCE`**。

### 1. 第十二轮 3 项改动复核结论（全部安全无次生回归）

1. **`R12-P1-1`（`_CANCELABLE_STATUSES = (48, 49, 50, 55)`）**：全文件撤单入口 `_cancel_orders` 统一排除待撤 `51`/`52` 与未知 `255`；双保险 B `chase_pending` 与 `_try_cancel_timeout_buy` 对 `52` 静默等待至终态 `53`/`54` 再继续，既不重撤也不耗 retry 配额、无死锁。
2. **`R12-P1-2`（`_maintain_active_sell_slot` `can_sell > 0` 退避锁）**：`TP_TAG` 或 `SELL_TAG` 处于 `51`/`52`/`48`（空合同号）时无论 `_cancel_orders` 返回值是否为 `0` 均按退避刷新并 `return`，完全杜绝重发重复卖单，待撤成 `54`/`53` 后立即续卖且可无阻衔接 `14:57` 收盘集合竞价。
3. **`R12-P1-3`（`_check_pre_tp_health` `include_53_as_can=True` 与买单 `255` 统一）**：预挂止盈部撤 `53` 在 `can_tp > 0` 时正常解锁重挂/越线兑现且不产生无限重挂循环；`_check_buy_slot_health` 与 `_try_cancel_timeout_buy` 对 `255` 并发混合委托均完整接管与延迟放弃，无漏解与错锁。

### 2. 第十三轮新揪出并修平的 2 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R13-P1-1` | P1 | ① `_check_pre_tp_health` 在 `TP_TAG` 满 `2` 次重挂上限（或 `orderError` 满 `5` 次）置 `pre_tp_canceled=True` 后仍保留 `pre_tp_sent=True`，而 `[卖点 3]`（原 `L1945`）只判断 `not slot["pre_tp_sent"]`，导致 `s_5ban`/`s_20cm`/`s_pry`/`s_high` 遇卖单 2% 笼子拒单置 `pre_tp_canceled=True` 后，盘中股价后续真涨破 `SELL_PRE_LIMIT_TP_PX` 时永久漏单；② `_check_pre_tp_health`（原 `L1808`）在 `14:50:00` 即停检，`14:50` 至 `14:59:50` 期间若 `TP_TAG` 遭撤单/部撤 `53` 且 `SELL_1455_MODE="NONE"`，后续越线同样永久漏卖 | ① `[卖点 3]` 越线兑现分支改判 `((not slot["pre_tp_sent"]) or slot["pre_tp_canceled"])`（`elif` 重挂分支仍保持 `not slot["pre_tp_sent"] and hhmmss < 145000`，绝不循环重挂 `TP_TAG`）；② `_check_pre_tp_health` 监控窗延展对齐至 `14:59:50`（由 `sell_active`/`sell_done` 卫兵防越界），确保 `14:50` 后 `53`/`54` 也能解锁并由越线分支兑现 | `R13_01` |
| `R13-P1-2` | P1 | `_maintain_active_sell_slot` 在 `12` 秒防跳水追卖（`sell_attempts >= 1`）撤单后，若 `can_sell == 0` 期间遇到 `51`/`52` 待撤过渡态（原 `L1753`）或补撤 `TP_TAG`（原 `L1735`/`L1777`），或 `can_sell > 0` 期间遇到 `255` 未知态（原 `L1769`），误将 `sell_last_ts` 设为 `now_tsec`（而非 `recheck_ts = now_tsec - 10`），致使撤单解冻一旦完成立刻触发整整 `12` 秒误冻结冷却而非预期的 `2` 秒解冻轮询重追 | 将 `recheck_ts = now_tsec if (slot["sell_attempts"] == 0 or slot.get("sell_last_send_failed")) else (now_tsec - 10)` 统一前移并覆盖连续竞价撤单解冻与 `255` 等待全部 `6` 个回写点，保证解冻后 `2` 秒内立即发出追卖委托 | `R13_02` |

### 3. 第十三轮全量验证结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与静态门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,289` 行、`143,811` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向字节一致、`Python 3.6.8` AST 零违规（零注解/f-string/海象/内置 `round()`）、零 `_v23_state`；三份脚本按 `ruff --select E,F,W,B --ignore E501`（`v23`/`etf` 排除 QMT 注入名 `get_trade_detail_data`/`cancel`/`passorder`）全零告警；`v22` 原件与备份逐字节未改动。
- **全量回归结果**：**`Total = 118 | PASS = 118 | FAIL = 0`**（前十二轮 `116` 项 + 第十三轮 `R13_01`、`R13_02`）。
- **状态裁决**：**`FOUND 2 BUGS -> NEED ROUND 14 CONVERGENCE`**

## 十五、第十四轮独立冷眼总审（Round 14：`FOUND 1 BUG -> NEED ROUND 15 CONVERGENCE`）

> 本轮由 Round 14 Zero-Defect Convergence Auditor 独立复核第十三轮 `R13-P1-1` 与 `R13-P1-2` 零次生回归，并逐行通扫 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（原 `3,289` 行，修补后 `3,322` 行、`145,407` 字节）、[ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节，连续六轮 **0 新缺陷**）及 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（扩至 `4,139` 行、`119` 项单测）。第十三轮 2 项改动确认无次生漏洞；在《反攻》多股篮子盘中重启接管与后续重试资金核算闭环中新揪出并当场修平 **`1` 项真实 P1 缺陷**，同步补齐 `R14_01` 并跑通 **`119/119 PASS / 0 FAIL`**，按铁律回报 **`FOUND 1 BUG -> NEED ROUND 15 CONVERGENCE`**。

### 1. 第十三轮 2 项改动复核结论（全部安全无次生回归）

1. **`R13-P1-1`（`[卖点 3]` 越线条件 + `_check_pre_tp_health` 延展至 `14:59:50`）**：`pre_tp_canceled=True` 与 `14:50` 后 `53`/`54` 解锁均能触发越线立即兑现；`elif (not slot["pre_tp_sent"]) and hhmmss < 145000` 严格阻止 `14:50` 后重挂 `TP_TAG` 与 `pre_tp_canceled=True` 死循环；`14:55` 期间不与 `[卖点 7]` 冲突，且 `SELL_1455_MODE="NONE"` 下可安全衔接尾盘越线止盈。
2. **`R13-P1-2`（`recheck_ts` 统一覆盖连续竞价撤单解冻与 `255` 等待全回写点）**：`sell_attempts >= 1 and not sell_last_send_failed` 写 `now_tsec - 10`（配合 `wait_sec=12` 实现精准 `2` 秒轮询，跨午休 `_trading_now_sec()` 亦精确为 `2` 秒），`sell_attempts == 0` 或 `sell_last_send_failed=True` 写 `now_tsec`（配合 `wait_sec=2`），既无 `0` 秒狂刷亦无提前撤单或 `12` 秒误冷却。

### 2. 第十四轮新揪出并修平的 1 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R14-P1-1` | P1 | `_check_buy_basket` 在盘中重启接管在途买单（`has_live_b=True`）时，仅置 `slot["sent"]=True` 而未将旧挂单已冻结金额计入 `slot["committed_cash"]`（留 `0.0`），随后 `_G_STATE["basket_ref_avail"]` 仅按当前剩余自由资金 `avail` 采样；当任意另一腿新下买单占满 `committed_cash`，而被接管的旧腿在 `09:30` 遭遇 `57` 废单或 `54` 意外撤单退款后，重试路径算得 `async_avail = ref_avail - other_committed` 跌至近零元，致 `eff_avail` 被误掐死并永久漏买（含全 3 腿接管后先后遭 `57`/`54` 场景） | 新增 `_inspect_live_buy_commit_cash` 按柜台活跃买单未成余量计算 `_calc_order_commit_cash(rem, limit_px)` 并在 `has_live_b` 接管时回填 `slot["committed_cash"]`；初始化 `basket_ref_avail` 时叠加当前已占用但未撤单槽位资金 `avail + already_committed`，确保任何被接管腿解冻退款时释放完整 `1/3` 额度且保持异步防超买守恒 | `R14_01` |

### 3. 第十四轮全量验证结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与静态门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,322` 行、`145,407` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向字节一致、`Python 3.6.8` AST 零违规（零注解/f 字符串/海象/内置 `round()`）、零 `_v23_state`；三份脚本按 `ruff`（`E,F,W,B` 忽略 `E501`，`v23`/`etf` 排除 `get_trade_detail_data`/`cancel`/`passorder`）全零告警；`v22` 原件与备份逐字节未改动。
- **全量回归结果**：**`Total = 119 | PASS = 119 | FAIL = 0`**（前十三轮 `118` 项 + 第十四轮 `R14_01`）。
- **状态裁决**：**`FOUND 1 BUG -> NEED ROUND 15 CONVERGENCE`**

## 十六、第十五轮独立冷眼总审（Round 15：`FOUND 1 BUG -> NEED ROUND 16 CONVERGENCE`）

> 本轮由 Round 15 Zero-Defect Convergence Auditor 独立全量复核第十四轮 `R14-P1-1`（`_inspect_live_buy_commit_cash` 与 `basket_ref_avail`）、[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（原 `3,322` 行，修补后 `3,403` 行、`149,350` 字节）、[ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节，连续七轮 **0 新缺陷**）及 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（扩至 `4,296` 行、`121` 项单测）。`_inspect_live_buy_commit_cash` 对 `None`/负值/`NaN`/查单异常/多单叠加与部成 `55` 均安全防御；在《反攻》多股篮子及单票 `57`/`54`/`orderError` 资金解冻滞后与全 `3` 腿重启后 `53` 退回现金守恒上新揪出并当场修平 **`1` 项真实 P1 缺陷**，同步补齐 `R15_01` 与 `R15_02` 并跑通 **`121/121 PASS / 0 FAIL`**，按铁律回报 **`FOUND 1 BUG -> NEED ROUND 16 CONVERGENCE`**。

### 1. 第十四轮 `R14-P1-1` 与 `ciccwm_etf_smoke_test_v1.py` 专项复核结论

1. **`_inspect_live_buy_commit_cash` 字段兼容与防御**：核验 `_safe_int` 与 `_safe_pos_float` 对 `None`、`0`、负值、`NaN`/`Inf`、`traded > orig`、查单返回 `None` 或抛异常均安全回退 `0.0`；多笔 `_ACTIVE_OR_UNKNOWN_STATUSES` 在途单按逐笔余量 `orig - traded` 叠加 `_calc_order_commit_cash(rem, lpx)`，部成 `55` 仅计未成冻结部分。
2. **`basket_ref_avail = avail + already_committed` 四场景检验**：全 `3` 腿重启、半数重启、同步成交已扣款以及后续腿异步未扣款下，既有在途占用与后续扣减均可守恒，仅当 `rem_legs == 0` 全接管后遭遇 `m_dAvailable` 解冻滞后或前序 `55->53` 退现时存在缺口（已于 `R15-P1-1` 补平）。
3. **`ciccwm_etf_smoke_test_v1.py`（509 行）**：逐行复核 `0.001` 元精度 `_round3`、`100` 份硬上限、`baseline_oids` 防重复买入、`3` 参 `orderError_callback`、午休 `113000 <= hhmmss < 130000` 门禁及 `T+0` 买卖与资金回笼闭环，连续七轮 **0 新缺陷**。

### 2. 第十五轮新揪出并修平的 1 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R15-P1-1` | P1 | ① 《反攻》篮子与单票在 `57`/`54`/`orderError` 解锁重发时缺少与 `R6-P0-1` 对齐的 `m_dAvailable` 解冻延迟防护：当 `ORDER` 已更新为 `57`/`54` 而账户 `m_dAvailable` 滞后 `1` 秒且凑手零头 `>= eff_min`（`6,667` 元，如两只 `688` 科创股留约 `1` 万元零头）或单票 `BUY_CASH_RATIO < 1.0` 时，全 `3` 腿重启未设预算会直接拿零头锁死 `basket_total_budget` 与 `basket_ref_avail`（永久丢失该腿约 `10` 万额度），既有预算下亦会立即按 `10%` 零头发出残废小单并锁死 `done=True`；② 全 `3` 腿重启 `rem_legs == 0` 时未提前锚定 `basket_ref_avail`，若其中部成 `55` 委托先转 `53` 退回剩余现金后另一腿再遇 `57`，`L2916` 直接用膨胀后的 `avail` 分配预算致重试腿突破 `1/3` 等权上限 | ① `_new_buy_slot` 新增 `retry_thaw_need` / `retry_thaw_ts`，在 `_check_buy_slot_health` 解锁 `57`/`54`/`orderError` 时记录拟解冻金额 `unfreeze_c`；`_check_buy_basket` 锁定总预算前按全部可重发腿 `tot_thaw_need` 聚合等待（单票与篮子单腿发送前亦校验 `exp_thaw`），若 `m_dAvailable` 滞后则最多等待 `5` 秒（到账 `>=95%` 零延迟放行，满 `5` 秒兜底释放防死锁）；② 全 `3` 腿重启接管时若全部活单均已核算出正占用资金，立即锚定 `basket_ref_avail = avail + adopted_commit` 并在计算 `base_budget` 时取 `free_pool = min(avail, max(0.0, basket_ref_avail - already_committed))` 严格守恒 `1/3` 等权 | `R15_01`, `R15_02` |

### 3. 第十五轮全量验证结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与静态门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,403` 行、`149,350` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向字节一致、`Python 3.6.8` AST 零违规（零注解/f 字符串/海象/内置 `round()`）、零 `_v23_state`；三份脚本按 `ruff --select E,F,W,B --ignore E501`（`v23`/`etf` 排除 QMT 注入名 `get_trade_detail_data`/`cancel`/`passorder`）全零告警；`v22` 原件与备份逐字节未改动。
- **全量回归结果**：**`Total = 121 | PASS = 121 | FAIL = 0`**（前十四轮 `119` 项 + 第十五轮 `R15_01`、`R15_02`）。
- **状态裁决**：**`FOUND 1 BUG -> NEED ROUND 16 CONVERGENCE`**


## 十七、第十六轮独立冷眼总审（Round 16：`FOUND 2 BUGS -> NEED ROUND 17 CONVERGENCE`）

> 本轮由 Round 16 Zero-Defect Convergence Auditor 独立全量复核第十五轮 `R15-P1-1`（`retry_thaw_need`/`retry_thaw_ts` 全生命周期与 `free_pool = min(avail, max(0.0, basket_ref_avail - already_committed))` 守恒闭环）、[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（原 `3,403` 行，修补后 `3,406` 行、`149,619` 字节）、[ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节，连续八轮 **0 新缺陷**）及 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（扩至 `4,365` 行、`123` 项单测）。第十五轮改动自身在《反攻》篮子全 3 腿重启、单腿先成后两腿重发与 `55->53` 退现 `1/3` 等权守恒下零次生回归；但在单票路径与 `retry_thaw_need` 的交叉边界上新揪出并当场修平 **`2` 项真实 P1 缺陷**，同步补齐 `R16_01` 与 `R16_02` 并跑通 **`123/123 PASS / 0 FAIL`**，按铁律回报 **`FOUND 2 BUGS -> NEED ROUND 17 CONVERGENCE`**。

### 1. 第十五轮 `R15-P1-1` 与 `ciccwm_etf_smoke_test_v1.py` 专项复核结论

1. **`retry_thaw_need` / `retry_thaw_ts` 全生命周期**：`_new_buy_slot`（`L128-L129`）正确初始化为 `0.0`/`0`；`_check_buy_slot_health` 在 `order_error_pending`（`L2508-L2509`）与 `bad_keys`（`L2528-L2529`）解锁时按 `prev_c - base_c` 记录 `unfreeze_c`；`_check_buy_basket`（`L2952-L2978` 聚合等待与 `L3013-L3022` 单腿等待）及 `_check_buy_single`（`L2769-L2784`）均使用 `_trading_now_sec()` 折叠午休并保留 `5` 秒兜底释放，绝不卡死重试、亦不影响正常首单。
2. **`free_pool` 与 `basket_ref_avail` 等权守恒**：全 3 腿重启（`rem_legs == 0`）仅在全部活跃接管腿均核算出正占用资金时锚定 `basket_ref_avail = avail + adopted_commit`，并在计算 `base_budget` 时取 `free_pool = min(avail, max(0.0, basket_ref_avail - already_committed))`；单腿先成、`55->53` 退现、资金不足 1 手跳过与满 `5` 秒兜底场景下均严格守恒且零死锁。
3. **`ciccwm_etf_smoke_test_v1.py`（509 行）**：逐行复核 `_round3` `0.001` 元精度、`100` 份硬限、`baseline_oids` 防重复买入、`3` 参 `orderError_callback`、午休 `113000 <= hhmmss < 130000` 门禁及 `T+0` 买卖与资金回笼闭环，连续八轮 **0 新缺陷**。

### 2. 第十六轮新揪出并修平的 2 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R16-P1-1` | P1 | `_check_buy_single`（原 `L2800-L2804`）在盘中重启防重单接管单票在途买单（`has_live_b=True`）时，未像 `_check_buy_basket`（`L2918-L2919`）那样调用 `_inspect_live_buy_commit_cash(BUY_CODE, BUY_TAG)` 回填 `slot["committed_cash"]`（留为 `0.0`）：当 `BUY_CASH_RATIO < 1.0` 或大资金/高价股留余零头 `>= BUY_MIN_CASH`（`20,000` 元）且重启后遭遇 `57`/`54`/`orderError` 并伴随 `m_dAvailable` 解冻滞后 `1` 秒时，`unfreeze_c` 算得 `0.0`，`retry_thaw_need` 失效，导致直接拿零头下残废小单并锁死 `done=True` | 在 `_check_buy_single` `has_live_b` 接管分支新增 `if slot["committed_cash"] <= 0.0: slot["committed_cash"] = _inspect_live_buy_commit_cash(BUY_CODE, BUY_TAG)`，对齐篮子接管口径，确保单票重启后遇 `57`/`54`/`orderError` 同样受 `5` 秒解冻门禁保护 | `R16_01` |
| `R16-P1-2` | P1 | `_check_buy_single`（原 `L2775`）直接比较 `avail < exp_thaw * 0.95`，但未折算 `_execute_open_direct_for_slot` 随后传入 `_calc_buy_shares` 的 `BUY_CASH_RATIO` 缩放因子：当 `BUY_CASH_RATIO <= 0.51`（如半仓 `BUY_CASH_RATIO=0.50`，`10` 万本金 `09:26` 冻结 `5` 万留 `5` 万自由现金）且遇 `57`/`54`/`orderError` 伴随 `m_dAvailable` 滞后 `1` 秒时，未解冻的 `5` 万自由现金已满足 `50,000 >= 50,000 * 0.95`，直接放行并按 `50,000 * 0.50 = 25,000` 买入仅目标半仓的一半（`25%` 仓位） | 引入 `eff_cr = BUY_CASH_RATIO if ((not slot["chase_mode"]) and BUY_FIXED_SHARES == 0 and BUY_CASH_RATIO > 0.0) else 1.0`，改为核验 `avail < (exp_thaw * 0.95) / eff_cr`，半仓等待 `m_dAvailable` 完整解冻回笼至 `10` 万后再按 `50%` 满额买入，同时保留 `BUY_MAX_CASH` 充裕时零多余等待与 `5` 秒超时兜底 | `R16_02` |

### 3. 第十六轮全量验证结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与静态门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,406` 行、`149,619` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向字节一致、`Python 3.6.8` AST 零违规（零注解/f 字符串/海象/内置 `round()`）、零 `_v23_state`；三份脚本按 `ruff --select E,F,W,B --ignore E501`（`v23`/`etf` 排除 QMT 注入名 `get_trade_detail_data`/`cancel`/`passorder`）全零告警；`v22` 原件与备份逐字节未改动。
- **全量回归结果**：**`Total = 123 | PASS = 123 | FAIL = 0`**（前十五轮 `121` 项 + 第十六轮 `R16_01`、`R16_02`）。
- **状态裁决**：**`FOUND 2 BUGS -> NEED ROUND 17 CONVERGENCE`**
## 十八、第十七轮独立冷眼总审（Round 17：`FOUND 2 BUGS -> NEED ROUND 18 CONVERGENCE`）

> 本轮由 Round 17 Zero-Defect Convergence Auditor 独立全量复核第十六轮 `R16-P1-1` 与 `R16-P1-2`（`_check_buy_single` `L2775` 至 `L2805`），确认第十六轮 2 项改动自身在 `BUY_FIXED_SHARES > 0`、`BUY_MAX_CASH > 0`、`BUY_CASH_RATIO = 0.995` 与 `0.50` 下于正常解冻、解冻滞后及 `5` 秒超时兜底边界均无除零、无卡死、无次生回归；同时确认 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）连续九轮 **0 新缺陷**。但在向全文件扩展深挖 `BUY_CASH_RATIO < 1.0`（如半仓 `0.50`）与《反攻》多股篮子重启及 `BUY_FIXED_SHARES` 双保险交叉路径时，新揪出并当场修平 **`2` 项真实 P1 缺陷**，同步补齐 `R17_01` 与 `R17_02` 回归单测，目前 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,421` 行、`150,561` 字节）与 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（`4,488` 行、`125` 项单测）跑通 **`125/125 PASS / 0 FAIL`**，按铁律回报 **`FOUND 2 BUGS -> NEED ROUND 18 CONVERGENCE`**。

### 1. 第十六轮 2 项改动与 `ciccwm_etf_smoke_test_v1.py` 复核结论

1. **`R16-P1-1`（`_check_buy_single` `has_live_b` 重启回填 `committed_cash`）**：与 `_check_buy_basket` 口径对称，单票重启接管 `50`/`55`/`255` 在途买单时精确按未成余量回填 `committed_cash`，后续遭遇 `57`/`54`/`orderError` 伴随 `m_dAvailable` 滞后时能正确触发 `5` 秒解冻门禁，绝不拿零头下残废小单。
2. **`R16-P1-2`（`eff_cr` 缩放与 `(exp_thaw * 0.95) / eff_cr`）**：`_validate_config` 与 `BUY_CASH_RATIO > 0.0` 双重保护杜绝除零；`_trading_now_sec()` 折叠午休保证单调递增且满 `5` 秒必释放绝不卡死；`BUY_FIXED_SHARES > 0`、`BUY_MAX_CASH > 0`（充裕零多余等待）、半仓 `0.50` 与全仓 `0.995` 下均工作准确。
3. **`ciccwm_etf_smoke_test_v1.py`（`509` 行）**：逐行复核 `_round3`、`100` 份硬限、`baseline_oids` 防重、`3` 参 `orderError_callback`、午休 `113000 <= hhmmss < 130000` 与 `T+0` 买卖资金回笼，连续九轮 **0 新缺陷**。

### 2. 第十七轮新揪出并修平的 2 项真实缺陷

| 编号 | 级别 | 根因定位 | 落地修法 | 回归验证 |
|---|---|---|---|---|
| `R17-P1-1` | P1 | `_check_buy_basket` 在 `BUY_CASH_RATIO < 1.0`（如半仓 `0.50`）且发生盘中重启时存在两处预算越权放大漏洞：① 原 `free_pool = min(avail, basket_ref_avail - already_committed)` 后再乘 `BUY_CASH_RATIO`（`L2994` 至 `L2995`），将未动用的 `(1 - BUY_CASH_RATIO)` 留存现金也混入重算池并把其他腿凑手整百余头转嫁给剩余/重发腿，致 `3/3` 重启遇 `57` 或 `2/3` 重启补第 `3` 腿时单腿预算从 `5` 万元膨胀至 `7.5` 万至 `10` 万元（翻倍打破 `1/3` 等权与半仓总上限）；② 重启前已成交 `56` 腿（`has_any_b=True, tot_new>0`）的 `committed_cash` 保持 `0.0`，致 `basket_ref_avail` 丢账并进一步放大在途腿重发额度 | ① `_new_buy_slot` 新增 `pre_filled_amt`，在篮子重启接管 `has_live_b` 与已拦截 `has_any_b` 时同步记录重启动前已成交金额（不混入未成冻结 `committed_cash`，保证 `async_avail` 零漂移）；② 预算重算改按 `orig_pool = basket_ref_avail + pre_filled_sum` 还原初始总池，取 `min(avail, max(0.0, orig_pool * BUY_CASH_RATIO - already_committed - pre_filled_sum), orig_pool * BUY_CASH_RATIO * rem_legs / len(codes))`（仅当存在在途或当日已成挂单占资时启用等权上限，保留无挂单老仓兼容路径），严格守恒 `1/N` 与 `BUY_CASH_RATIO` | `R17_01` |
| `R17-P1-2` | P1 | `_execute_open_direct_for_slot` 在 `09:26` 预埋记录 `pre_bury_budget`（原 `L2604`）时无条件将 `cash_budget` 乘以 `BUY_CASH_RATIO`，忽略了 `BUY_FIXED_SHARES > 0` 时 `_calc_buy_shares` 已忽略 `BUY_CASH_RATIO` 的语义；当配置 `BUY_FIXED_SHARES = 4000` 叠加 `BUY_CASH_RATIO = 0.50`（或全仓紧贴边缘 `0.995`）且 `09:30:03` 触发双保险 B 时，若已成金额超过缩水后的 `pre_bury_budget`，`L2370` 直接误锁 `done=True` 永久丢弃余股，或于 `L2816` 压低 `eff_avail` 致余股追单遭资金不足拒单 | ① `_execute_open_direct_for_slot` 在 `fixed_shares > 0` 时置 `eff_cr_arg = 1.0` 计算 `pre_bury_budget`，仅受 `BUY_MAX_CASH` 约束，与 `_calc_buy_shares` 及 `R16-P1-2` 完全对齐；② `_check_buy_slot_health` `rem_budget <= 0.0` 终止条件限定为 `(is_basket or BUY_FIXED_SHARES == 0)`，固定股数补追严格以 `rem_fixed` 为准 | `R17_02` |

### 3. 第十七轮全量验证结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **编码与静态门禁**：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,421` 行、`150,561` 字节）与 [ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向字节一致、`Python 3.6.8` AST 零违规（零注解/f 字符串/海象/内置 `round()`）、零 `_v23_state`、零未初始化字典键；三份脚本按 `ruff --select E,F,W,B --ignore E501`（`v23`/`etf` 排除 `get_trade_detail_data`/`cancel`/`passorder`）全零告警；`v22` 原件与备份逐字节未改动。
- **全量回归结果**：**`Total = 125 | PASS = 125 | FAIL = 0`**（前十六轮 `123` 项 + 第十七轮 `R17_01`、`R17_02`）。
- **状态裁决**：**`FOUND 2 BUGS -> NEED ROUND 18 CONVERGENCE`**

## 十九、第十八轮独立冷眼终审（Round 18：`CONVERGED: 0 NEW BUGS FOUND`）

> 本轮由第十八轮终极零缺陷收敛签发官（Round 18 Zero-Defect Convergence Auditor）独立执行全量冷眼终审：逐行复核第十七轮 `R17-P1-1` 与 `R17-P1-2` 全部边界组合（含全仓 `0.995`、半仓 `0.50`、`BUY_MAX_CASH > 0`、`BUY_FIXED_SHARES > 0`、零重启正常开盘、半途重启 `3/3` / `56+2/3` / `2/3` / 无挂单老仓 / `55` 部成接管与双保险 B 补追），同步全量审阅 [v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（`3,421` 行、`150,561` 字节）、[ciccwm_etf_smoke_test_v1.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/ciccwm_etf_smoke_test_v1.py)（`509` 行、`21,457` 字节）与 [test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（`4,488` 行、`125` 项单测）并实跑全部静态与动态门禁。确证 **0 新缺陷（0 P0 / 0 P1 / 0 P2）**，正式签发终极收敛签章。

### 1. 第十七轮 2 项改动零次生回归专项复核

1. **`R17-P1-1`（`pre_filled_amt` 与 `orig_pool` 预算守恒闭环）**：
   - **初始化与赋值隔离**：`_new_buy_slot`（`L130`）初始化 `pre_filled_amt = 0.0`；`_check_buy_basket` 仅在重启防重单接管 `has_live_b`（`L2925` 至 `L2927`）或拦截 `has_any_b`（`L2932` 至 `L2935`）时记录历史已成金额 `pf_amt`，绝不混入未成冻结 `committed_cash`，保证 `async_avail = ref_avail - other_committed` 零漂移；
   - **全路径守恒检验**：全仓 `0.995` 与半仓 `0.50` 下，无论是零重启正常开盘（`pre_filled_sum = 0`、`already_committed = 0`、`cap_equal` 不触发）、全 `3` 腿在途重启遇 `57`、`1/3` 已成 `56` 加 `2/3` 在途重启、`2/3` 在途重启补第 `3` 腿，还是 `55` 部成未全成重启，均按 `orig_pool = basket_ref_avail + pre_filled_sum` 精准还原初始可用总池，且 `target_pool` 同步受 `orig_pool * BUY_CASH_RATIO - already_committed - pre_filled_sum` 与 `cap_equal` 约束，叠加 `BUY_MAX_CASH > 0` 时 `cap_rem = BUY_MAX_CASH * (rem_legs / len(codes))` 仍生效，无挂单老仓（`has_any_b=False, tot_new>0`）兼容路径亦完整保留，无重复扣减或预算归零风险。
2. **`R17-P1-2`（`BUY_FIXED_SHARES > 0` 叠 `BUY_CASH_RATIO < 1.0` 双保险 B）**：
   - `_execute_open_direct_for_slot`（`L2605`）在 `fixed_shares > 0` 时置 `eff_cr_arg = 1.0` 计算 `pre_bury_budget`（仅受 `BUY_MAX_CASH` 封顶），与 `_calc_buy_shares`（`L715` 至 `L730`）及 `R16-P1-2` 完全一致；
   - `_check_buy_slot_health`（`L2359` 至 `L2379`）在固定股数分支严格以 `rem_fixed = max(0, BUY_FIXED_SHARES - filled_shares)` 判定完成态，并将 `rem_budget <= 0.0` 终止门禁限定为 `(is_basket or BUY_FIXED_SHARES == 0)`（`L2371`）；`_check_buy_single`（`L2818`）在 `rem_budget == 0.0` 时安全回退 `avail`，既不会超买指定股数，也不会在部分成交超半仓金额时误停丢单。

### 2. 全代码完整性与第十八轮实测门禁结果

- **运行单测**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py` -> **`Total = 125 | PASS = 125 | FAIL = 0`**。
- **编码与 Python 3.6.8 门禁**：`v23_bigqmt_semi_auto_executor.py`（`3,421` 行、`150,561` 字节）与 `ciccwm_etf_smoke_test_v1.py`（`509` 行、`21,457` 字节）均首行 `#encoding:gbk`、严格 `GBK` 双向字节一致、`Python 3.6.8` AST 零违规（零注解/f 字符串/海象/内置 `round()`）、零 `_v23_state`、零未初始化 `_G_STATE`/`slot` 字典键；`v22_bigqmt_semi_auto_executor.py`（`25,649` 字节）与 `_archive/20261202_v22_bigqmt_semi_auto_executor.py.bak` 逐字节一致。
- **静态 Lint 门禁**：按 `ruff check --select E,F,W,B --ignore E501`（`v23`/`etf` 以 `GBK` 解码后按 `--stdin-filename` 送检并排除 `get_trade_detail_data`、`cancel`、`passorder` 3 个 QMT 注入名；`test_v23_executor_suite.py` 直接检查 `All checks passed!`），三份脚本全零非注入告警。
- **连续收敛记录**：`ciccwm_etf_smoke_test_v1.py` 连续十轮 **0 新缺陷**；`v23_bigqmt_semi_auto_executor.py` 连续七轮（R12 至 R18）**0 P0**，且本轮（R18）全文件达成 **0 P0 / 0 P1 / 0 P2**。
- **终极收敛签章**：**`CONVERGED: 0 NEW BUGS FOUND`**

---

## Round 19：中金财富大 QMT 真机实盘首次验收（2026-12-02 10:31 至 10:40 CST）

- **实盘验单标的**：`601988.SH` 中国银行，`BUY_MODE="BREAKOUT"`，`BUY_TRIGGER_PX=7.24`，`BUY_FIXED_SHARES=100`，`BUY_MAX_CASH=1000.0`，`DRY_RUN=False`，资金账号 `18890995`（可用 `234,828.23` 元）。
- **真机实测结果**：中金大 QMT「模型交易」实盘模式一键启动秒触发，按 `+2%` 价格笼子 `7.38` 元限价发送 `100` 股实盘买单（`tag=V23_SEMI_AUTO_B`），真实账户秒成交。
- **真机抓出并闭环的 3 条真实环境细节**：
  1. `subscribe_quote` 必传可调用空回调 `_on_quote_noop`（原 4 参无回调在中金大 QMT 下每 3 秒报 `TypeError: NoneType object is not callable`），已在 `v23_bigqmt_semi_auto_executor.py`、`ciccwm_etf_smoke_test_v1.py` 同步修补，并在 `test_v23_executor_suite.py` 加断言固化（`125/125 PASS`）。
  2. 中金内置精简版 `numpy` 在 `subscribe_quote(c, period="tick", callback=...)` 时偶发 `module numpy has no attribute version`，已被 `try/except` 兜底至 `subscribe_whole_quote + set_universe + get_full_tick` 无缝接管，实盘零中断零延迟。
  3. 策略编辑器内点击运行会打印 `[quote]start simulation mode`（仅编辑器内模拟，不发柜台）；实盘必须通过顶部「模型交易」->「新建交易」-> 选「实盘交易」启动。

---

## Round 20 至 Round 32：V24 毫秒并发、边卖边买、突破补追与模块化重构总账（2026-12-02）

- **实证基线**：基于中金大 QMT 免费导出的近 1 年 `101,220` 根 1 分钟线（`420/420` 股日）与 `4,466` 帧 3 秒逐笔盘口（`22` 股日），落地全部 6 项核心升级（零删减任何既有功能）：
  1. 原生毫秒级成交/资金回调（`deal_callback` + `account_callback` + `in_dispatch` 防重入锁 + `pending_fast_dispatch` 防丢补跑 + `[SWAP_MS]` 毫秒日志）；
  2. 单票与 3 股篮子边卖边买滚动追加（`BUY_SWAP_INCREMENTAL=True`，`BUY_SWAP_MIN_SLICE_CASH=10000.0`，含同股重叠硬阻断与实盘资金守恒）；
  3. `BREAKOUT` 条件单 3 秒穿价单次补追（`BUY_BREAKOUT_CHASE_ONCE=True`，`BUY_CHASE_TAG="V23_SEMI_AUTO_B_CH"`）；
  4. 《反攻》追价上限 `BUY_BASKET_MAX_CHASE_PCT` 由 `0.5` 调优至 `3.0`；
  5. 时钟偏差告警阈值由 `2.0s` 放宽至 `5.0s` + 全链路 Windows NTP 时钟回拨保护（`_elapsed_sec_safe`）；
  6. 全套 13 轮独立对抗核验（R20–R32）：`R20(9) -> R21(5) -> R22(5) -> R23(7) -> R24(9) -> R25(5) -> R26(4) -> R27(5) -> R28(3) -> R29(3) -> R30(0 P0+1 P1) -> R31(0 P0+3 P1) -> R32(0 P0+4 P1)`，封板于 **`183/183 PASS`**（`0 P0`，GBK/Py3.6.8 AST/ruff 全绿）。
- **本地专业模块化新架构（`sim-portfolio/qmt/v24_modular/`）**：
  - 拆分 6 个短模块（`01_config_and_state.py` 至 `06_callbacks_and_main.py`）+ `build_bundle.py`（51ms 一键打包 + 5 道内建门禁 + `--copy`）+ `verify_modular.py`（全量 `183/183` 等价验证 + `--module` 定向快测）。
  - 首轮无损瘦身：打包产物 `dist/v24_bigqmt_bundled_executor.py` 为 `5,371` 行（较 R32 `5,705` 行净减 `334` 行），`183/183` 行为 100% 等价通过。

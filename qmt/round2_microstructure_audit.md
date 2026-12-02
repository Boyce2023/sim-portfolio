# V23 大 QMT 执行器第二轮微观结构与订单流独立审计报告

`总结论：上一轮 51 项自测虽全部通过，但在实盘级微观结构逐行冷血深挖下，仍揪出 5 项 R2-P0 实盘级漏洞（13:45 护利默认误杀其余 6 路策略、买单部成 55 误置完成导致过时漏撤、盘中重启活单漏撤与《反攻》预算二次缩水、《反攻》同 tick 并发异步资金竞态与 0.1% 缓冲不足、14:57 收盘集合竞价狂调撤单死循环）与 5 项 R2-P1 边界缺陷，现已 100% 原地修补进 v23_bigqmt_semi_auto_executor.py，新增 14 项 R2 专项对抗回归单测，全套件 65 项实测 100% PASS。`

> 审计范围：[v23_bigqmt_semi_auto_executor.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/v23_bigqmt_semi_auto_executor.py)（修补后 `1602` 行，`GBK` 编码）、[strategy_astock.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/strategy_astock.md)（V23.0 八策略加独立五板）、[test_v23_executor_suite.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py)（升级至 `65` 项对抗回归单测）。

## 一、10 大硬核微观结构清单实证核查结论

| 核查项 | 修补前真实缺陷与评级 | 实证与修复落地位置 | 当前状态 |
|---|---|---|---|
| **1. `get_full_tick` 手/股量纲与 VWAP** | **R2-P1-2**：`0.5x~1.5x last_px` 放行超涨停脏数导致 `10:30` 误斩 | `_calc_vwap`（`L312-L332`, `L985`）自适应手/股 100 倍并按涨跌停与 `pre_close` 夹逼 | 已修补验证 (`R2_01`) |
| **2. 2% 笼子退化、14:57 禁撤与低价股** | **R2-P0-5 + R2-P1-1**：`14:57` 后仍狂调 `cancel()` 死循环且挂笼子；卖笼子缺 `ask1` 退化及 `None` 异常 | `_cancel_orders`（`L514-L544`）`14:57` 硬禁撤；`_calc_sell_order_px`（`L278-L282`）无笼子挂跌停；`_calc_cage_sell_px`（`L263-L275`）补齐 `ask1` 与 `None` 防护；`1.80/3.20` 元低价笼子合规 | 已修补验证 (`R2_02`, `R2_03`) |
| **3. 科创板与主板零股/碎股卖出** | **安全合规并强化**：卖出直传 `can_sell` 零取整，但 `_get_pos_volumes` 仅读首行存在多行截断隐患 | `_get_pos_volumes`（`L413-L425`）改为同标的全部持仓累加；单测覆盖 688 股数 `150` 与主板 `80` 一次性全清 | 已加固验证 (`R2_04`) |
| **4. 异步 `passorder` 延迟与 `55` 部成** | **R2-P0-2**：买单部成 `55` 后下秒误标 `done=True`，导致 `10:30`/`11:30`/`14:55` 漏撤余股；卖单 `55` 撤余重追按实时 `can_use` 确认合规 | `_check_buy_slot_health`（`L1186-L1223`）确认无活跃单才置 `done`；`ORDER` 空表延迟绝不盲目重发 | 已修补验证 (`R2_05`, `R2_06`, `R2_07`) |
| **5. 《反攻》并发异步资金竞态** | **R2-P0-4**：`m_dAvailable` 滞后未本地扣减且 `0.1%` 缓冲不够券商 `0.3%` 预冻结佣金 | 引入 `committed_cash` 与 `basket_ref_avail`（`L398-L400`, `L1467-L1474`）；`fee_buffer` 提至 `max(10.0, avail*0.003)`（`L354`）；停牌/不足 200 股单腿干净跳过 | 已修补验证 (`R2_08`) |
| **6. 盘中重启幂等恢复** | **R2-P0-3**：未成活单误标 `done=True` 过时漏撤；篮子买 `2/3` 后重启按余钱再除 3 缩水；活跃卖单重启未接管 | `_check_buy_single`（`L1343-L1354`）、`_check_buy_basket`（`L1422-L1458`）、`_check_sell_single`（`L895-L903`）接管在途单；`intraday_high` 合并交易所 `tick['high']` | 已修补验证 (`R2_09`, `R2_14`) |
| **7. 无缝换股竞态与 `TP_TAG` 收尾** | **R2-P1-4**：大额资金延迟 `>2s` 到账时旧 `2s` 兜底会拿 `25k` 零头抢买；`1` 只跌停准确拦截不透支；撤单瞬间 `56` 成交通顺收尾 | `_is_swap_cleared_and_settled`（`L1174`）大额未到账缓冲延长至 `12s`（到账仍 `0s` 放行）；`TP_TAG` `56` 秒归零退出 | 已修补验证 (`R2_10`, `R2_14`) |
| **8. 8 策略 + 独立五板物理对齐** | **R2-P0-1**：`SELL_GUARD_START_HHMM` 默认 `1345` 对 `s_1to2`/`s_high`/`s_pry`/`s_20cm_deepopen`/`s_5ban`/`s_fangong` 全线误杀 | `_check_sell_single`（`L1007-L1024`）硬锁仅 `s_2to3`/`s_3to4`/`s_4to5` 启用 `13:45` 护利，其余策略自动屏蔽 | 已修补验证 (`R2_11`) |
| **9. 午休空窗与非交易时段** | **R2-P1-3**：`11:29:55` 发单到 `13:00:01` 因墙钟差 `5406s` 误判超时撤追；`11:30:05`/`12:59:55`/`15:00:15` 越界放行 | 新增 `_to_trading_sec`（`L162-L172`）折叠午休 `5400s`；`on_timer`（`L1506-L1533`）严格屏蔽午休与 `>=15:00:00` | 已修补验证 (`R2_12`) |
| **10. Python 3.6.8 + GBK + 柜台细节** | **R2-P1-5**：空 `OrderSysID` 依赖 `idx` 易位移重发、`STRAT_TAG` 追撤误匹配买单、`9999` 哨兵受 `09:35` 卡住 | `_order_key`（`L432-L443`）改稳态字段组合键；`exclude_tag=BUY_TAG`；全文件 `GBK` 往返一致、Python 3.6.8 AST 零报错、零 `round()` | 已修补验证 (`T00`, `R2_13`) |

## 二、R2-P0 / R2-P1 漏洞修补明细清单

### R2-P0 级（5 项：实盘资金、策略准确性、死循环与漏撤）

1. **R2-P0-1（`L60`, `L1007-L1024`）：`13:45` 护利开关未绑定策略 ID 误杀 6 路策略**
   - **根因**：`SELL_GUARD_START_HHMM` 默认 `1345`，此前只判 `> 0`，未校验 `SELL_STRATEGY`。若实盘跑 `s_high` / `s_1to2` / `s_pry` / `s_20cm_deepopen` / `s_5ban` / `s_fangong` 时未手工改 `0`，冲高回落会在 `13:45` 遭提前平仓。
   - **修复**：`13:45` 护利分支硬锁 `SELL_STRATEGY in ("s_2to3", "s_3to4", "s_4to5")`，其余策略自动屏蔽并仅打 1 次提示日志。
2. **R2-P0-2（`L1186-L1223`, `L1510-L1528`）：买单部分成交（`status == 55`）提前置 `done=True` 致超时漏撤**
   - **根因**：`_check_buy_slot_health` 见 `tot_new > 0` 即置 `slot["done"] = True`，未确认是否仍有 `status == 55` 活跃挂单。一进二/三进四条件单一旦先部成，到 `10:30` / `11:30` 时 `on_timer` 跳过撤单，余股下午诱多仍会成交。
   - **修复**：先调 `_has_active_order(stock_code, BUY_TAG)`，仅当 `tot_new > 0` 且已无任何活跃买单时才置 `slot["done"] = True`。
3. **R2-P0-3（`L1343-L1354`, `L1422-L1458`, `L895-L903`, `L1099-L1106`）：盘中重启丢管活买单与《反攻》预算缩水**
   - **根因**：① 柜台有在途买单（`50/55`）时重启被置 `done=True`，过点不再撤单；② 《反攻》已买 `2/3` 篮子后重启，用余钱再除 `3` 导致第 `3` 只缩成 `1/9` 且被 `BUY_MIN_CASH` 卡死；③ 卖单在途重启未恢复 `sell_active`。
   - **修复**：区分活跃单接管（`sent=True, done=False`）与已成拦截（`done=True`）；篮子先统计已买只数再按剩余未买腿数均分预算与缩放门槛；卖单自动接管在途 `SELL_TAG`。
4. **R2-P0-4（`L354`, `L398-L400`, `L1467-L1474`）：《反攻》并发异步资金竞态与 `0.1%` 缓冲不足**
   - **根因**：同周期 1ms 连发 3 笔 `passorder` 时柜台 `m_dAvailable` 尚未同步扣减，且 `0.1%` 佣金缓冲小于券商 `0.3%` 预冻结标准。
   - **修复**：增加 `committed_cash` 与 `basket_ref_avail`，按 `min(cur_avail, max(0.0, ref_avail - other_committed))` 同步限额（兼顾同步/异步柜台不重复扣减）；`fee_buffer` 提升至 `max(10.0, avail_cash * 0.003)`。
5. **R2-P0-5（`L278-L282`, `L514-L544`, `L649-L689`, `L772-L802`, `L1513-L1528`）：`14:57` 后收盘集合竞价撤单死循环与笼子拒单**
   - **根因**：`14:57:00-15:00:00` 沪深交易所严禁撤单且无 2% 笼子。原代码在未解冻或超时场景仍持续调 `cancel()` 触发交易所拒撤死循环，并按 2% 笼子发卖单。
   - **修复**：`_cancel_orders` 在 `145700-150030` 硬禁 `cancel()`；状态机在 `>=145700` 见在途单阻塞立即收敛止撤；若 `can_sell > 0` 且无活跃卖单，取消笼子直接报 `dt_floor`（有 `pre_close` 时）吃尽收盘集合竞价。

### R2-P1 级（5 项：笼子退化、VWAP、午休时钟、换股微竞态与柜台细节）

1. **R2-P1-1（`L235-L275`）**：卖单 2% 笼子补全 `bid1 -> ask1 -> last_px -> open_px -> lastClose`；买单补全 `open_px -> lastClose`；新增 `_first_pos`/`_first_vol` 防盘口含 `None` 报 `TypeError`。
2. **R2-P1-2（`L312-L332`, `L985`）**：`_calc_vwap` 按 `pre_close` 与板块涨跌幅（10%/20%）做物理区间夹逼，杜绝超涨停异常脏数引发 `10:30` 误斩。
3. **R2-P1-3（`L162-L172`, `L1506-L1533`）**：新增 `_to_trading_sec` 折叠 `11:30:00-13:00:00` 午休 `5400s`；`on_timer` 封死 `11:30:05-12:59:59` 与 `>=15:00:00` 非交易时段（`11:30:00-11:30:05` 仅放行买单超时收尾撤单，禁发新单）。
4. **R2-P1-4（`L1174`）**：大额旧仓资金未到账时，换仓兜底等待缓冲从 `2s` 延长至 `12s`（到账仍 `0s` 即刻放行），堵住延迟 `3s` 到账时拿账户零头抢买漏洞。
5. **R2-P1-5（`L413-L443`, `L514`, `L814`, `L875`, `L910`, `L954`, `L1069`, `L1265`, `L1400`）**：`_order_key` 无 `OrderSysID` 时用稳态属性签名替代易漂移的列表 `idx`；`_get_pos_volumes` 累加多行持仓；`_cancel_orders` 追撤传 `exclude_tag=BUY_TAG`；`TP_TAG` 重试耗尽自动置 `pre_tp_canceled=True`；`9999` 开盘必清哨兵不受 `09:35` 截断；`T+1` 冻结 `TP_TAG` 仅日志 1 次；`BUY_BASKET`/`SELL_BASKET` 去重保序；`BUY_LIMIT_PX<=0` 自动用 `lastClose` 推涨停限价。

## 三、最新回归验证结果

- **运行命令**：`/opt/homebrew/bin/python3.13 /Users/huaichuaibeimeng/claude-projects/sim-portfolio/qmt/test_v23_executor_suite.py`
- **沙盒升级**：`MockBroker` 同步补齐 `ask1` 卖笼子退化、`14:57` 后禁撤与无笼子、零股全额申报限制、非交易时段拒单、`0.3%` 预冻结费率及异步现金滞后模拟。
- **测试结论**：原 `51` 项 + 新增 `14` 项 R2 对抗单测（`R2_01` 至 `R2_14`），合计 **`Total=65 | PASS=65 | FAIL=0`**；静态门禁 `GBK` 字节往返一致、Python 3.6.8 AST 检查通过、零禁用字符与零内置 `round()`、`v22` 原文件与备份零改动。

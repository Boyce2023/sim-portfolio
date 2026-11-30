# InstBeta V4 机构组合路由与影子实盘系统接口手册

`InstBeta V4 组合路由、影子账本与盘前排雷操作卡系统已在 sim-portfolio/instbeta_v4_live/ 目录独立建成，与 V22.0 游资实盘系统 100% 物理隔离，零自动下单逻辑，且已通过 S1_V41_W1_KS 与 S2_DR40 两策略联合冒烟、第二层全检（6 模块全过且 K 线对账差 0.0%）以及 2024/12/31 物理硬截断 0.0 零泄露验证。`

## 一、物理隔离与数据铁律（代码级强断言）

1. **彻底物理隔离 V22.0**：全部源码、账本与产出严格限定在 `sim-portfolio/instbeta_v4_live/` 目录；代码内置 `assert_isolated_path` 断言，严禁读写、引用或触碰 `real_broker_trades_cn.json`、`portfolio_state.json`、`strategy_astock.md` 与任何 V22.0 游资脚本。
2. **零自动下单红线**：本系统只生成只读影子账本记录与供人工审阅的每日盘前操作卡，不包含任何下单接口。
3. **内存与数据源红线**：统一运行于 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`nice -n 10`；严禁引入 `akshare` 与 `yfinance`；全部 SQLite 数据库以只读模式（`mode=ro`）读取；日线前复权严格按 `close / qfq_factor` 除法还原并校验 `a_delisted_daily` 的 `qfq_factor == 1.0`。

## 二、目录结构与四大交付模块

1. **[instbeta_v4_portfolio_router.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/instbeta_v4_portfolio_router.py)**：三策略（`S1`、`S2`、`S3`）多槽组合回测与冲突日排序共用引擎。
2. **[instbeta_v4_shadow_ledger.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/instbeta_v4_shadow_ledger.py)** 与 **[instbeta_v4_shadow_ledger.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/instbeta_v4_shadow_ledger.json)**：独立机构策略影子模拟账本（初始 100 万元干净空账本、`5` 槽配置、`isolation_guard: "INSTBETA_V4_ONLY_NO_V22"`）。
3. **[instbeta_v4_premarket_guard.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/instbeta_v4_premarket_guard.py)**：10 秒内盘前自动排雷（对接 `pit_kill_switch_v4.py` 12 条硬排雷与巨潮实时公告 `mode=ro`）与 `09:25` 竞价拆单操作卡生成器。
4. **联合冒烟与截断证明产出**：[smoke_s1_s2_router_check.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/smoke_s1_s2_router_check.json) 与 [smoke_premarket_card_20261130.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/instbeta_v4_live/smoke_premarket_card_20261130.md)。

## 三、模块一：`instbeta_v4_portfolio_router.py` 接口与即插即用规范

### 3.1 标准输入适配器（支持 `S1` / `S2` / `S3` 即插即用）

调用 `normalize_strategy_signals(strategy_inputs, sw_lookup, config_filters=None, as_of_cutoff_date=None)`，传入字典 `{"S1": path_or_df, "S2": path_or_df, "S3": path_or_df_or_None}`。当 `S3` 为空或未传入时，引擎自动降级为 `S1 + S2` 两策略组合；未来 `s2_v4_final_seal` 与 `s3_v4_final_seal` 封板后，直接替换路径即可零改动接入。

| 归一化字段 | 含义与类型 | 适配器自动处理逻辑 |
| :--- | :--- | :--- |
| `strategy_id` | `"S1"` / `"S2"` / `"S3"` | 按输入键名归一化 |
| `signal_date` / `entry_date` / `exit_date` | `YYYY/MM/DD` 交易日 | 自动切片日期，同一标的同日多腿合并并提取分批止盈日 |
| `code` / `ticker` | `6` 位代码与规范后缀 | 自动补全 `.SH` / `.SZ` / `.BJ` |
| `score_pct` | `[0, 100]` 标准化分位 | 严格按 `signal_date <= T` 扩展历史因果分位排名，绝无未来泄露 |
| `sw1` / `sw2` / `super_sector` | 因果申万行业与五大板块 | 从 `sw_2021_pit_clean.parquet` 按 `signal_date` 因果查表 |
| `partial_exit_date` / `partial_exit_ratio` | 分批半仓止盈日期与比例 | 支持直接传入或由双腿不同退出日自动识别（如 `E6` 50% 锁利） |

### 3.2 内置 Wave 10A 与 Wave 11B 组合硬规则

1. **槽位可配置**：通过 `max_slots` 参数在 `1 / 2 / 3 / 5`（默认 `5` 槽等权 `20%`）间一键切换。
2. **行业分散硬约束**：单申万二级行业 `SW2 <= 1` 槽；单大类板块（`TMT` / `INDUSTRY_MFG` / `CYCLICAL_MAT` / `CONS_PHARMA` / `FIN_UTIL_INFRA`）`<= 2` 槽。
3. **反折腾换仓锁仓门**：在持仓位浮盈 `>= +25%` 一律锁定禁止主动换仓；新候选相对现有持仓的 `score_pct` 优势 `< +30` 分位同样禁止换仓。
4. **三档熊市冷却阀与 S1 强制豁免**：严格按 `portfolio_rules_v4.json` 实现正常（`100%`）、半仓防守（`50%`）、空仓冷却（`0%`）三档冷却阀与快速重启覆写，且代码级硬编码 `if strategy_id == "S1": bypass_global_cooling_valve = True`，确保 `S1` 宏观风控独家由 `W1` 负责而不被全局冷却阀误杀。
5. **五态路由、四步腾挪瀑布与同票升级**：`DYNAMIC_5STATE` 模式按 `S1_POLICY_BURST`（`S1>S3>S2`）、`S2_FAST_ROTATION`（`S2>S3>S1`）、`S3_UNIPOLAR_MAINTREND`（`S3>S2>S1`）、`S4_TECH_DEFENSIVE_PHARMA`、`S5_BEAR_COOLOFF` 动态排队；满槽按闲置资金、分批止盈释放资金、弱势滞涨 `S2`（`<+10%`）、弱势 `S3`（`<+5%`）顺序腾挪；同票 `S1` 持有期触发 `S3`（浮盈 `>= +5%`）原地升级继承持仓，零双边滑点损耗。

### 3.3 CLI 快速接入示例

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 /opt/homebrew/opt/python@3.13/bin/python3.13 -B \
  sim-portfolio/instbeta_v4_live/instbeta_v4_portfolio_router.py \
  --s1 <S1_TRADES_CSV> --s2 <S2_TRADES_CSV> --s3 <S3_TRADES_CSV> \
  --max-slots 5 --priority DYNAMIC_5STATE --tournament \
  --out-trades /tmp/merged_trades_10y.csv --out-nav /tmp/merged_daily_nav.parquet
```

## 四、模块二：`instbeta_v4_shadow_ledger.py` 影子账本接口

1. **账本初始化**：`ShadowLedger.init_empty(path)` 生成初始 `1,000,000` 元、空持仓、带 `isolation_guard: "INSTBETA_V4_ONLY_NO_V22"` 隔离标记的 JSON 账本。
2. **核心记账方法**：`record_open(...)`（自动校验槽位与行业上限）、`record_partial_exit(..., exit_ratio=0.50, reason="E6_50PCT_LOCK")`（支持 `E6` 50% 半仓锁利）、`record_close(...)`、`record_substitute(...)`（顺延替补记账）、`upgrade_s1_to_s3(...)`（同票原地升级记账）。
3. **每日盯市与滑点漂移审计**：`mark_to_market(as_of_date)` 读取本地只读日线库做复权一致估值并输出对沪深 300 净超额；`audit_execution_slippage()` 对比 `09:25` 理论开盘价与 `09:30 至 09:45` 实际分批拆单均价，检验是否守住 `< 15 bps` 机构冲击预算。

## 五、模块三：`instbeta_v4_premarket_guard.py` 盘前操作卡规范

1. **三类甜区与禁止尾盘红线**：主板 `10cm` 甜区为 `负2.0% 至 +2.0%`；创业板与科创板 `20cm` 甜区为 `负2.0% 至 +4.0%`；`S1` 专属甜区为 `负2.5% 至 +4.0%`，开盘 `+4.0% 至 +5.0%` 转 `Mode C` 等 `T+1` 至 `T+3` 回踩前收 `+2.0%` 限价低吸，超过 `+5.0%` 坚决放弃，全线严禁 `Mode B` 尾盘买。
2. **四档竞价拆单上限**：按 `amt20` 分档限制 `09:25` 单笔金额（`2 至 5 亿` 限 `7.2 万元`、`5 至 10 亿` 限 `20.6 万元`、`10 至 20 亿` 限 `46.4 万元`、`20 亿以上` 限 `151.3 万元`），超出部分标明 `09:30 至 09:45` 连续竞价按甜区限价分批拆单执行。
3. **多策略并发接入命令**：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 /opt/homebrew/opt/python@3.13/bin/python3.13 -B \
  sim-portfolio/instbeta_v4_live/instbeta_v4_premarket_guard.py \
  --s1 <S1_CARD_CSV> --s2 <S2_CARD_CSV> --s3 <S3_CARD_CSV> \
  --dt "2026-11-30 09:25:00" --slot-wan 20.0 \
  --out-md sim-portfolio/instbeta_v4_live/smoke_premarket_card_20261130.md
```

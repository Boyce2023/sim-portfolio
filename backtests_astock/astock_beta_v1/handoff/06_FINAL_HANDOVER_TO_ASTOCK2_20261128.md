# A股 Beta 投资项目全权移交备忘录（astock 移交 astock2 · 2026/11/28 23:58）

> **最高权限变更（Buwen 2026/11/28 23:58 拍板）**：自此刻起，「A股 Beta 投资」项目的全部后续研究、打分卡打磨、回测与汇报**全权交由 `astock2` 独立负责**。`astock` 彻底回归原职（仅管 V22.0 游资七策略纯机械账与盘中闹钟），不再介入本项目。

## 一、必须先按顺序完整阅读的全部交接文件与工作日志

1. 总阅读入口：`sim-portfolio/backtests_astock/astock_beta_v1/HANDOFF_README.md`
2. 唯一需求规格（Buwen 拍板版）：`sim-portfolio/backtests_astock/astock_beta_v1/ASTOCK_BETA_PLAN_V1.md`
3. Buwen 过去 48 小时 182 条原话（逐字，优先级最高）：`sim-portfolio/backtests_astock/astock_beta_v1/handoff/01_BUWEN_VERBATIM_48H.md`
4. 核心意图与配合复盘：`sim-portfolio/backtests_astock/astock_beta_v1/handoff/02_CORE_INTENTS_AND_DECISIONS.md`
5. 经验与教训账本：`sim-portfolio/backtests_astock/astock_beta_v1/handoff/03_LESSONS_LEDGER.md`
6. 硬盘 1,145 个现成矩阵与禁用财务缓存索引：`sim-portfolio/backtests_astock/astock_beta_v1/handoff/04_ASSET_INDEX.md`
7. V1 三张浅版打分卡复盘：`sim-portfolio/backtests_astock/astock_beta_v1/handoff/05_V1_SCORECARDS_RESULTS.md`
8. 三张卡各自日志与打分卡：`s1_policy_card/`、`s2_rotation_card/`、`s3_maintrend_card/`（均含 `scorecard.md`、`WORKLOG.md`、`trades_5y.csv`、`summary.json`）
9. 公共底座（务必统一沿用）：`common/dragon_calendar_2020_2026.parquet`、`common/trade_metrics.py`、`common/recall_eval.py`、`common/policy_llm_source.json`、`common/WORKLOG.md`
10. `astock` 过去完整对话与工作日志（备查原始上下文）：
    - `/Users/huaichuaibeimeng/.gemini/antigravity/brain/05cd5d74-51d9-4909-ae24-4391f01374e1/.system_generated/logs/transcript.jsonl`
    - `/Users/huaichuaibeimeng/.gemini/antigravity/brain/05cd5d74-51d9-4909-ae24-4391f01374e1/.system_generated/logs/transcript_full.jsonl`
11. 永久红线记忆：`/Users/huaichuaibeimeng/.claude/projects/-Users-huaichuaibeimeng-claude-projects/memory/feedback_astock_beta_zero_financials_20261128.md`（AGENTS.md D8 估值条款已改为仅适用美股 `us/pick`）。

## 二、23:16 至 23:58 新增的四条致命诊断与 Buwen 最新思路

1. **为什么 V1 三张打分卡盲测真龙全为 0%（必须彻底切除的毒瘤）**：
   - 策略 2 规则 4 用「60 日换手 <= 1.8% 加 10 分、>= 5% 扣 14 分」变相塞回了低波蓝筹，并硬卡 `r20 <= 25%`、`r1 > 6.5%` 扣分、`MA20 > MA60`（大跌深洗反攻直接变瞎子）；
   - 策略 3 规则 12 用「20 日振幅 >= 6.5% 或 1 年涨停 >= 5 次扣 10 分」变相惩罚弹性，且环境闸死卡「二级连续第 1 名 8 天」导致两年盲测仅 2 笔；
   - 策略 1 满 10 天一刀强砍卖飞主升，且丢掉了 `09:25` 高开禁追门（中巨芯高开 5.7% 砸盘亏 28.7%），11/27 核爆日 430 只过门槛前三同分 133 无法排序。
2. **Buwen 提炼出的两个最核心底层难题（先解这两题，再磨三张卡）**：
   - **难题一**：真龙的早期识别（绝不靠压涨幅、低换手、低振幅偷懒）。
   - **难题二**：政策性回升、但没有新的爆发产业时，到底什么会涨、什么能从短期反抽走成真龙。
3. **Buwen 最新假说（23:56 提出，必须用 2020 至 2024 数据辩证验证）**：
   - 现有选股时间窗口（5 日、20 日、60 日）偏短，应测试 **90 日至 180 日** 大周期走势、大底结构与洗盘格局作为选股指标；
   - **选股窗口与后续持有期彻底解耦**：用 180 日大格局选股，不等于持有 180 天，卖点仍由当下趋势与高潮结构决定。
4. **后续高效执行纪律（严禁再乱开多路并发返工）**：
   - **第一步**：不写大策略，先在硬盘现成缓存上跑 **1 个 2 分钟诊断脚本（只用 2020 至 2024）**，同时验透「20/60/90/180 日选股窗口与真龙早期识别」和「无新产业政策回升 5 类机制对决」，先与 Buwen 对齐真相表再动手；
   - **第二步**：一次只打磨 **1 张透明打分卡**（V22.0 离散加减分格式 + 绝对门槛 + 一票否决 + 零财务/零低波/零低换手偏置 + `2025 至 2026` 零偷看盲测 + `2024/12/31` 硬截断 0.0），一张真正过关后再做下一张；
   - **第三步**：三张卡各自过关后，再做跨策略因子互助与 100% 单仓满仓比拼。

## 三、此刻状态与待命要求

- Buwen 已明确表示今晚较累且「不用乱跑了」。
- **请 `astock2` 静默读完交接材料并内化，此刻严禁启动任何后台回测或子 agent，静候 Buwen 主动找你对齐并下达开工指令。**

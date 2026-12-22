<!--
Status: ACTIVE
Owner: astock2
Trigger: 凡用户问及「救市/国家队/汇金/平准/护盘/托底/神秘资金/政策底/宽基ETF放量」或盘中/盘后核查政策底动向时必读并强制执行
CodeGate: ~/.claude/hooks/capability_router_hook.py
Last-Verified: 2026-12-22
-->

# 国家队救市监测标准操作手册（22 宽基 + 16 权重 + 4 期指 + 3 层赎回）

## 一、唯一标准调用入口（铁律，严禁手搓临时脚本）

只要触发救市/国家队/护盘/托底核查，第一条命令必须直接跑统一封装入口，严禁手写 `qt.gtimg.cn` 查局部 ETF，严禁拿盘中半天累计量直接除以近 20 日全天均量：

```bash
# 1. 标准全景汇报（生成统一 Markdown 看板 + 校验 22 ETF / 16 权重 / 4 期指完整性）
/opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock2/csrc_policy_model/rescue_monitor.py

# 2. 底层同源命令（等价）
/opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock2/csrc_policy_model/csrc_national_team_monitor.py --today --md

# 3. 逐分钟 / 5 分钟国家队 22 宽基成交脉冲时间轴（查哪几分钟在拉）
/opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock2/csrc_policy_model/rescue_monitor.py --timeline

# 4. 机器可读 JSON 或仅校验最新落盘产物
/opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock2/csrc_policy_model/rescue_monitor.py --json
/opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock2/csrc_policy_model/rescue_monitor.py --verify-only
```

- 落盘产物 SSOT：
  - 结构化 Markdown 看板：`output/csrc_policy_100factors_20261114/national_team/latest_rescue_report.md`
  - JSON 实时快照：`output/csrc_policy_100factors_20261114/national_team/latest_monitor_snapshot.json`
- 防复发代码门禁：
  - `~/.claude/hooks/capability_router_hook.py`（PreInvocation 强路由提醒 + PreToolUse 硬拦截手写宽基 ETF 探测脚本）
  - `~/.claude/hooks/role_rules/rules_astock2.py`（`PRE_DIRECTIVE` 与 `DAILY_ANCHOR` 固化红线）

## 二、全量监测标的池（零遗漏，与 2025 年报前十大穿透对齐）

### 1. 22 只宽基 ETF（三队分组，带 ★ 为盘中 1m/5m 核心 10 只）
- **一队 · 大盘蓝筹（9 只）**：★`510300` 华泰300（83.0%）、★`510310` 易方达300（85.5%）、★`510330` 华夏300（89.1%）、★`159919` 嘉实300（87.7%）、★`510050` 华夏上证50（86.1%）、`510180` 华安180（91.9%）、`510230` 国泰180金融（77.6%）、`159901` 易方达深100（46.9%）、`510100` 易方达上证50（5.8%）。
- **二队 · 中小创扩散（12 只）**：★`510500` 南方500（75.9%）、★`512100` 南方1000（86.4%）、★`159915` 易方达创业板（54.0%）、★`588080` 易方达科创50（42.0%）、★`588000` 华夏科创50（25.0%，仅作核心量比与官方份额补齐池）、`560010` 广发1000（91.9%）、`159845` 华夏1000（86.2%）、`159629` 富国1000（85.7%）、`512500` 华夏500（67.3%）、`159922` 嘉实500（46.1%）、`159952` 广发创业板（16.9%）、`588050` 工银科创50（11.8%）。
- **三队 · 国新与诚通央企专买（1 只）**：`560170` 南方央企科技引领（66.3%）。

### 2. 16 只国家队权重股（四大方阵，验证真护盘 vs 假拉权重抽血）
- 银行方阵（5 只）：`601398` 工商银行、`601288` 农业银行、`601988` 中国银行、`601939` 建设银行、`600036` 招商银行。
- 能源央企红利（5 只）：`601857` 中国石油、`600028` 中国石化、`600941` 中国移动、`601088` 中国神华、`600900` 长江电力。
- 保险白酒券商（4 只）：`601318` 中国平安、`601628` 中国人寿、`600519` 贵州茅台、`600030` 中信证券。
- 双创核心权重（2 只）：`300750` 宁德时代、`688981` 中芯国际。

## 三、五维打分卡与三系统统一口径（零自相矛盾）

核心源码位于 `sim-portfolio/backtests_astock2/csrc_policy_model/csrc_v3_rescue_scorer.py`、`sim-portfolio/backtests_astock2/csrc_policy_model/csrc_v2_radar.py`、`sim-portfolio/backtests_astock2/csrc_policy_model/csrc_national_team_monitor.py` 与统一渲染器 `sim-portfolio/backtests_astock2/csrc_policy_model/csrc_rescue_report_fmt.py`。

1. **V3.0 纯整数打分卡（0 至 100 分，底分 20）**：
   - `>=75` 真底重手救市 / `60至74` 准救市试探 / `40至59` 脉冲维稳 / `<40` 无救市观望。
   - **D1 宽基 ETF 池**：盘中同时计入三路信号：①22池/10核折算全天量比（`>=1.5x` / `>=2.0x`）；②1m/5m 跨队同步爆量窗（`best_win` 10核 5m `>=15亿` 且跨队爆发给 `+14分`，`>=8亿` 给 `+8分`）；③二队全池 12 只冷门壳折算量比 `>=1.6x` 家数（`>=2只` 给 `+6分`，防止漏扫 `159922 / 159629 / 159845`）；④近 5 日官方份额纯净累计 `>=150亿`（`+4分`）。盘后 `eod` 模式保持原 OOS 标定口径不动。
   - **D2 16 只国家队权重**：全天放量同步护盘（`+10/+14分`）或与宽基同 5m 窗爆发（`>=3只` 给 `+6分`）；**仅当盘中无跨队宽基脉冲且二队冷门壳放量 `<2只` 时**，单拉四大行+两油砸中证1000 才触发 `-10分 假护盘抽血警报`。
   - **D3 股指期货（IF0 / IH0 / IC0 / IM0）**：监控贴水基差、基差单日变化与 RD019 期现双爆量恐慌陷阱（非交割日 ETF `>=1.8x` 且 IF0 `>=1.5x` 扣 `-10分`）。
   - **D4 机构赎回三层雷达**：Layer 1 上交所 10 行业 ETF 1d/5d 官方份额；Layer 2 14 只 ETF 实时 IOPV 折溢价；Layer 3 公募 8 重仓尾盘量价 + 龙虎榜机构专用近 5 日净买卖。
   - **D5 市场背景与官方明牌**：沪深300 相对 MA20 位置、60 日最大回撤、近 5 日官方增持公告。

## 四、盘中算术红线与交付展示规范（2026-12-22 事故铁律）

1. **严禁拿半天成交量直接除以全天均值**：盘中任意时刻 `t` 的成交量比必须先除以当日已走交易时间比例 `frac = elapsed_mins / 240`（`09:30至11:30` 为 0 至 120 分钟，`13:00至15:00` 为 120 至 240 分钟），再对比近 20 日全天成交中位数。
2. **严禁抽查局部 ETF 下结论**：只查 4 只 300ETF 会漏掉二队冷门壳（`159922 / 159629 / 159845 / 159952`）与分钟级扫货脉冲（如 `11:30 510300 20.9x`、`13:25 588080 8.7x`）。
3. **统一展示顺序（每次回报必齐六大块）**：
   - 顶部总览表（V3 实时分 + V2 1m 雷达 + 昨日实锤分 + 22池折算量比 + 5日/20日官方净流）与 V3 逐项加减分拆解；
   - 一、22 只宽基 ETF 三队分组全量表（一队 9 只 / 二队 12 只含 `588000` / 三队 1 只，每队带小计）；
   - 二、16 只国家队权重股四大方阵全量表；
   - 三、4 股指期货基差与量比表；
   - 四、三层机构赎回与对手盘压力表；
   - 五、近 10 个交易日官方资金流趋势表（今日行量比标注折算）。
4. **D12 合规**：所有数据源仅用腾讯、新浪、交易所官方份额与本地数据库，严禁引入 `yfinance`。

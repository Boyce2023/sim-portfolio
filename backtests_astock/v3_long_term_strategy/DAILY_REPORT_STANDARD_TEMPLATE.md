# L4.5 (S3_C2_Rot) 长线策略每日标准决策报告模板

> 本模板为 `L4.5 (S3_C2_Rot)` 单仓 `100%` 生产体系（`SINGLE_SLOT_100_L45_S3_M1_A1C_ROT`）标准格式。每日 `20:30` 收盘后、`08:35` 早盘刷新、`09:25` 实盘竞价均按以下 5 段结构输出。

## 0. 一句话终极裁决

`[从以下四选一给出最终裁决：明日买谁 / 继续持有 / 触发卖出 / 全天空仓]`

## 1. 当前持仓状态与 L4.5 退出监控

<table>
  <thead>
    <tr><th>字段</th><th>当前状态说明</th></tr>
  </thead>
  <tbody>
    <tr><td>持仓标的与分支</td><td>[空仓 / 代码 名称（所属分支，信号日 YYYY/MM/DD，买入日 YYYY/MM/DD，基准期 N 日）]</td></tr>
    <tr><td>成本价与最新价</td><td>成本价 [XX.XX] 元，最新收盘价 [XX.XX] 元，MA5 [XX.XX] 元，仓位 [100% / 0%]</td></tr>
    <tr><td>持仓天数与盈亏</td><td>收盘满 [N] 天（基准复核日 YYYY/MM/DD），现盈 [+0.00%]，最高 [+0.00%]，最大浮亏 [-0.00%]</td></tr>
    <tr><td>退出三防线</td><td>涨停顺延（最多 3 日）| ThickTrail 动态锁盈（持仓 &gt;= 4 日且收盘峰 &gt;= +20%、回撤 &gt;= 9% 且收 &lt; MA5*0.998）| 到期复核日了结（301306 西测测试保留 2026/12/18 复核并叠加上述监控）</td></tr>
    <tr><td>硬风控公告与 ST 状态</td><td>[cninfo_notices 公告扫描与 ST 退市警示核验状态]</td></tr>
  </tbody>
</table>

## 2. 第一层：L4.5 五路嵌套与 M1 / ROT 防死水明细

<table>
  <thead>
    <tr><th>分支</th><th>偏移与基准持有期</th><th>入围与过线数（&gt;= 95.0）</th><th>分支 Top 1 与 L4.5 过滤标记</th></tr>
  </thead>
  <tbody>
    <tr><td>POL 政策底部反转</td><td>偏移 -22.0 / 基准 15 日（含 M1 强主线日过滤）</td><td>[n_passed / n_eligible（M1拦 X）]</td><td>[#1 标的（总分 = 底分 + 加分，rcnt=X）]</td></tr>
    <tr><td>US 美股映射补涨</td><td>偏移 -10.0 / 基准 20 日</td><td>[n_passed / n_eligible]</td><td>[#1 标的（总分 = 底分 + 加分，rcnt=X）]</td></tr>
    <tr><td>SG 主升突破龙头</td><td>偏移 0.0 / 基准 10 日</td><td>[n_passed / n_eligible]</td><td>[#1 标的（总分 = 底分 + 加分，rcnt=X）]</td></tr>
    <tr><td>PB 缩量回踩二波</td><td>偏移 -12.0 / 基准 10 日</td><td>[n_passed / n_eligible]</td><td>[#1 标的（总分 = 底分 + 加分，rcnt=X）]</td></tr>
    <tr><td>ROT 平滑温和轮动</td><td>偏移 -3.0 / 基准 8 日（含 amp20/Beta 防死水）</td><td>[n_passed / n_eligible]</td><td>[#1 标的（non_dead=1/0，amp20，beta）]</td></tr>
  </tbody>
</table>

## 3. 第二层：A1c 09:25 四级排队与买点甜区执行

1. **T 日盘后过滤与标记**：全市场存在强主线时用 `M1` 拦截冷门 `POL`；对 `ROT` 过线股标记 `non_dead`（`amp20 < 3.0%` 或 `Beta < 0.70` 为 `0`，否则 `1`）；保留全部 `>= 95.0` 过线候选不截断。
2. **T+1 09:25 主线合成与排队**：读取 QMT `full_market_0925`（回退 `full_market_live` 或腾讯 5,200 股快照）计算 `SW2` 与 `SUB_THEME` 综合前 20% 主线，设定 `a1c_flag` 后按 `Tier = 2 * a1c_flag + non_dead` 降序、总分降序、`tie_ortho` 降序排列，零 `code6` 抽奖。
3. **09:25 开盘甜区买入**：若满仓持有（如现役 `301306.SZ 西测测试`）则继续持有；空仓时按排名顺位买入开盘涨幅落入 **`[-2.0%, +4.5%]`** 且可买的第 `1` 只，高 `Tier` 买不到自动顺延低 `Tier`，禁同日卖旧买新。

## 4. 数据源与系统状态底栏

<table>
  <thead>
    <tr><th>核验项</th><th>状态与数值</th></tr>
  </thead>
  <tbody>
    <tr><td>信号基准日与生成时间</td><td>信号日 YYYY/MM/DD，生成于 YYYY/MM/DD HH:MM CST</td></tr>
    <tr><td>峰值内存 RSS</td><td>[XXXX.X] MB（上限 &lt; 1800 MB）</td></tr>
    <tr><td>核心数据源状态</td><td>critical_feed_errors = []（a_daily / table1 / table2 / policy / us / zt / cninfo / fund 齐备）</td></tr>
    <tr><td>ZSXQ+ 零权重影子</td><td>[SKIP_EOD_MORNING_ONLY / OK]（仅做零权重标注）</td></tr>
    <tr><td>规则 T0 人工执行提醒</td><td>本报告仅产出研究与观察信号，任何模拟或实盘下单须由 Buwen 本轮明确授权确认。</td></tr>
  </tbody>
</table>

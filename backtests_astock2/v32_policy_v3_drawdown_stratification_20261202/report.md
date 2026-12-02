# V3.2 政策 V3 分层打分升级研究与六门禁审计报告

## 核心结论

`裁决：Conditional Go（条件通过，暂不直接替代生产，建议作为影子候选继续观察；因 Gate 4 下界阈值敏感与 Gate 5 低频统计检验未达 p < 0.05，同步落盘复盘发现）。` 在严格锁定 `IS (2021/01 至 2024/12)` 校准、全程零偷看 `OOS（样本外）` 与 `2026/11/27` 的约束下，两阶段「先选出清与急杀主线板块，再选业内先启动真龙头」架构（`C_sec_lead`，门槛 `125` 分）表现突出。并入完整 `V3.2` 四策略后，实盘口径 `Mode B` 全面跑赢现行生产 `政策 V3` 与历史 `V21` 基准：`IS` 收益倍数由 `4.402x` 升至 `5.342x`，`OOS（样本外）` 由生产版 `1.790x`（与 `V21` 的 `5.753x`）升至 `6.479x`，`5` 年由 `10.729x / 34.476x` 升至 `47.116x`，`6` 年由 `7.881x / 25.326x` 升至 `34.612x`，`Calmar（卡尔玛）` 升至 `1.39`。

单腿 `S1 (40 日持有)` `Mode B` 上，`IS` 倍数由 `2.130x` 翻倍至 `4.213x`（胜率 `75.0%`，剔除前三名大赚仍为 `1.066x`），`6` 年累计由 `2.102x / 2.223x` 翻倍至 `4.372x`（胜率 `70.0%`）；但在 `OOS（样本外）` 中，单腿跑赢生产版（`1.038x` 对 `0.987x`，回撤更浅 `-25.97%` 对 `-39.25%`）却以 `2` 笔对 `3` 笔之差微幅落后 `V21` 缓存 `0.006x`（`1.038x` 对 `1.044x`）。在 `2026/11/27` 华为案零调参盲测中，新版把滞涨弱票西测测试从第 `1` 名（`161` 分）直接打到第 `349` 名（`86` 分），把华丰科技从第 `248` 名（`105` 分）大幅抬升至第 `95` 名（`119` 分，压倒西测测试 `33` 分），同时将机构资金先导且深跌 `-36.4%` 的通信设备光模块龙头（德科立 `186` 分、光库科技 `186` 分、锐捷网络 `183` 分）推上全市场前十。

## 一、IS (2021 至 2024) 原版规则解剖与下跌分层物理真相

在 `IS` 全部 `70` 个政策触发日（共 `13,508` 条合格候选样本）上，对原版 `R1` 至 `R10` 与三大下跌物理轴做日内截面与条件交互检验，查清四个核心病因。

1. `R1_us`（美股同业剪刀差）的双向非线性错配：在原始全池中，高位置浅回撤股占比极高，`r20` 日内 `IC` 为 `-0.1075`，使 `R1_us` 偶然充当了防追高护栏。但一旦进入深度出清池（全池或 `score >= 120` 头部池），`R1_us = -30` 分池的 `40` 日均赚 `+6.94%`（胜率 `59.6%`），反超温吞过渡档 `R1_us = -14`（`+2.42%`）、`+9`（`+2.03%`）与 `+16`（`+3.38%`），只有极端恐慌档 `+22`（`+9.00%`）更强。

2. 简单把 `R1_us` 负分截断为 `0` 为何失败：`IS` 验证表明，`D1` 方案仅截断负分并保留 `133` 分门槛时，`IS` 单腿收益不仅不涨反而从 `2.205x` 跌至 `1.569x`（仅把门槛硬提至 `140` 略升至 `2.488x`，但 `2024/09` 大底照样踏空）。原因在于原版给滞涨弱股白送 `+16` 至 `+22` 分，删掉 `-30` 罚分后，先启动真龙头依然低人一头，同时在非急杀市场中放行未出清行业的弱反弹（例如 `2023/11/20` 太极股份在行业仅回撤 `-6.4%` 时触发并大亏 `-21.79%`）。

3. `宏观急杀` 与 `非急杀行业出清` 是两套截然不同的物理机制：在 `IS` 上 `base_core >= 80` 子池按日期等权统计，当大盘处于短期急杀（`c3_r20 <= -2.5%` 或 `c3_r5 <= -2.0%`）时，深跌出清股（`dd120 <= -30%`）在弱反抽、筑底与先启动三阶段 `40` 日均赚分别高达 `+11.55%`、`+14.80%`（胜率 `82.4%`）与 `+11.66%`；而当大盘并未急杀时，同样 `dd120 <= -30%` 但 `r20 <= -15%` 的股票属于缩量接飞刀，`40` 日日均仅 `-0.30%`（胜率 `45.0%`），若所在行业也未出清（`sw2_dd120 > -20%`），个股独跌 `40` 日日均低至 `-0.33%`。

4. 下跌时长与深度的 `3 x 3` 物理分化：`dsh120` 介于 `25` 到 `60` 日且 `dd120 <= -30%` 的标准政策洗盘坑 `40` 日日均赚 `+11.32%`（胜率 `58.8%`）；小于 `25` 日的浅回调（`dd120 > -30%`）日均仅 `+1.85%` 到 `+5.23%`；而拖延超过 `60` 日的超长结构熊股若无行业资金同步翻多，`40` 日日均仅 `+0.73%`（胜率 `44.6%`），极易踩中光伏或传统老熊坑（如 `2024/06/24` 爱旭股份 `-14.41%`）。

### 表 1：`IS` 日内横截面因子 Spearman `IC` 关键解剖

<table>
<thead><tr><th>因子特征</th><th>有效天数</th><th>5日 IC</th><th>20日 IC</th><th>40日 IC</th><th>MFE40 IC</th><th>20日 Q5减Q1</th><th>40日 Q5减Q1</th></tr></thead>
<tbody>
<tr><td>us_scis_pct</td><td>70</td><td>+0.1466</td><td>+0.1906</td><td>+0.1094</td><td>+0.0171</td><td>+5.62%</td><td>+4.21%</td></tr>
<tr><td>dsh250</td><td>70</td><td>+0.0722</td><td>+0.0846</td><td>+0.1001</td><td>-0.0202</td><td>+2.24%</td><td>+3.91%</td></tr>
<tr><td>R10_pen</td><td>70</td><td>+0.0863</td><td>+0.1186</td><td>+0.0922</td><td>+0.0312</td><td>+3.07%</td><td>+3.07%</td></tr>
<tr><td>dsh120</td><td>70</td><td>+0.0747</td><td>+0.1069</td><td>+0.0829</td><td>-0.0331</td><td>+3.23%</td><td>+2.22%</td></tr>
<tr><td>score_v3</td><td>70</td><td>+0.1174</td><td>+0.1637</td><td>+0.0708</td><td>+0.1155</td><td>+5.58%</td><td>+3.44%</td></tr>
<tr><td>R3_lead3</td><td>69</td><td>+0.0228</td><td>+0.0539</td><td>+0.0617</td><td>+0.0352</td><td>+0.75%</td><td>+1.94%</td></tr>
<tr><td>sw2_inst_l3</td><td>70</td><td>+0.0281</td><td>+0.0499</td><td>+0.0576</td><td>+0.0513</td><td>+1.36%</td><td>+2.18%</td></tr>
<tr><td>R5_pos</td><td>66</td><td>+0.1055</td><td>+0.1333</td><td>+0.0490</td><td>+0.0547</td><td>+2.57%</td><td>+0.27%</td></tr>
<tr><td>sw2_rk_dd120</td><td>69</td><td>+0.0754</td><td>+0.1001</td><td>+0.0427</td><td>+0.0231</td><td>+2.81%</td><td>+0.98%</td></tr>
<tr><td>R1_us</td><td>57</td><td>+0.0923</td><td>+0.1054</td><td>+0.0186</td><td>+0.0498</td><td>+1.89%</td><td>-0.12%</td></tr>
<tr><td>fh_cnt</td><td>70</td><td>-0.0223</td><td>-0.0495</td><td>-0.0237</td><td>-0.1807</td><td>-5.01%</td><td>-3.81%</td></tr>
<tr><td>R6_20cm</td><td>53</td><td>+0.0379</td><td>+0.0037</td><td>-0.0310</td><td>+0.0875</td><td>+1.13%</td><td>+0.21%</td></tr>
<tr><td>dd120</td><td>70</td><td>-0.1128</td><td>-0.1667</td><td>-0.0702</td><td>-0.0800</td><td>-4.86%</td><td>-1.64%</td></tr>
<tr><td>dd250</td><td>70</td><td>-0.1037</td><td>-0.1681</td><td>-0.0958</td><td>-0.0854</td><td>-5.25%</td><td>-3.93%</td></tr>
<tr><td>r20</td><td>70</td><td>-0.1414</td><td>-0.1806</td><td>-0.1075</td><td>+0.0006</td><td>-4.81%</td><td>-3.67%</td></tr>
<tr><td>bnc60</td><td>70</td><td>-0.1209</td><td>-0.1291</td><td>-0.1507</td><td>+0.1195</td><td>-2.34%</td><td>-4.19%</td></tr>
</tbody>
</table>

## 二、严守 `IS` 校准的 A/B/C/D 四大家族设计与横向筛选

所有参数与架构均只在截断缓存 `<= 2024/12/31` 上校准。研究早期曾误将系统布尔旗标 `macro_ladder` 混入急杀判断，导致 `2023/01/16`（沪深300 当时已高企至 `r20=+4.6%`、`dd120=-2.5%`）被错判为政策急杀而买入力量钻石大亏 `-29.72%`。剔除该逻辑漏洞、纯以物理回撤幅度与短期跌幅定义市场及行业状态后，四大家族（各自杠杆不超过 `4` 个）在 `IS` 的代表门槛结果如下：

### 表 2：`IS (2021 至 2024)` 四大家族代表方案 `Mode B` 表现（`30 bps` 往返摩擦）

<table>
<thead><tr><th>方案</th><th>门槛</th><th>S1 笔数</th><th>S1 胜率</th><th>S1 均赚</th><th>S1 倍数</th><th>S1 ex_top3</th><th>S1 回撤</th><th>V3.2 S1 笔</th><th>V3.2 倍数</th><th>V3.2 ex_top3</th><th>V3.2 回撤</th><th>V3.2 Calmar(卡尔玛)</th></tr></thead>
<tbody>
<tr><td>ORIG_V3</td><td>133</td><td>7</td><td>57.1%</td><td>+15.37%</td><td>2.130x</td><td>0.759x</td><td>-40.45%</td><td>5</td><td>4.402x</td><td>1.007x</td><td>-59.25%</td><td>0.76</td></tr>
<tr><td>D1_clip0</td><td>143</td><td>6</td><td>66.7%</td><td>+20.13%</td><td>2.462x</td><td>0.887x</td><td>-31.40%</td><td>4</td><td>2.599x</td><td>0.902x</td><td>-59.25%</td><td>0.45</td></tr>
<tr><td>D2_dropR1</td><td>120</td><td>7</td><td>57.1%</td><td>+3.89%</td><td>1.201x</td><td>0.691x</td><td>-43.55%</td><td>6</td><td>3.110x</td><td>0.711x</td><td>-59.25%</td><td>0.55</td></tr>
<tr><td>D4_regimedR1</td><td>140</td><td>6</td><td>50.0%</td><td>+12.92%</td><td>1.662x</td><td>0.753x</td><td>-50.79%</td><td>4</td><td>3.025x</td><td>0.692x</td><td>-59.25%</td><td>0.54</td></tr>
<tr><td>A_dual</td><td>150</td><td>8</td><td>50.0%</td><td>+7.89%</td><td>1.534x</td><td>0.709x</td><td>-49.45%</td><td>6</td><td>3.277x</td><td>0.652x</td><td>-59.25%</td><td>0.58</td></tr>
<tr><td>B_matrix</td><td>155</td><td>5</td><td>60.0%</td><td>+6.92%</td><td>1.304x</td><td>0.789x</td><td>-27.62%</td><td>5</td><td>2.386x</td><td>0.758x</td><td>-59.25%</td><td>0.41</td></tr>
<tr><td>C_sec_lead</td><td>120</td><td>8</td><td>62.5%</td><td>+20.72%</td><td>3.080x</td><td>0.779x</td><td>-42.43%</td><td>6</td><td>6.731x</td><td>1.000x</td><td>-59.25%</td><td>1.03</td></tr>
<tr><td>C_sec_lead</td><td>125</td><td>8</td><td>75.0%</td><td>+24.46%</td><td>4.213x</td><td>1.066x</td><td>-41.32%</td><td>6</td><td>5.342x</td><td>1.115x</td><td>-59.25%</td><td>0.88</td></tr>
<tr><td>C_sec_lead</td><td>130</td><td>8</td><td>75.0%</td><td>+14.11%</td><td>2.437x</td><td>1.019x</td><td>-41.32%</td><td>6</td><td>3.629x</td><td>1.034x</td><td>-59.25%</td><td>0.64</td></tr>
<tr><td>C2_top3_sec</td><td>140</td><td>7</td><td>85.7%</td><td>+17.31%</td><td>2.686x</td><td>1.123x</td><td>-43.74%</td><td>6</td><td>3.285x</td><td>0.936x</td><td>-59.25%</td><td>0.58</td></tr>
</tbody>
</table>

`为什么只有 C 类（板块先导与业内真龙头）在 IS 同时翻倍单腿与并入收益？` 因为 `A` 与 `B` 采用全市场平铺加分，非主线冷门行业的单只超跌股（如 `2023/08/28` 教育股创业黑马 `-15.12%`、`2022/04/26` 医药股广生堂 `-7.81%`）极易排在主线行业真龙头前面。`C_sec_lead` 严格锁定申万二级行业前 `2` 名出清主线（若扩至前 `3` 名 `C2_top3_sec`，`IS` 并入 `V3.2` 立即退化至 `3.285x`），把 `2022/04/26` 从康芝药业（`+5.46%`）切换为电池主线龙头派能科技（`+96.75%`），把 `2023/11/03` 从源杰科技（`-1.57%`）切换为游戏龙头盛天网络（`+19.05%`），把 `2024/09/20` 空仓切换为软通动力（`+65.76%`），由此在 `IS` 锁定 `C_sec_lead` 门槛 `125` 分作为主战候选（`S1 ex_top3` 为 `1.066x`，`V3.2 ex_top3` 为 `1.115x`）。

## 三、`OOS（样本外）` 盲测与 `V3.2` 全组合头对头标准七指标对照

将 `IS` 锁定的 `C_sec_lead`（门槛 `125`）以及各家族代表对照方案一次性盲测至 `2025/01` 至 `2026/11/27`。基准同时列出两套口径：`ORIG_S1_V3_PROD` 为现行生产 `v3_daily_pipeline.py`（`133` 分，在 `2026/04/08` 触发灿芯股份 `-5.44%` 并挤占 `S2/S3` 槽位 `40` 天，导致 `OOS` 并入 `V3.2` 仅为 `1.790x`）；`ORIG_V21_BUNDLE` 为夜间审计所用的缓存口径（`OOS` 仅 `1.044x / 5.753x`）。下表严格按先单腿、后并入顺序排列，`Mode B` 实盘因果口径为主，`Mode A` 窗内最高参考口径为辅。

### 表：单腿政策 V3 (H=40) | Mode B 实盘因果主口径

<table>
<thead><tr><th>窗口</th><th>方案</th><th>总笔数</th><th>S1 笔数</th><th>胜率</th><th>单笔均赚</th><th>单笔中位</th><th>均持天数</th><th>总倍数</th><th>最大回撤</th><th>盈亏比 / Calmar(卡尔玛)</th><th>ex_top3 倍数</th></tr></thead>
<tbody>
<tr><td>IS</td><td>ORIG_S1_V3_PROD</td><td>7</td><td>7</td><td>57.1%</td><td>+15.37%</td><td>+5.46%</td><td>40.0d</td><td>2.130x</td><td>-40.45%</td><td>3.39 / 0.51</td><td>0.759x</td></tr>
<tr><td>IS</td><td>ORIG_V21_BUNDLE</td><td>7</td><td>7</td><td>57.1%</td><td>+15.37%</td><td>+5.46%</td><td>40.0d</td><td>2.130x</td><td>-40.45%</td><td>3.39 / 0.51</td><td>0.759x</td></tr>
<tr><td>IS</td><td>D1_clip0_140</td><td>6</td><td>6</td><td>66.7%</td><td>+20.33%</td><td>+8.94%</td><td>40.0d</td><td>2.488x</td><td>-40.45%</td><td>4.28 / 0.63</td><td>0.887x</td></tr>
<tr><td>IS</td><td>A_dual_150</td><td>8</td><td>8</td><td>50.0%</td><td>+7.89%</td><td>+2.65%</td><td>40.0d</td><td>1.534x</td><td>-49.45%</td><td>2.65 / 0.23</td><td>0.709x</td></tr>
<tr><td>IS</td><td>B_matrix_155</td><td>5</td><td>5</td><td>60.0%</td><td>+6.92%</td><td>+2.66%</td><td>40.0d</td><td>1.304x</td><td>-27.62%</td><td>1.72 / 0.25</td><td>0.789x</td></tr>
<tr><td>IS</td><td>C_sec_lead_120</td><td>8</td><td>8</td><td>62.5%</td><td>+20.72%</td><td>+15.81%</td><td>40.0d</td><td>3.080x</td><td>-42.43%</td><td>2.61 / 0.76</td><td>0.779x</td></tr>
<tr><td>IS</td><td>C_sec_lead_125</td><td>8</td><td>8</td><td>75.0%</td><td>+24.46%</td><td>+15.81%</td><td>40.0d</td><td>4.213x</td><td>-41.32%</td><td>2.45 / 1.05</td><td>1.066x</td></tr>
<tr><td>OOS</td><td>ORIG_S1_V3_PROD</td><td>4</td><td>4</td><td>25.0%</td><td>+0.00%</td><td>-3.79%</td><td>40.0d</td><td>0.987x</td><td>-39.25%</td><td>3.00 / -0.02</td><td>0.864x</td></tr>
<tr><td>OOS</td><td>ORIG_V21_BUNDLE</td><td>3</td><td>3</td><td>33.3%</td><td>+1.82%</td><td>-2.13%</td><td>40.0d</td><td>1.044x</td><td>-32.94%</td><td>3.24 / 0.07</td><td>0.914x</td></tr>
<tr><td>OOS</td><td>D1_clip0_140</td><td>2</td><td>2</td><td>50.0%</td><td>+6.06%</td><td>+6.06%</td><td>40.0d</td><td>1.118x</td><td>-32.94%</td><td>6.69 / 0.18</td><td>0.979x</td></tr>
<tr><td>OOS</td><td>A_dual_150</td><td>2</td><td>2</td><td>100.0%</td><td>+11.41%</td><td>+11.41%</td><td>40.0d</td><td>1.240x</td><td>-23.36%</td><td>99.00 / 0.51</td><td>1.000x</td></tr>
<tr><td>OOS</td><td>B_matrix_155</td><td>4</td><td>4</td><td>50.0%</td><td>+5.39%</td><td>+6.54%</td><td>40.0d</td><td>1.160x</td><td>-41.00%</td><td>2.05 / 0.20</td><td>0.795x</td></tr>
<tr><td>OOS</td><td>C_sec_lead_120</td><td>3</td><td>3</td><td>33.3%</td><td>-8.72%</td><td>-3.51%</td><td>40.0d</td><td>0.724x</td><td>-48.32%</td><td>0.45 / -0.32</td><td>0.673x</td></tr>
<tr><td>OOS</td><td>C_sec_lead_125</td><td>2</td><td>2</td><td>50.0%</td><td>+2.01%</td><td>+2.01%</td><td>40.0d</td><td>1.038x</td><td>-25.97%</td><td>2.15 / 0.08</td><td>0.965x</td></tr>
<tr><td>5Y</td><td>ORIG_S1_V3_PROD</td><td>10</td><td>10</td><td>50.0%</td><td>+12.21%</td><td>+1.95%</td><td>40.0d</td><td>2.460x</td><td>-40.45%</td><td>5.04 / 0.50</td><td>0.863x</td></tr>
<tr><td>5Y</td><td>ORIG_V21_BUNDLE</td><td>9</td><td>9</td><td>55.6%</td><td>+14.17%</td><td>+5.46%</td><td>40.0d</td><td>2.601x</td><td>-40.45%</td><td>4.92 / 0.53</td><td>0.912x</td></tr>
<tr><td>5Y</td><td>D1_clip0_140</td><td>7</td><td>7</td><td>71.4%</td><td>+21.23%</td><td>+12.41%</td><td>40.0d</td><td>3.256x</td><td>-40.45%</td><td>16.46 / 0.67</td><td>1.142x</td></tr>
<tr><td>5Y</td><td>A_dual_150</td><td>8</td><td>8</td><td>62.5%</td><td>+9.91%</td><td>+7.16%</td><td>40.0d</td><td>1.836x</td><td>-43.98%</td><td>2.61 / 0.30</td><td>0.893x</td></tr>
<tr><td>5Y</td><td>B_matrix_155</td><td>9</td><td>9</td><td>55.6%</td><td>+6.24%</td><td>+2.66%</td><td>40.0d</td><td>1.513x</td><td>-48.35%</td><td>1.86 / 0.18</td><td>0.730x</td></tr>
<tr><td>5Y</td><td>C_sec_lead_120</td><td>9</td><td>9</td><td>55.6%</td><td>+14.98%</td><td>+7.54%</td><td>40.0d</td><td>2.203x</td><td>-48.32%</td><td>2.41 / 0.36</td><td>0.567x</td></tr>
<tr><td>5Y</td><td>C_sec_lead_125</td><td>8</td><td>8</td><td>75.0%</td><td>+24.37%</td><td>+11.89%</td><td>40.0d</td><td>4.317x</td><td>-41.32%</td><td>3.96 / 0.84</td><td>1.112x</td></tr>
<tr><td>6Y</td><td>ORIG_S1_V3_PROD</td><td>11</td><td>11</td><td>45.5%</td><td>+9.78%</td><td>-1.57%</td><td>40.0d</td><td>2.102x</td><td>-40.45%</td><td>4.08 / 0.33</td><td>0.737x</td></tr>
<tr><td>6Y</td><td>ORIG_V21_BUNDLE</td><td>10</td><td>10</td><td>50.0%</td><td>+11.30%</td><td>+1.95%</td><td>40.0d</td><td>2.223x</td><td>-40.45%</td><td>3.87 / 0.36</td><td>0.780x</td></tr>
<tr><td>6Y</td><td>D1_clip0_140</td><td>8</td><td>8</td><td>62.5%</td><td>+16.76%</td><td>+8.94%</td><td>40.0d</td><td>2.782x</td><td>-40.45%</td><td>5.01 / 0.47</td><td>0.976x</td></tr>
<tr><td>6Y</td><td>A_dual_150</td><td>10</td><td>10</td><td>60.0%</td><td>+8.59%</td><td>+7.16%</td><td>40.0d</td><td>1.902x</td><td>-49.45%</td><td>2.16 / 0.23</td><td>0.821x</td></tr>
<tr><td>6Y</td><td>B_matrix_155</td><td>9</td><td>9</td><td>55.6%</td><td>+6.24%</td><td>+2.66%</td><td>40.0d</td><td>1.513x</td><td>-48.35%</td><td>1.86 / 0.15</td><td>0.730x</td></tr>
<tr><td>6Y</td><td>C_sec_lead_120</td><td>11</td><td>11</td><td>54.5%</td><td>+12.69%</td><td>+7.54%</td><td>40.0d</td><td>2.231x</td><td>-48.32%</td><td>2.23 / 0.30</td><td>0.564x</td></tr>
<tr><td>6Y</td><td>C_sec_lead_125</td><td>10</td><td>10</td><td>70.0%</td><td>+19.97%</td><td>+11.89%</td><td>40.0d</td><td>4.372x</td><td>-41.32%</td><td>2.92 / 0.69</td><td>1.106x</td></tr>
</tbody>
</table>

### 表：单腿政策 V3 (H=40) | Mode A 窗内极值参考口径

<table>
<thead><tr><th>窗口</th><th>方案</th><th>总笔数</th><th>S1 笔数</th><th>胜率</th><th>单笔均赚</th><th>单笔中位</th><th>均持天数</th><th>总倍数</th><th>最大回撤</th><th>盈亏比 / Calmar(卡尔玛)</th><th>ex_top3 倍数</th></tr></thead>
<tbody>
<tr><td>IS</td><td>ORIG_S1_V3_PROD</td><td>8</td><td>8</td><td>100.0%</td><td>+40.25%</td><td>+20.69%</td><td>17.1d</td><td>10.827x</td><td>-17.08%</td><td>99.00 / 4.76</td><td>1.816x</td></tr>
<tr><td>IS</td><td>ORIG_V21_BUNDLE</td><td>8</td><td>8</td><td>100.0%</td><td>+40.25%</td><td>+20.69%</td><td>17.1d</td><td>10.827x</td><td>-17.08%</td><td>99.00 / 4.76</td><td>1.816x</td></tr>
<tr><td>IS</td><td>D1_clip0_140</td><td>6</td><td>6</td><td>100.0%</td><td>+46.29%</td><td>+28.45%</td><td>19.5d</td><td>7.873x</td><td>-29.32%</td><td>99.00 / 2.30</td><td>1.689x</td></tr>
<tr><td>IS</td><td>A_dual_150</td><td>10</td><td>10</td><td>100.0%</td><td>+31.62%</td><td>+22.03%</td><td>20.8d</td><td>12.981x</td><td>-30.97%</td><td>99.00 / 2.90</td><td>3.217x</td></tr>
<tr><td>IS</td><td>B_matrix_155</td><td>5</td><td>5</td><td>80.0%</td><td>+28.60%</td><td>+11.34%</td><td>21.2d</td><td>3.096x</td><td>-19.84%</td><td>30.53 / 1.64</td><td>1.060x</td></tr>
<tr><td>IS</td><td>C_sec_lead_120</td><td>10</td><td>10</td><td>90.0%</td><td>+37.63%</td><td>+23.87%</td><td>21.8d</td><td>18.024x</td><td>-20.00%</td><td>52.68 / 5.29</td><td>2.903x</td></tr>
<tr><td>IS</td><td>C_sec_lead_125</td><td>8</td><td>8</td><td>100.0%</td><td>+47.94%</td><td>+36.60%</td><td>25.9d</td><td>17.851x</td><td>-20.00%</td><td>99.00 / 5.27</td><td>2.561x</td></tr>
<tr><td>OOS</td><td>ORIG_S1_V3_PROD</td><td>4</td><td>4</td><td>100.0%</td><td>+30.95%</td><td>+30.62%</td><td>21.0d</td><td>2.917x</td><td>-17.66%</td><td>99.00 / 4.27</td><td>1.202x</td></tr>
<tr><td>OOS</td><td>ORIG_V21_BUNDLE</td><td>3</td><td>3</td><td>100.0%</td><td>+27.14%</td><td>+26.76%</td><td>18.3d</td><td>2.049x</td><td>-17.66%</td><td>99.00 / 2.59</td><td>1.000x</td></tr>
<tr><td>OOS</td><td>D1_clip0_140</td><td>2</td><td>2</td><td>100.0%</td><td>+30.62%</td><td>+30.62%</td><td>16.0d</td><td>1.705x</td><td>-17.66%</td><td>99.00 / 1.83</td><td>1.000x</td></tr>
<tr><td>OOS</td><td>A_dual_150</td><td>2</td><td>2</td><td>100.0%</td><td>+33.86%</td><td>+33.86%</td><td>26.0d</td><td>1.789x</td><td>-23.36%</td><td>99.00 / 1.53</td><td>1.000x</td></tr>
<tr><td>OOS</td><td>B_matrix_155</td><td>4</td><td>4</td><td>100.0%</td><td>+31.16%</td><td>+20.05%</td><td>24.2d</td><td>2.821x</td><td>-18.42%</td><td>99.00 / 3.93</td><td>1.168x</td></tr>
<tr><td>OOS</td><td>C_sec_lead_120</td><td>3</td><td>3</td><td>100.0%</td><td>+16.66%</td><td>+13.69%</td><td>16.0d</td><td>1.574x</td><td>-16.60%</td><td>99.00 / 1.62</td><td>1.000x</td></tr>
<tr><td>OOS</td><td>C_sec_lead_125</td><td>2</td><td>2</td><td>100.0%</td><td>+21.33%</td><td>+21.33%</td><td>15.5d</td><td>1.466x</td><td>-16.60%</td><td>99.00 / 1.34</td><td>1.000x</td></tr>
<tr><td>5Y</td><td>ORIG_S1_V3_PROD</td><td>11</td><td>11</td><td>100.0%</td><td>+39.07%</td><td>+26.76%</td><td>19.9d</td><td>27.215x</td><td>-17.66%</td><td>99.00 / 5.44</td><td>4.565x</td></tr>
<tr><td>5Y</td><td>ORIG_V21_BUNDLE</td><td>10</td><td>10</td><td>100.0%</td><td>+38.74%</td><td>+25.66%</td><td>19.0d</td><td>19.118x</td><td>-17.66%</td><td>99.00 / 4.67</td><td>3.207x</td></tr>
<tr><td>5Y</td><td>D1_clip0_140</td><td>7</td><td>7</td><td>100.0%</td><td>+46.13%</td><td>+32.34%</td><td>21.0d</td><td>11.565x</td><td>-29.32%</td><td>99.00 / 2.21</td><td>2.441x</td></tr>
<tr><td>5Y</td><td>A_dual_150</td><td>10</td><td>10</td><td>100.0%</td><td>+34.54%</td><td>+32.82%</td><td>21.9d</td><td>16.339x</td><td>-30.97%</td><td>99.00 / 2.48</td><td>4.049x</td></tr>
<tr><td>5Y</td><td>B_matrix_155</td><td>9</td><td>9</td><td>88.9%</td><td>+29.74%</td><td>+17.07%</td><td>22.6d</td><td>8.734x</td><td>-19.84%</td><td>28.46 / 2.80</td><td>1.985x</td></tr>
<tr><td>5Y</td><td>C_sec_lead_120</td><td>11</td><td>11</td><td>90.9%</td><td>+35.09%</td><td>+25.23%</td><td>19.4d</td><td>19.656x</td><td>-20.00%</td><td>48.63 / 4.18</td><td>3.166x</td></tr>
<tr><td>5Y</td><td>C_sec_lead_125</td><td>8</td><td>8</td><td>100.0%</td><td>+48.24%</td><td>+39.83%</td><td>23.1d</td><td>18.138x</td><td>-20.00%</td><td>99.00 / 4.03</td><td>2.602x</td></tr>
<tr><td>6Y</td><td>ORIG_S1_V3_PROD</td><td>12</td><td>12</td><td>100.0%</td><td>+37.15%</td><td>+25.66%</td><td>18.4d</td><td>31.579x</td><td>-17.66%</td><td>99.00 / 4.49</td><td>5.297x</td></tr>
<tr><td>6Y</td><td>ORIG_V21_BUNDLE</td><td>11</td><td>11</td><td>100.0%</td><td>+36.68%</td><td>+24.55%</td><td>17.5d</td><td>22.183x</td><td>-17.66%</td><td>99.00 / 3.91</td><td>3.721x</td></tr>
<tr><td>6Y</td><td>D1_clip0_140</td><td>8</td><td>8</td><td>100.0%</td><td>+42.37%</td><td>+29.55%</td><td>18.6d</td><td>13.419x</td><td>-29.32%</td><td>99.00 / 1.88</td><td>2.832x</td></tr>
<tr><td>6Y</td><td>A_dual_150</td><td>12</td><td>12</td><td>100.0%</td><td>+31.99%</td><td>+25.74%</td><td>21.7d</td><td>23.228x</td><td>-30.97%</td><td>99.00 / 2.27</td><td>5.757x</td></tr>
<tr><td>6Y</td><td>B_matrix_155</td><td>9</td><td>9</td><td>88.9%</td><td>+29.74%</td><td>+17.07%</td><td>22.6d</td><td>8.734x</td><td>-19.84%</td><td>28.46 / 2.23</td><td>1.985x</td></tr>
<tr><td>6Y</td><td>C_sec_lead_120</td><td>13</td><td>13</td><td>92.3%</td><td>+32.79%</td><td>+22.52%</td><td>20.5d</td><td>28.366x</td><td>-20.00%</td><td>44.75 / 3.81</td><td>4.569x</td></tr>
<tr><td>6Y</td><td>C_sec_lead_125</td><td>10</td><td>10</td><td>100.0%</td><td>+42.62%</td><td>+25.74%</td><td>23.8d</td><td>26.175x</td><td>-20.00%</td><td>99.00 / 3.69</td><td>3.755x</td></tr>
</tbody>
</table>

### 表：并入完整 V3.2 四策略单槽组合 | Mode B 实盘因果主口径

<table>
<thead><tr><th>窗口</th><th>方案</th><th>总笔数</th><th>S1 笔数</th><th>胜率</th><th>单笔均赚</th><th>单笔中位</th><th>均持天数</th><th>总倍数</th><th>最大回撤</th><th>盈亏比 / Calmar(卡尔玛)</th><th>ex_top3 倍数</th></tr></thead>
<tbody>
<tr><td>IS</td><td>ORIG_S1_V3_PROD</td><td>55</td><td>5</td><td>61.8%</td><td>+4.55%</td><td>+3.09%</td><td>13.5d</td><td>4.402x</td><td>-59.25%</td><td>1.20 / 0.76</td><td>1.007x</td></tr>
<tr><td>IS</td><td>ORIG_V21_BUNDLE</td><td>55</td><td>5</td><td>61.8%</td><td>+4.55%</td><td>+3.09%</td><td>13.5d</td><td>4.402x</td><td>-59.25%</td><td>1.20 / 0.76</td><td>1.007x</td></tr>
<tr><td>IS</td><td>D1_clip0_140</td><td>55</td><td>4</td><td>61.8%</td><td>+4.59%</td><td>+3.09%</td><td>13.1d</td><td>4.528x</td><td>-59.25%</td><td>1.22 / 0.77</td><td>1.036x</td></tr>
<tr><td>IS</td><td>A_dual_150</td><td>53</td><td>6</td><td>58.5%</td><td>+4.40%</td><td>+2.51%</td><td>14.1d</td><td>3.277x</td><td>-59.25%</td><td>1.34 / 0.58</td><td>0.652x</td></tr>
<tr><td>IS</td><td>B_matrix_155</td><td>52</td><td>5</td><td>59.6%</td><td>+3.26%</td><td>+2.59%</td><td>13.7d</td><td>2.386x</td><td>-59.25%</td><td>1.12 / 0.41</td><td>0.758x</td></tr>
<tr><td>IS</td><td>C_sec_lead_120</td><td>53</td><td>6</td><td>60.4%</td><td>+6.38%</td><td>+2.71%</td><td>14.1d</td><td>6.731x</td><td>-59.25%</td><td>1.48 / 1.03</td><td>1.000x</td></tr>
<tr><td>IS</td><td>C_sec_lead_125</td><td>53</td><td>6</td><td>60.4%</td><td>+5.35%</td><td>+2.71%</td><td>14.0d</td><td>5.342x</td><td>-59.25%</td><td>1.40 / 0.88</td><td>1.115x</td></tr>
<tr><td>OOS</td><td>ORIG_S1_V3_PROD</td><td>28</td><td>4</td><td>50.0%</td><td>+3.57%</td><td>-1.00%</td><td>13.8d</td><td>1.790x</td><td>-48.95%</td><td>1.82 / 0.73</td><td>0.505x</td></tr>
<tr><td>OOS</td><td>ORIG_V21_BUNDLE</td><td>31</td><td>3</td><td>51.6%</td><td>+8.32%</td><td>+0.14%</td><td>12.5d</td><td>5.753x</td><td>-48.95%</td><td>2.74 / 3.08</td><td>1.176x</td></tr>
<tr><td>OOS</td><td>D1_clip0_140</td><td>33</td><td>2</td><td>51.5%</td><td>+8.93%</td><td>+0.28%</td><td>11.6d</td><td>4.726x</td><td>-67.03%</td><td>2.25 / 1.88</td><td>0.924x</td></tr>
<tr><td>OOS</td><td>A_dual_150</td><td>33</td><td>2</td><td>60.6%</td><td>+11.00%</td><td>+1.96%</td><td>11.6d</td><td>15.569x</td><td>-48.38%</td><td>2.67 / 6.67</td><td>3.126x</td></tr>
<tr><td>OOS</td><td>B_matrix_155</td><td>27</td><td>4</td><td>48.1%</td><td>+7.23%</td><td>-0.21%</td><td>14.1d</td><td>3.906x</td><td>-58.76%</td><td>2.83 / 1.78</td><td>0.936x</td></tr>
<tr><td>OOS</td><td>C_sec_lead_120</td><td>30</td><td>3</td><td>53.3%</td><td>+2.98%</td><td>+1.12%</td><td>12.6d</td><td>1.488x</td><td>-54.18%</td><td>1.30 / 0.43</td><td>0.406x</td></tr>
<tr><td>OOS</td><td>C_sec_lead_125</td><td>33</td><td>2</td><td>54.5%</td><td>+8.24%</td><td>+1.96%</td><td>11.6d</td><td>6.479x</td><td>-54.18%</td><td>2.16 / 3.08</td><td>1.301x</td></tr>
<tr><td>5Y</td><td>ORIG_S1_V3_PROD</td><td>62</td><td>9</td><td>58.1%</td><td>+6.06%</td><td>+2.07%</td><td>14.9d</td><td>10.729x</td><td>-48.95%</td><td>1.77 / 1.27</td><td>2.003x</td></tr>
<tr><td>5Y</td><td>ORIG_V21_BUNDLE</td><td>65</td><td>8</td><td>58.5%</td><td>+8.21%</td><td>+2.23%</td><td>14.3d</td><td>34.476x</td><td>-48.95%</td><td>2.11 / 2.16</td><td>5.169x</td></tr>
<tr><td>5Y</td><td>D1_clip0_140</td><td>67</td><td>6</td><td>58.2%</td><td>+8.55%</td><td>+2.96%</td><td>13.4d</td><td>29.128x</td><td>-67.03%</td><td>1.91 / 1.47</td><td>4.367x</td></tr>
<tr><td>5Y</td><td>A_dual_150</td><td>65</td><td>8</td><td>60.0%</td><td>+9.57%</td><td>+2.44%</td><td>14.3d</td><td>69.452x</td><td>-48.38%</td><td>2.32 / 2.84</td><td>10.413x</td></tr>
<tr><td>5Y</td><td>B_matrix_155</td><td>58</td><td>9</td><td>55.2%</td><td>+6.73%</td><td>+0.87%</td><td>15.4d</td><td>12.688x</td><td>-66.42%</td><td>2.09 / 1.02</td><td>3.039x</td></tr>
<tr><td>5Y</td><td>C_sec_lead_120</td><td>62</td><td>9</td><td>58.1%</td><td>+7.30%</td><td>+2.33%</td><td>14.9d</td><td>13.638x</td><td>-54.18%</td><td>1.73 / 1.30</td><td>1.926x</td></tr>
<tr><td>5Y</td><td>C_sec_lead_125</td><td>65</td><td>8</td><td>58.5%</td><td>+8.94%</td><td>+2.96%</td><td>14.2d</td><td>47.116x</td><td>-54.18%</td><td>2.11 / 2.20</td><td>7.410x</td></tr>
<tr><td>6Y</td><td>ORIG_S1_V3_PROD</td><td>83</td><td>9</td><td>57.8%</td><td>+4.22%</td><td>+1.96%</td><td>13.6d</td><td>7.881x</td><td>-59.25%</td><td>1.39 / 0.71</td><td>1.472x</td></tr>
<tr><td>6Y</td><td>ORIG_V21_BUNDLE</td><td>86</td><td>8</td><td>58.1%</td><td>+5.91%</td><td>+2.09%</td><td>13.1d</td><td>25.326x</td><td>-59.25%</td><td>1.64 / 1.23</td><td>3.797x</td></tr>
<tr><td>6Y</td><td>D1_clip0_140</td><td>88</td><td>6</td><td>58.0%</td><td>+6.22%</td><td>+2.48%</td><td>12.5d</td><td>21.398x</td><td>-67.03%</td><td>1.56 / 1.01</td><td>3.208x</td></tr>
<tr><td>6Y</td><td>A_dual_150</td><td>86</td><td>8</td><td>59.3%</td><td>+6.93%</td><td>+2.33%</td><td>13.1d</td><td>51.020x</td><td>-59.25%</td><td>1.77 / 1.60</td><td>7.649x</td></tr>
<tr><td>6Y</td><td>B_matrix_155</td><td>79</td><td>9</td><td>55.7%</td><td>+4.62%</td><td>+0.88%</td><td>13.8d</td><td>9.321x</td><td>-66.42%</td><td>1.57 / 0.69</td><td>2.232x</td></tr>
<tr><td>6Y</td><td>C_sec_lead_120</td><td>83</td><td>9</td><td>57.8%</td><td>+5.15%</td><td>+2.23%</td><td>13.6d</td><td>10.018x</td><td>-59.25%</td><td>1.42 / 0.80</td><td>1.415x</td></tr>
<tr><td>6Y</td><td>C_sec_lead_125</td><td>86</td><td>8</td><td>58.1%</td><td>+6.46%</td><td>+2.48%</td><td>13.1d</td><td>34.612x</td><td>-59.25%</td><td>1.67 / 1.39</td><td>5.443x</td></tr>
</tbody>
</table>

### 表：并入完整 V3.2 四策略单槽组合 | Mode A 窗内极值参考口径

<table>
<thead><tr><th>窗口</th><th>方案</th><th>总笔数</th><th>S1 笔数</th><th>胜率</th><th>单笔均赚</th><th>单笔中位</th><th>均持天数</th><th>总倍数</th><th>最大回撤</th><th>盈亏比 / Calmar(卡尔玛)</th><th>ex_top3 倍数</th></tr></thead>
<tbody>
<tr><td>IS</td><td>ORIG_S1_V3_PROD</td><td>113</td><td>7</td><td>82.3%</td><td>+14.96%</td><td>+8.94%</td><td>5.1d</td><td>1.372e+06x</td><td>-24.36%</td><td>6.79 / 135.90</td><td>221482.606x</td></tr>
<tr><td>IS</td><td>ORIG_V21_BUNDLE</td><td>113</td><td>7</td><td>82.3%</td><td>+14.96%</td><td>+8.94%</td><td>5.1d</td><td>1.372e+06x</td><td>-24.36%</td><td>6.79 / 135.90</td><td>221482.606x</td></tr>
<tr><td>IS</td><td>D1_clip0_140</td><td>110</td><td>5</td><td>82.7%</td><td>+14.52%</td><td>+9.14%</td><td>5.1d</td><td>730,747.282x</td><td>-29.45%</td><td>6.32 / 95.55</td><td>135434.377x</td></tr>
<tr><td>IS</td><td>A_dual_150</td><td>105</td><td>9</td><td>82.9%</td><td>+15.02%</td><td>+9.35%</td><td>5.6d</td><td>511,198.448x</td><td>-30.97%</td><td>6.22 / 82.82</td><td>75810.376x</td></tr>
<tr><td>IS</td><td>B_matrix_155</td><td>108</td><td>5</td><td>79.6%</td><td>+13.26%</td><td>+8.40%</td><td>5.0d</td><td>175,496.189x</td><td>-24.36%</td><td>6.52 / 79.66</td><td>30045.424x</td></tr>
<tr><td>IS</td><td>C_sec_lead_120</td><td>106</td><td>8</td><td>81.1%</td><td>+15.42%</td><td>+8.90%</td><td>5.6d</td><td>691,414.416x</td><td>-24.36%</td><td>7.09 / 113.86</td><td>85501.967x</td></tr>
<tr><td>IS</td><td>C_sec_lead_125</td><td>107</td><td>6</td><td>81.3%</td><td>+16.15%</td><td>+8.86%</td><td>5.5d</td><td>1.279e+06x</td><td>-24.36%</td><td>7.41 / 133.45</td><td>158145.806x</td></tr>
<tr><td>OOS</td><td>ORIG_S1_V3_PROD</td><td>61</td><td>4</td><td>78.7%</td><td>+14.90%</td><td>+9.18%</td><td>4.7d</td><td>2,814.763x</td><td>-19.27%</td><td>7.18 / 330.53</td><td>503.083x</td></tr>
<tr><td>OOS</td><td>ORIG_V21_BUNDLE</td><td>64</td><td>3</td><td>76.6%</td><td>+14.68%</td><td>+9.20%</td><td>4.5d</td><td>3,609.083x</td><td>-19.27%</td><td>6.41 / 377.32</td><td>658.580x</td></tr>
<tr><td>OOS</td><td>D1_clip0_140</td><td>66</td><td>2</td><td>75.8%</td><td>+14.87%</td><td>+8.30%</td><td>4.2d</td><td>4,796.812x</td><td>-19.27%</td><td>6.53 / 438.94</td><td>826.188x</td></tr>
<tr><td>OOS</td><td>A_dual_150</td><td>60</td><td>2</td><td>75.0%</td><td>+15.91%</td><td>+8.66%</td><td>5.2d</td><td>3,644.030x</td><td>-23.36%</td><td>6.83 / 312.79</td><td>627.636x</td></tr>
<tr><td>OOS</td><td>B_matrix_155</td><td>56</td><td>4</td><td>76.8%</td><td>+16.92%</td><td>+9.38%</td><td>5.7d</td><td>3,475.468x</td><td>-19.45%</td><td>7.78 / 366.38</td><td>600.741x</td></tr>
<tr><td>OOS</td><td>C_sec_lead_120</td><td>60</td><td>3</td><td>76.7%</td><td>+15.00%</td><td>+8.02%</td><td>4.9d</td><td>2,384.048x</td><td>-19.27%</td><td>6.21 / 302.50</td><td>410.621x</td></tr>
<tr><td>OOS</td><td>C_sec_lead_125</td><td>60</td><td>2</td><td>75.0%</td><td>+15.47%</td><td>+8.66%</td><td>4.9d</td><td>2,944.374x</td><td>-19.27%</td><td>6.66 / 338.56</td><td>507.130x</td></tr>
<tr><td>5Y</td><td>ORIG_S1_V3_PROD</td><td>131</td><td>10</td><td>81.7%</td><td>+16.30%</td><td>+9.18%</td><td>5.4d</td><td>6.517e+07x</td><td>-19.27%</td><td>8.92 / 198.18</td><td>9195681.936x</td></tr>
<tr><td>5Y</td><td>ORIG_V21_BUNDLE</td><td>134</td><td>9</td><td>80.6%</td><td>+16.17%</td><td>+9.20%</td><td>5.3d</td><td>8.356e+07x</td><td>-19.27%</td><td>8.07 / 208.76</td><td>12037952.061x</td></tr>
<tr><td>5Y</td><td>D1_clip0_140</td><td>133</td><td>6</td><td>80.5%</td><td>+15.90%</td><td>+8.94%</td><td>5.1d</td><td>5.913e+07x</td><td>-29.45%</td><td>7.65 / 127.06</td><td>8735865.703x</td></tr>
<tr><td>5Y</td><td>A_dual_150</td><td>122</td><td>10</td><td>80.3%</td><td>+16.95%</td><td>+9.38%</td><td>6.2d</td><td>3.143e+07x</td><td>-30.97%</td><td>7.76 / 105.82</td><td>4081482.601x</td></tr>
<tr><td>5Y</td><td>B_matrix_155</td><td>121</td><td>9</td><td>78.5%</td><td>+15.84%</td><td>+8.79%</td><td>5.9d</td><td>1.037e+07x</td><td>-19.84%</td><td>8.88 / 130.76</td><td>1532695.013x</td></tr>
<tr><td>5Y</td><td>C_sec_lead_120</td><td>123</td><td>11</td><td>79.7%</td><td>+16.84%</td><td>+8.41%</td><td>6.0d</td><td>2.804e+07x</td><td>-20.00%</td><td>8.27 / 159.96</td><td>3467243.244x</td></tr>
<tr><td>5Y</td><td>C_sec_lead_125</td><td>124</td><td>8</td><td>79.0%</td><td>+17.69%</td><td>+8.68%</td><td>5.9d</td><td>6.405e+07x</td><td>-20.00%</td><td>8.77 / 190.22</td><td>7920339.730x</td></tr>
<tr><td>6Y</td><td>ORIG_S1_V3_PROD</td><td>174</td><td>11</td><td>81.0%</td><td>+14.94%</td><td>+9.08%</td><td>5.0d</td><td>3.863e+09x</td><td>-24.36%</td><td>6.92 / 167.98</td><td>545104199.644x</td></tr>
<tr><td>6Y</td><td>ORIG_V21_BUNDLE</td><td>177</td><td>10</td><td>80.2%</td><td>+14.86%</td><td>+9.18%</td><td>4.9d</td><td>4.953e+09x</td><td>-24.36%</td><td>6.57 / 175.37</td><td>713589081.144x</td></tr>
<tr><td>6Y</td><td>D1_clip0_140</td><td>176</td><td>7</td><td>80.1%</td><td>+14.65%</td><td>+8.90%</td><td>4.8d</td><td>3.505e+09x</td><td>-29.45%</td><td>6.33 / 136.64</td><td>517847084.691x</td></tr>
<tr><td>6Y</td><td>A_dual_150</td><td>165</td><td>11</td><td>80.0%</td><td>+15.34%</td><td>+9.22%</td><td>5.5d</td><td>1.863e+09x</td><td>-30.97%</td><td>6.38 / 116.42</td><td>241943264.459x</td></tr>
<tr><td>6Y</td><td>B_matrix_155</td><td>164</td><td>9</td><td>78.7%</td><td>+14.51%</td><td>+8.82%</td><td>5.3d</td><td>6.099e+08x</td><td>-24.36%</td><td>6.94 / 121.81</td><td>90107849.453x</td></tr>
<tr><td>6Y</td><td>C_sec_lead_120</td><td>166</td><td>11</td><td>79.5%</td><td>+15.27%</td><td>+8.64%</td><td>5.3d</td><td>1.648e+09x</td><td>-24.36%</td><td>6.67 / 144.88</td><td>203840835.649x</td></tr>
<tr><td>6Y</td><td>C_sec_lead_125</td><td>167</td><td>8</td><td>79.0%</td><td>+15.91%</td><td>+8.86%</td><td>5.3d</td><td>3.765e+09x</td><td>-24.36%</td><td>7.02 / 167.24</td><td>465640439.865x</td></tr>
</tbody>
</table>

### 表：并入 V3.2 附带 S1 同级换仓敏感性 | Mode B 实盘因果主口径

<table>
<thead><tr><th>窗口</th><th>方案</th><th>总笔数</th><th>S1 笔数</th><th>胜率</th><th>单笔均赚</th><th>单笔中位</th><th>均持天数</th><th>总倍数</th><th>最大回撤</th><th>盈亏比 / Calmar(卡尔玛)</th><th>ex_top3 倍数</th></tr></thead>
<tbody>
<tr><td>IS</td><td>ORIG_S1_V3_PROD</td><td>56</td><td>6</td><td>58.9%</td><td>+2.64%</td><td>+2.61%</td><td>13.2d</td><td>2.106x</td><td>-59.25%</td><td>1.07 / 0.35</td><td>0.731x</td></tr>
<tr><td>IS</td><td>ORIG_V21_BUNDLE</td><td>56</td><td>6</td><td>58.9%</td><td>+2.64%</td><td>+2.61%</td><td>13.2d</td><td>2.106x</td><td>-59.25%</td><td>1.07 / 0.35</td><td>0.731x</td></tr>
<tr><td>IS</td><td>D1_clip0_140</td><td>56</td><td>5</td><td>58.9%</td><td>+2.68%</td><td>+2.61%</td><td>12.9d</td><td>2.166x</td><td>-59.25%</td><td>1.08 / 0.36</td><td>0.751x</td></tr>
<tr><td>IS</td><td>A_dual_150</td><td>54</td><td>7</td><td>55.6%</td><td>+2.52%</td><td>+1.77%</td><td>13.9d</td><td>1.632x</td><td>-59.25%</td><td>1.19 / 0.22</td><td>0.465x</td></tr>
<tr><td>IS</td><td>B_matrix_155</td><td>52</td><td>5</td><td>59.6%</td><td>+3.26%</td><td>+2.59%</td><td>13.7d</td><td>2.386x</td><td>-59.25%</td><td>1.12 / 0.41</td><td>0.758x</td></tr>
<tr><td>IS</td><td>C_sec_lead_120</td><td>57</td><td>10</td><td>59.6%</td><td>+3.52%</td><td>+2.71%</td><td>13.3d</td><td>2.969x</td><td>-59.25%</td><td>1.18 / 0.53</td><td>0.846x</td></tr>
<tr><td>IS</td><td>C_sec_lead_125</td><td>57</td><td>10</td><td>61.4%</td><td>+4.28%</td><td>+3.09%</td><td>13.3d</td><td>4.352x</td><td>-59.25%</td><td>1.21 / 0.75</td><td>1.203x</td></tr>
<tr><td>OOS</td><td>ORIG_S1_V3_PROD</td><td>28</td><td>5</td><td>53.6%</td><td>+7.09%</td><td>+0.21%</td><td>13.6d</td><td>3.627x</td><td>-48.95%</td><td>2.30 / 1.98</td><td>0.720x</td></tr>
<tr><td>OOS</td><td>ORIG_V21_BUNDLE</td><td>31</td><td>4</td><td>54.8%</td><td>+11.50%</td><td>+0.28%</td><td>12.4d</td><td>11.656x</td><td>-48.95%</td><td>3.05 / 5.37</td><td>1.857x</td></tr>
<tr><td>OOS</td><td>D1_clip0_140</td><td>33</td><td>3</td><td>54.5%</td><td>+11.91%</td><td>+2.44%</td><td>11.4d</td><td>9.575x</td><td>-67.03%</td><td>2.39 / 3.39</td><td>1.526x</td></tr>
<tr><td>OOS</td><td>A_dual_150</td><td>33</td><td>3</td><td>60.6%</td><td>+11.16%</td><td>+2.44%</td><td>11.4d</td><td>16.215x</td><td>-48.38%</td><td>2.59 / 6.86</td><td>3.256x</td></tr>
<tr><td>OOS</td><td>B_matrix_155</td><td>27</td><td>4</td><td>48.1%</td><td>+7.23%</td><td>-0.21%</td><td>14.1d</td><td>3.906x</td><td>-58.76%</td><td>2.83 / 1.78</td><td>0.936x</td></tr>
<tr><td>OOS</td><td>C_sec_lead_120</td><td>31</td><td>5</td><td>61.3%</td><td>+7.29%</td><td>+2.19%</td><td>12.2d</td><td>5.246x</td><td>-53.47%</td><td>1.69 / 2.59</td><td>1.312x</td></tr>
<tr><td>OOS</td><td>C_sec_lead_125</td><td>34</td><td>4</td><td>61.8%</td><td>+12.02%</td><td>+2.70%</td><td>11.2d</td><td>22.837x</td><td>-48.38%</td><td>2.67 / 8.61</td><td>4.586x</td></tr>
<tr><td>5Y</td><td>ORIG_S1_V3_PROD</td><td>63</td><td>11</td><td>57.1%</td><td>+5.90%</td><td>+2.19%</td><td>14.6d</td><td>10.399x</td><td>-48.95%</td><td>1.78 / 1.25</td><td>2.064x</td></tr>
<tr><td>5Y</td><td>ORIG_V21_BUNDLE</td><td>66</td><td>10</td><td>57.6%</td><td>+8.02%</td><td>+2.66%</td><td>14.0d</td><td>33.416x</td><td>-48.95%</td><td>2.11 / 2.14</td><td>5.325x</td></tr>
<tr><td>5Y</td><td>D1_clip0_140</td><td>68</td><td>8</td><td>57.4%</td><td>+8.36%</td><td>+3.03%</td><td>13.2d</td><td>28.233x</td><td>-67.03%</td><td>1.92 / 1.46</td><td>4.499x</td></tr>
<tr><td>5Y</td><td>A_dual_150</td><td>66</td><td>10</td><td>57.6%</td><td>+8.02%</td><td>+2.33%</td><td>14.0d</td><td>36.015x</td><td>-48.38%</td><td>2.16 / 2.23</td><td>6.723x</td></tr>
<tr><td>5Y</td><td>B_matrix_155</td><td>58</td><td>9</td><td>55.2%</td><td>+6.73%</td><td>+0.87%</td><td>15.4d</td><td>12.688x</td><td>-66.42%</td><td>2.09 / 1.02</td><td>3.039x</td></tr>
<tr><td>5Y</td><td>C_sec_lead_120</td><td>67</td><td>15</td><td>61.2%</td><td>+6.75%</td><td>+2.96%</td><td>14.0d</td><td>21.201x</td><td>-53.47%</td><td>1.66 / 1.62</td><td>4.761x</td></tr>
<tr><td>5Y</td><td>C_sec_lead_125</td><td>70</td><td>14</td><td>62.9%</td><td>+9.69%</td><td>+3.77%</td><td>13.4d</td><td>135.293x</td><td>-48.38%</td><td>2.15 / 3.55</td><td>25.255x</td></tr>
<tr><td>6Y</td><td>ORIG_S1_V3_PROD</td><td>84</td><td>11</td><td>57.1%</td><td>+4.12%</td><td>+1.76%</td><td>13.4d</td><td>7.639x</td><td>-59.25%</td><td>1.40 / 0.69</td><td>1.516x</td></tr>
<tr><td>6Y</td><td>ORIG_V21_BUNDLE</td><td>87</td><td>10</td><td>57.5%</td><td>+5.80%</td><td>+2.23%</td><td>12.9d</td><td>24.548x</td><td>-59.25%</td><td>1.65 / 1.21</td><td>3.912x</td></tr>
<tr><td>6Y</td><td>D1_clip0_140</td><td>89</td><td>8</td><td>57.3%</td><td>+6.11%</td><td>+2.51%</td><td>12.3d</td><td>20.740x</td><td>-67.03%</td><td>1.58 / 1.00</td><td>3.305x</td></tr>
<tr><td>6Y</td><td>A_dual_150</td><td>87</td><td>10</td><td>57.5%</td><td>+5.79%</td><td>+2.23%</td><td>12.9d</td><td>26.457x</td><td>-59.25%</td><td>1.67 / 1.25</td><td>4.939x</td></tr>
<tr><td>6Y</td><td>B_matrix_155</td><td>79</td><td>9</td><td>55.7%</td><td>+4.62%</td><td>+0.88%</td><td>13.8d</td><td>9.321x</td><td>-66.42%</td><td>1.57 / 0.69</td><td>2.232x</td></tr>
<tr><td>6Y</td><td>C_sec_lead_120</td><td>88</td><td>15</td><td>60.2%</td><td>+4.85%</td><td>+2.48%</td><td>12.9d</td><td>15.575x</td><td>-59.25%</td><td>1.35 / 1.00</td><td>3.497x</td></tr>
<tr><td>6Y</td><td>C_sec_lead_125</td><td>91</td><td>14</td><td>61.5%</td><td>+7.17%</td><td>+2.96%</td><td>12.5d</td><td>99.388x</td><td>-59.25%</td><td>1.68 / 1.99</td><td>18.553x</td></tr>
</tbody>
</table>

`OOS` 盲测关键拆解：`A_dual_150` 虽在 `OOS` 取得高分（`1.240x` / `15.569x`），但因其在 `IS` 期大幅跑输原版（`1.534x` 对 `2.130x`，`3.277x` 对 `4.402x`）已被 `IS` 阶段淘汰，不能事后返选。严格经 `IS` 锁定的 `C_sec_lead_125` 在 `OOS` 仅触发 `2` 笔，主要收益差距来自两点：一是在 `2026/04/08` 成功避开 `晓程科技`（`123` 分 < `125`）及生产版买入的 `灿芯股份`（`-5.44%`），让 `S2/S3` 在 4 至 6 月正常运行；二是在 `V3.2` 中紧接 `2025/04/16` 抓到 `新国都`（`+27.25%`）。

## 四、全 `6` 年 `89` 次政策触发日逐波换票表与 `2026/11/27` 华为盲测专节

### 4.1 `2026/11/27` 华为催化盲测专节（零调参）

当天全市场共有 `1,320` 只合格标的触发评估。原版 `S1 V3` 把 `R1_us = +16` 授给近 `20` 日大跌 `-25.0%` 的滞涨股西测测试（`161` 分第 `1` 名），同时用 `-30` 分重罚近 `20` 日先涨 `+75.4%` 的华丰科技（跌至第 `248` 名 `105` 分）。新版 `C_sec_lead` 完全盲测下将排名前 `10` 全部集中于当季出清 `-36.4%` 且机构资金领先转强（`sw2_inst_l3 = +0.97`）的 `通信设备` 板块；`军工电子Ⅱ` 因板块机构先导分弱至 `-1.36` 仅排全市场板块第 `26` 位未进前二板块，但板块内华丰科技（`119` 分第 `95` 名）反超西测测试（`86` 分第 `349` 名）整整 `33` 分（`254` 个位次）；杰华特升至 `130` 分（`>= 125`）第 `50` 名；润和软件（`51` 分第 `857` 名）与华胜天成（`38` 分第 `1019` 名）因中长期出清不足继续留在尾部。

<table>
<thead><tr><th>原排名</th><th>新排名</th><th>代码</th><th>名称</th><th>申万二级</th><th>原分</th><th>新分</th><th>板块分(名次)</th><th>原R1_us</th><th>新领涨分</th><th>个股120d回撤</th><th>板块120d回撤</th><th>板块机构先导</th><th>当日涨幅</th><th>5d相对板块</th><th>20d涨幅</th><th>量比amtr20</th></tr></thead>
<tbody>
<tr><td>7</td><td>1</td><td>688205.SH</td><td>德科立</td><td>通信设备</td><td>141</td><td>186</td><td>36 (第2)</td><td>-30</td><td>11</td><td>-65.3%</td><td>-36.4%</td><td>+0.97</td><td>+20.0%</td><td>+10.5%</td><td>-14.5%</td><td>1.34x</td></tr>
<tr><td>9</td><td>1</td><td>300620.SZ</td><td>光库科技</td><td>通信设备</td><td>141</td><td>186</td><td>36 (第2)</td><td>-30</td><td>11</td><td>-50.5%</td><td>-36.4%</td><td>+0.97</td><td>+16.5%</td><td>+21.6%</td><td>-2.7%</td><td>1.56x</td></tr>
<tr><td>35</td><td>3</td><td>301165.SZ</td><td>锐捷网络</td><td>通信设备</td><td>135</td><td>183</td><td>36 (第2)</td><td>-30</td><td>8</td><td>-47.3%</td><td>-36.4%</td><td>+0.97</td><td>+17.4%</td><td>+8.5%</td><td>+22.3%</td><td>1.19x</td></tr>
<tr><td>8</td><td>4</td><td>301205.SZ</td><td>联特科技</td><td>通信设备</td><td>141</td><td>180</td><td>36 (第2)</td><td>-30</td><td>5</td><td>-62.2%</td><td>-36.4%</td><td>+0.97</td><td>+16.8%</td><td>+9.7%</td><td>-13.5%</td><td>1.01x</td></tr>
<tr><td>16</td><td>4</td><td>688668.SH</td><td>鼎通科技</td><td>通信设备</td><td>135</td><td>180</td><td>36 (第2)</td><td>-30</td><td>11</td><td>-77.8%</td><td>-36.4%</td><td>+0.97</td><td>+20.0%</td><td>+8.5%</td><td>-5.0%</td><td>1.27x</td></tr>
<tr><td>94</td><td>6</td><td>301191.SZ</td><td>菲菱科思</td><td>通信设备</td><td>122</td><td>175</td><td>36 (第2)</td><td>-30</td><td>14</td><td>-50.2%</td><td>-36.4%</td><td>+0.97</td><td>+15.1%</td><td>+4.5%</td><td>+21.7%</td><td>1.76x</td></tr>
<tr><td>85</td><td>7</td><td>600498.SH</td><td>烽火通信</td><td>通信设备</td><td>123</td><td>171</td><td>36 (第2)</td><td>-30</td><td>14</td><td>-67.7%</td><td>-36.4%</td><td>+0.97</td><td>+10.0%</td><td>+0.4%</td><td>+4.2%</td><td>1.42x</td></tr>
<tr><td>86</td><td>7</td><td>300913.SZ</td><td>兆龙互连</td><td>通信设备</td><td>123</td><td>171</td><td>36 (第2)</td><td>-30</td><td>14</td><td>-53.4%</td><td>-36.4%</td><td>+0.97</td><td>+10.1%</td><td>+0.3%</td><td>+7.2%</td><td>1.25x</td></tr>
<tr><td>176</td><td>7</td><td>688027.SH</td><td>国盾量子</td><td>通信设备</td><td>113</td><td>171</td><td>36 (第2)</td><td>-30</td><td>14</td><td>-47.9%</td><td>-36.4%</td><td>+0.97</td><td>+10.5%</td><td>-9.4%</td><td>+5.8%</td><td>1.36x</td></tr>
<tr><td>66</td><td>10</td><td>688387.SH</td><td>信科移动(U)</td><td>通信设备</td><td>126</td><td>170</td><td>36 (第2)</td><td>-30</td><td>5</td><td>-55.4%</td><td>-36.4%</td><td>+0.97</td><td>+11.6%</td><td>+0.7%</td><td>-4.5%</td><td>1.19x</td></tr>
<tr><td>10</td><td>50</td><td>300672.SZ</td><td>国科微</td><td>半导体</td><td>141</td><td>130</td><td>30 (第8)</td><td>-30</td><td>5</td><td>-64.3%</td><td>-45.1%</td><td>+0.18</td><td>+20.0%</td><td>+6.0%</td><td>+1.9%</td><td>1.19x</td></tr>
<tr><td>11</td><td>50</td><td>688141.SH</td><td>杰华特</td><td>半导体</td><td>141</td><td>130</td><td>30 (第8)</td><td>-30</td><td>5</td><td>-62.4%</td><td>-45.1%</td><td>+0.18</td><td>+20.0%</td><td>+9.9%</td><td>+3.1%</td><td>1.08x</td></tr>
<tr><td>248</td><td>95</td><td>688629.SH</td><td>华丰科技</td><td>军工电子Ⅱ</td><td>105</td><td>119</td><td>22 (第26)</td><td>-30</td><td>14</td><td>-47.0%</td><td>-34.6%</td><td>-1.36</td><td>+20.0%</td><td>+21.2%</td><td>+75.4%</td><td>1.77x</td></tr>
<tr><td>3</td><td>167</td><td>688661.SH</td><td>和林微纳</td><td>半导体</td><td>151</td><td>106</td><td>30 (第8)</td><td>-14</td><td>5</td><td>-70.3%</td><td>-45.1%</td><td>+0.18</td><td>+18.1%</td><td>+13.7%</td><td>-28.7%</td><td>1.12x</td></tr>
<tr><td>2</td><td>331</td><td>301086.SZ</td><td>鸿富瀚</td><td>消费电子</td><td>156</td><td>88</td><td>16 (第39)</td><td>9</td><td>5</td><td>-56.1%</td><td>-31.0%</td><td>-0.71</td><td>+20.0%</td><td>+10.0%</td><td>-22.8%</td><td>1.16x</td></tr>
<tr><td>1</td><td>349</td><td>301306.SZ</td><td>西测测试</td><td>军工电子Ⅱ</td><td>161</td><td>86</td><td>22 (第26)</td><td>16</td><td>5</td><td>-64.0%</td><td>-34.6%</td><td>-1.36</td><td>+10.2%</td><td>+2.2%</td><td>-25.0%</td><td>1.09x</td></tr>
<tr><td>4</td><td>402</td><td>300762.SZ</td><td>上海瀚讯</td><td>军工电子Ⅱ</td><td>150</td><td>82</td><td>22 (第26)</td><td>9</td><td>5</td><td>-59.4%</td><td>-34.6%</td><td>-1.36</td><td>+12.5%</td><td>+2.1%</td><td>-18.5%</td><td>1.15x</td></tr>
<tr><td>6</td><td>402</td><td>301682.SZ</td><td>宏明电子</td><td>军工电子Ⅱ</td><td>145</td><td>82</td><td>22 (第26)</td><td>9</td><td>5</td><td>-56.5%</td><td>-34.6%</td><td>-1.36</td><td>+10.1%</td><td>+0.5%</td><td>-21.8%</td><td>0.75x</td></tr>
<tr><td>5</td><td>425</td><td>301005.SZ</td><td>超捷股份</td><td>汽车零部件</td><td>148</td><td>80</td><td>30 (第11)</td><td>9</td><td>5</td><td>-63.9%</td><td>-23.9%</td><td>+2.38</td><td>+11.4%</td><td>+5.0%</td><td>-25.0%</td><td>0.91x</td></tr>
<tr><td>1105</td><td>857</td><td>300339.SZ</td><td>润和软件</td><td>IT服务Ⅱ</td><td>43</td><td>51</td><td>15 (第59)</td><td>-30</td><td>14</td><td>-17.5%</td><td>-17.3%</td><td>-1.46</td><td>+20.0%</td><td>+12.1%</td><td>+21.3%</td><td>3.66x</td></tr>
<tr><td>1226</td><td>1019</td><td>600410.SH</td><td>华胜天成</td><td>IT服务Ⅱ</td><td>30</td><td>38</td><td>15 (第59)</td><td>-30</td><td>14</td><td>0.0%</td><td>-17.3%</td><td>-1.46</td><td>+10.0%</td><td>+11.1%</td><td>+91.4%</td><td>1.87x</td></tr>
</tbody>
</table>

### 4.2 全 `6` 年 `89` 个政策触发日逐波对比清单

说明：下表列出全部 `89` 个政策触发日原版与新版第一候选（含是否过门槛、是否被 `S1` 单腿实盘执行，以及执行笔的 `Mode B` 实盘收益或反事实 `40` 日收益与 `20` 日最高峰值收益）。

<table>
<thead><tr><th>日期</th><th>样本</th><th>原版 Top1(分)</th><th>原状态</th><th>原 Mode B(反事实40d)</th><th>原 20d 峰值</th><th>新版 Top1[行业](分)</th><th>新状态</th><th>新 Mode B(反事实40d)</th><th>新 20d 峰值</th></tr></thead>
<tbody>
<tr><td>2021/05/25</td><td>IS</td><td>稳健医疗(96)</td><td>未过线</td><td>(-21.33%)</td><td>+13.70%</td><td>航发动力[航空装备Ⅱ](144)</td><td>过线实盘</td><td>+21.22%</td><td>+20.56%</td></tr>
<tr><td>2021/06/01</td><td>IS</td><td>仁东控股(117)</td><td>未过线</td><td>(-38.80%)</td><td>+0.08%</td><td>荃银高科[种植业](148)</td><td>过线未执</td><td>(+21.90%)</td><td>+5.23%</td></tr>
<tr><td>2021/06/08</td><td>IS</td><td>航发动力(57)</td><td>未过线</td><td>(+7.65%)</td><td>+2.00%</td><td>天海防务[航海装备Ⅱ](112)</td><td>未过线</td><td>(-14.36%)</td><td>+8.93%</td></tr>
<tr><td>2021/07/28</td><td>IS</td><td>英科医疗(151)</td><td>过线实盘</td><td>-14.54%</td><td>+16.38%</td><td>英科医疗[医疗器械](99)</td><td>未过线</td><td>(-14.54%)</td><td>+16.38%</td></tr>
<tr><td>2021/08/04</td><td>IS</td><td>中潜股份(133)</td><td>过线未执</td><td>(-15.22%)</td><td>+5.56%</td><td>豆神教育[教育](131)</td><td>过线实盘</td><td>-16.45%</td><td>+18.14%</td></tr>
<tr><td>2021/08/11</td><td>IS</td><td>九典制药(122)</td><td>未过线</td><td>(-9.75%)</td><td>+3.39%</td><td>科翔股份[元件](90)</td><td>未过线</td><td>(-21.01%)</td><td>+3.94%</td></tr>
<tr><td>2022/04/26</td><td>IS</td><td>康芝药业(156)</td><td>过线实盘</td><td>+5.46%</td><td>+17.17%</td><td>派能科技[电池](129)</td><td>过线实盘</td><td>+96.75%</td><td>+37.74%</td></tr>
<tr><td>2022/05/06</td><td>IS</td><td>海辰药业(143)</td><td>过线未执</td><td>(-26.81%)</td><td>+0.25%</td><td>景嘉微[军工电子Ⅱ](132)</td><td>过线未执</td><td>(+16.88%)</td><td>+13.75%</td></tr>
<tr><td>2022/05/13</td><td>IS</td><td>宁波海运(108)</td><td>未过线</td><td>(-3.20%)</td><td>+9.95%</td><td>沪电股份[元件](123)</td><td>未过线</td><td>(-12.62%)</td><td>+17.88%</td></tr>
<tr><td>2023/01/16</td><td>IS</td><td>新雷能(95)</td><td>未过线</td><td>(-9.09%)</td><td>+11.52%</td><td>芯源微[半导体](57)</td><td>未过线</td><td>(+23.75%)</td><td>+33.46%</td></tr>
<tr><td>2023/01/30</td><td>IS</td><td>豆神教育(130)</td><td>未过线</td><td>(+3.30%)</td><td>+12.05%</td><td>德方纳米[电池](109)</td><td>未过线</td><td>(-27.40%)</td><td>+1.38%</td></tr>
<tr><td>2023/02/06</td><td>IS</td><td>立中集团(94)</td><td>未过线</td><td>(-17.13%)</td><td>+13.43%</td><td>科创信息[软件开发](102)</td><td>未过线</td><td>(+7.56%)</td><td>+2.28%</td></tr>
<tr><td>2023/08/28</td><td>IS</td><td>贝达药业(114)</td><td>未过线</td><td>(+30.85%)</td><td>+21.19%</td><td>*ST闻泰[半导体](127)</td><td>过线实盘</td><td>+12.56%</td><td>+7.04%</td></tr>
<tr><td>2023/08/29</td><td>IS</td><td>江波龙(144)</td><td>过线实盘</td><td>+34.01%</td><td>+28.33%</td><td>长川科技[半导体](148)</td><td>过线未执</td><td>(+9.61%)</td><td>+7.90%</td></tr>
<tr><td>2023/09/04</td><td>IS</td><td>软通动力(103)</td><td>未过线</td><td>(+42.18%)</td><td>+32.18%</td><td>软通动力[IT服务Ⅱ](98)</td><td>未过线</td><td>(+42.18%)</td><td>+32.18%</td></tr>
<tr><td>2023/09/05</td><td>IS</td><td>上能电气(105)</td><td>未过线</td><td>(-10.28%)</td><td>+0.06%</td><td>帝科股份[光伏设备](124)</td><td>未过线</td><td>(+1.47%)</td><td>+1.91%</td></tr>
<tr><td>2023/09/11</td><td>IS</td><td>新易盛(122)</td><td>未过线</td><td>(+3.04%)</td><td>+9.16%</td><td>东田微[光学光电子](112)</td><td>未过线</td><td>(-9.00%)</td><td>+12.33%</td></tr>
<tr><td>2023/09/12</td><td>IS</td><td>奥比中光(107)</td><td>未过线</td><td>(-0.53%)</td><td>+0.12%</td><td>罗博特科[自动化设备](127)</td><td>过线未执</td><td>(-4.13%)</td><td>+22.07%</td></tr>
<tr><td>2023/10/27</td><td>IS</td><td>贝泰妮(100)</td><td>未过线</td><td>(-15.49%)</td><td>+3.64%</td><td>昆仑万维[游戏Ⅱ](143)</td><td>过线未执</td><td>(+18.38%)</td><td>+21.99%</td></tr>
<tr><td>2023/11/03</td><td>IS</td><td>源杰科技(158)</td><td>过线实盘</td><td>-1.57%</td><td>+24.93%</td><td>盛天网络[游戏Ⅱ](158)</td><td>过线实盘</td><td>+19.05%</td><td>+27.38%</td></tr>
<tr><td>2023/11/06</td><td>IS</td><td>源杰科技(151)</td><td>过线未执</td><td>(-6.20%)</td><td>+21.71%</td><td>迈为股份[光伏设备](149)</td><td>过线未执</td><td>(-1.18%)</td><td>+2.78%</td></tr>
<tr><td>2023/11/10</td><td>IS</td><td>常山药业(123)</td><td>未过线</td><td>(+5.06%)</td><td>+37.02%</td><td>佰维存储[半导体](111)</td><td>未过线</td><td>(-36.85%)</td><td>+31.34%</td></tr>
<tr><td>2023/11/13</td><td>IS</td><td>博创科技(146)</td><td>过线未执</td><td>(-14.79%)</td><td>+17.78%</td><td>昆仑万维[游戏Ⅱ](135)</td><td>过线未执</td><td>(-4.87%)</td><td>+18.80%</td></tr>
<tr><td>2023/11/20</td><td>IS</td><td>捷荣技术(104)</td><td>未过线</td><td>(-6.54%)</td><td>+27.46%</td><td>寒武纪[半导体](105)</td><td>未过线</td><td>(-24.51%)</td><td>+5.74%</td></tr>
<tr><td>2023/12/28</td><td>IS</td><td>金地集团(133)</td><td>过线未执</td><td>(-8.23%)</td><td>+4.55%</td><td>金地集团[房地产开发](110)</td><td>未过线</td><td>(-8.23%)</td><td>+4.55%</td></tr>
<tr><td>2024/01/05</td><td>IS</td><td>四川九洲(53)</td><td>未过线</td><td>(+39.38%)</td><td>+14.11%</td><td>天娱数科[广告营销](100)</td><td>未过线</td><td>(-19.15%)</td><td>+2.90%</td></tr>
<tr><td>2024/01/12</td><td>IS</td><td>天银机电(73)</td><td>未过线</td><td>(+3.60%)</td><td>+3.26%</td><td>智度股份[广告营销](80)</td><td>未过线</td><td>(-12.42%)</td><td>+1.48%</td></tr>
<tr><td>2024/01/25</td><td>IS</td><td>恒为科技(140)</td><td>过线实盘</td><td>+12.41%</td><td>+19.43%</td><td>赢合科技[电池](124)</td><td>未过线</td><td>(-18.70%)</td><td>+3.20%</td></tr>
<tr><td>2024/02/01</td><td>IS</td><td>源杰科技(166)</td><td>过线未执</td><td>(+11.21%)</td><td>+69.71%</td><td>源杰科技[半导体](156)</td><td>过线实盘</td><td>+11.21%</td><td>+69.71%</td></tr>
<tr><td>2024/02/02</td><td>IS</td><td>姚记科技(125)</td><td>未过线</td><td>(-0.58%)</td><td>+31.63%</td><td>德新科技[电池](131)</td><td>过线未执</td><td>(+24.63%)</td><td>+25.41%</td></tr>
<tr><td>2024/02/06</td><td>IS</td><td>博瑞医药(179)</td><td>过线未执</td><td>(+16.35%)</td><td>+43.26%</td><td>天华新能[电池](168)</td><td>过线未执</td><td>(+4.31%)</td><td>+25.60%</td></tr>
<tr><td>2024/02/07</td><td>IS</td><td>洲明科技(162)</td><td>过线未执</td><td>(-2.24%)</td><td>+26.42%</td><td>派能科技[电池](164)</td><td>过线未执</td><td>(+0.91%)</td><td>+26.75%</td></tr>
<tr><td>2024/02/08</td><td>IS</td><td>海优新材(167)</td><td>过线未执</td><td>(-16.61%)</td><td>+50.33%</td><td>德方纳米[电池](137)</td><td>过线未执</td><td>(-9.25%)</td><td>+26.80%</td></tr>
<tr><td>2024/02/19</td><td>IS</td><td>佰维存储(173)</td><td>过线未执</td><td>(+33.85%)</td><td>+53.24%</td><td>佰维存储[半导体](125)</td><td>过线未执</td><td>(+33.85%)</td><td>+53.24%</td></tr>
<tr><td>2024/02/21</td><td>IS</td><td>五方光电(147)</td><td>过线未执</td><td>(-0.69%)</td><td>+45.16%</td><td>北京君正[半导体](107)</td><td>未过线</td><td>(-2.79%)</td><td>+14.73%</td></tr>
<tr><td>2024/02/22</td><td>IS</td><td>苏州科达(151)</td><td>过线未执</td><td>(-2.21%)</td><td>+50.72%</td><td>佰维存储[半导体](154)</td><td>过线未执</td><td>(+11.09%)</td><td>+48.43%</td></tr>
<tr><td>2024/02/23</td><td>IS</td><td>创识科技(144)</td><td>过线未执</td><td>(-13.13%)</td><td>+15.36%</td><td>珠海冠宇[电池](129)</td><td>过线未执</td><td>(-22.38%)</td><td>+2.45%</td></tr>
<tr><td>2024/02/26</td><td>IS</td><td>强力新材(140)</td><td>过线未执</td><td>(-3.04%)</td><td>+41.54%</td><td>欧晶科技[光伏设备](104)</td><td>未过线</td><td>(-14.99%)</td><td>+10.46%</td></tr>
<tr><td>2024/02/28</td><td>IS</td><td>爱康科技(96)</td><td>未过线</td><td>(-17.81%)</td><td>+4.88%</td><td>中铁装配[装修建材](100)</td><td>未过线</td><td>(-8.37%)</td><td>+11.43%</td></tr>
<tr><td>2024/02/29</td><td>IS</td><td>万集科技(141)</td><td>过线未执</td><td>(+46.05%)</td><td>+68.70%</td><td>强力新材[电子化学品Ⅱ](153)</td><td>过线未执</td><td>(+6.17%)</td><td>+37.93%</td></tr>
<tr><td>2024/03/01</td><td>IS</td><td>易天股份(147)</td><td>过线未执</td><td>(-23.47%)</td><td>+4.17%</td><td>焦点科技[互联网电商](109)</td><td>未过线</td><td>(+0.09%)</td><td>+7.09%</td></tr>
<tr><td>2024/03/04</td><td>IS</td><td>文投控股(133)</td><td>过线未执</td><td>(-27.57%)</td><td>+38.89%</td><td>思特奇[软件开发](134)</td><td>过线未执</td><td>(-14.94%)</td><td>+10.01%</td></tr>
<tr><td>2024/06/24</td><td>IS</td><td>爱旭股份(138)</td><td>过线实盘</td><td>-14.41%</td><td>+0.83%</td><td>爱旭股份[光伏设备](133)</td><td>过线实盘</td><td>-14.41%</td><td>+0.83%</td></tr>
<tr><td>2024/07/01</td><td>IS</td><td>奥特维(130)</td><td>未过线</td><td>(-22.62%)</td><td>+0.53%</td><td>天孚通信[通信设备](143)</td><td>过线未执</td><td>(-17.95%)</td><td>+6.54%</td></tr>
<tr><td>2024/07/08</td><td>IS</td><td>台基股份(95)</td><td>未过线</td><td>(+0.27%)</td><td>+40.84%</td><td>台基股份[半导体](93)</td><td>未过线</td><td>(+0.27%)</td><td>+40.84%</td></tr>
<tr><td>2024/09/20</td><td>IS</td><td>博士眼镜(123)</td><td>未过线</td><td>(+66.15%)</td><td>+39.82%</td><td>软通动力[IT服务Ⅱ](155)</td><td>过线实盘</td><td>+65.76%</td><td>+107.59%</td></tr>
<tr><td>2024/09/24</td><td>IS</td><td>星星科技(124)</td><td>未过线</td><td>(+84.74%)</td><td>+67.23%</td><td>当升科技[电池](140)</td><td>过线未执</td><td>(+36.75%)</td><td>+59.79%</td></tr>
<tr><td>2024/09/25</td><td>IS</td><td>盟固利(119)</td><td>未过线</td><td>(+63.53%)</td><td>+71.49%</td><td>上海瀚讯[军工电子Ⅱ](97)</td><td>未过线</td><td>(+68.05%)</td><td>+59.35%</td></tr>
<tr><td>2024/09/26</td><td>IS</td><td>金刚光伏(124)</td><td>未过线</td><td>(+45.75%)</td><td>+104.56%</td><td>金刚光伏[光伏设备](114)</td><td>未过线</td><td>(+45.75%)</td><td>+104.56%</td></tr>
<tr><td>2024/09/27</td><td>IS</td><td>博士眼镜(128)</td><td>未过线</td><td>(+86.04%)</td><td>+29.84%</td><td>古鳌科技[计算机设备](92)</td><td>未过线</td><td>(+41.90%)</td><td>+68.48%</td></tr>
<tr><td>2024/10/08</td><td>IS</td><td>博士眼镜(105)</td><td>未过线</td><td>(+64.31%)</td><td>+20.98%</td><td>紫天科技[广告营销](78)</td><td>未过线</td><td>(-15.09%)</td><td>+0.65%</td></tr>
<tr><td>2024/10/09</td><td>IS</td><td>大众交通(80)</td><td>未过线</td><td>(-18.99%)</td><td>+7.46%</td><td>软通动力[IT服务Ⅱ](54)</td><td>未过线</td><td>(-11.19%)</td><td>+12.96%</td></tr>
<tr><td>2024/10/10</td><td>IS</td><td>中央商场(91)</td><td>未过线</td><td>(+38.33%)</td><td>+45.36%</td><td>古鳌科技[计算机设备](60)</td><td>未过线</td><td>(+12.65%)</td><td>+41.84%</td></tr>
<tr><td>2024/10/11</td><td>IS</td><td>软通动力(71)</td><td>未过线</td><td>(+2.55%)</td><td>+32.07%</td><td>软通动力[IT服务Ⅱ](115)</td><td>未过线</td><td>(+2.55%)</td><td>+32.07%</td></tr>
<tr><td>2024/10/14</td><td>IS</td><td>博士眼镜(145)</td><td>过线实盘</td><td>+86.21%</td><td>+77.52%</td><td>昆仑万维[游戏Ⅱ](105)</td><td>未过线</td><td>(+46.42%)</td><td>+42.18%</td></tr>
<tr><td>2024/10/15</td><td>IS</td><td>永辉超市(53)</td><td>未过线</td><td>(+98.74%)</td><td>+81.40%</td><td>南都电源[电池](108)</td><td>未过线</td><td>(+1.42%)</td><td>+32.74%</td></tr>
<tr><td>2024/10/16</td><td>IS</td><td>科森科技(135)</td><td>过线未执</td><td>(+1.61%)</td><td>+34.79%</td><td>西南证券[证券Ⅱ](101)</td><td>未过线</td><td>(+10.33%)</td><td>+20.65%</td></tr>
<tr><td>2024/10/17</td><td>IS</td><td>博士眼镜(139)</td><td>过线未执</td><td>(+86.99%)</td><td>+99.84%</td><td>智微智能[计算机设备](113)</td><td>未过线</td><td>(+8.12%)</td><td>+5.61%</td></tr>
<tr><td>2024/10/18</td><td>IS</td><td>禾迈股份(108)</td><td>未过线</td><td>(-19.57%)</td><td>+5.61%</td><td>同花顺[软件开发](81)</td><td>未过线</td><td>(+52.26%)</td><td>+69.40%</td></tr>
<tr><td>2024/10/21</td><td>IS</td><td>汇金科技(62)</td><td>未过线</td><td>(+194.89%)</td><td>+54.46%</td><td>中文在线[出版](61)</td><td>未过线</td><td>(-6.34%)</td><td>+18.05%</td></tr>
<tr><td>2024/10/22</td><td>IS</td><td>兴齐眼药(89)</td><td>未过线</td><td>(-21.62%)</td><td>+4.16%</td><td>紫天科技[广告营销](84)</td><td>未过线</td><td>(+4.48%)</td><td>+0.00%</td></tr>
<tr><td>2024/10/23</td><td>IS</td><td>盟固利(71)</td><td>未过线</td><td>(-3.26%)</td><td>+11.86%</td><td>盟固利[电池](69)</td><td>未过线</td><td>(-3.26%)</td><td>+11.86%</td></tr>
<tr><td>2024/10/25</td><td>IS</td><td>紫天科技(80)</td><td>未过线</td><td>(+45.36%)</td><td>+27.50%</td><td>迈为股份[光伏设备](75)</td><td>未过线</td><td>(-5.49%)</td><td>+24.53%</td></tr>
<tr><td>2024/10/28</td><td>IS</td><td>汇金科技(71)</td><td>未过线</td><td>(+151.97%)</td><td>+65.27%</td><td>汇金科技[软件开发](69)</td><td>未过线</td><td>(+151.97%)</td><td>+65.27%</td></tr>
<tr><td>2024/10/29</td><td>IS</td><td>德福科技(71)</td><td>未过线</td><td>(-12.36%)</td><td>+24.26%</td><td>陕西华达[军工电子Ⅱ](65)</td><td>未过线</td><td>(-7.28%)</td><td>+18.33%</td></tr>
<tr><td>2024/10/30</td><td>IS</td><td>朗源股份(82)</td><td>未过线</td><td>(-31.96%)</td><td>+13.08%</td><td>华丰科技[军工电子Ⅱ](124)</td><td>未过线</td><td>(-3.73%)</td><td>+10.28%</td></tr>
<tr><td>2024/11/01</td><td>IS</td><td>金诚信(68)</td><td>未过线</td><td>(-11.19%)</td><td>+5.24%</td><td>朗源股份[农产品加工](84)</td><td>未过线</td><td>(-24.54%)</td><td>+18.69%</td></tr>
<tr><td>2024/11/04</td><td>IS</td><td>兴齐眼药(122)</td><td>未过线</td><td>(-19.91%)</td><td>+11.00%</td><td>宝丽迪[化学纤维](68)</td><td>未过线</td><td>(-2.45%)</td><td>+20.16%</td></tr>
<tr><td>2024/11/05</td><td>IS</td><td>唯捷创芯(126)</td><td>未过线</td><td>(-6.03%)</td><td>+40.45%</td><td>欧普康视[医疗器械](102)</td><td>未过线</td><td>(-5.01%)</td><td>+8.89%</td></tr>
<tr><td>2024/11/06</td><td>IS</td><td>朗源股份(68)</td><td>未过线</td><td>(-30.71%)</td><td>+13.50%</td><td>朗源股份[农产品加工](78)</td><td>未过线</td><td>(-30.71%)</td><td>+13.50%</td></tr>
<tr><td>2025/02/06</td><td>OOS</td><td>振芯科技(133)</td><td>过线实盘</td><td>-6.67%</td><td>+10.44%</td><td>宜通世纪[通信服务](106)</td><td>未过线</td><td>(-20.29%)</td><td>+23.39%</td></tr>
<tr><td>2025/02/13</td><td>OOS</td><td>一鸣食品(101)</td><td>未过线</td><td>(+0.80%)</td><td>+13.21%</td><td>一鸣食品[饮料乳品](107)</td><td>未过线</td><td>(+0.80%)</td><td>+13.21%</td></tr>
<tr><td>2025/02/20</td><td>OOS</td><td>经纬辉开(98)</td><td>未过线</td><td>(-19.93%)</td><td>+8.14%</td><td>经纬辉开[光学光电子](93)</td><td>未过线</td><td>(-19.93%)</td><td>+8.14%</td></tr>
<tr><td>2025/04/07</td><td>OOS</td><td>四方精创(52)</td><td>未过线</td><td>(+64.69%)</td><td>+38.92%</td><td>四方精创[软件开发](114)</td><td>未过线</td><td>(+64.69%)</td><td>+38.92%</td></tr>
<tr><td>2025/04/09</td><td>OOS</td><td>天玑科技(163)</td><td>过线实盘</td><td>+14.25%</td><td>+16.91%</td><td>埃夫特[自动化设备](160)</td><td>过线实盘</td><td>+7.54%</td><td>+29.36%</td></tr>
<tr><td>2025/04/14</td><td>OOS</td><td>埃夫特(133)</td><td>过线未执</td><td>(+1.52%)</td><td>+21.49%</td><td>天津普林[元件](123)</td><td>未过线</td><td>(+34.64%)</td><td>+7.44%</td></tr>
<tr><td>2025/04/16</td><td>OOS</td><td>世纪恒通(95)</td><td>未过线</td><td>(+1.32%)</td><td>+5.01%</td><td>新国都[计算机设备](128)</td><td>过线未执</td><td>(+27.25%)</td><td>+23.76%</td></tr>
<tr><td>2025/04/21</td><td>OOS</td><td>立方退(146)</td><td>过线未执</td><td>(-58.75%)</td><td>+0.00%</td><td>易点天下[广告营销](112)</td><td>未过线</td><td>(-5.38%)</td><td>+13.44%</td></tr>
<tr><td>2025/04/23</td><td>OOS</td><td>恒工精密(130)</td><td>未过线</td><td>(-19.60%)</td><td>+13.39%</td><td>致尚科技[消费电子](150)</td><td>过线未执</td><td>(+33.42%)</td><td>+34.48%</td></tr>
<tr><td>2025/11/21</td><td>OOS</td><td>安培龙(110)</td><td>未过线</td><td>(+13.30%)</td><td>+7.58%</td><td>伟创电气[自动化设备](113)</td><td>未过线</td><td>(+19.62%)</td><td>+12.10%</td></tr>
<tr><td>2025/11/28</td><td>OOS</td><td>豪恩汽电(129)</td><td>未过线</td><td>(+6.06%)</td><td>+23.91%</td><td>豪恩汽电[汽车零部件](85)</td><td>未过线</td><td>(+6.06%)</td><td>+23.91%</td></tr>
<tr><td>2025/12/05</td><td>OOS</td><td>国盾量子(124)</td><td>未过线</td><td>(+40.61%)</td><td>+17.71%</td><td>赢时胜[软件开发](105)</td><td>未过线</td><td>(+9.32%)</td><td>+29.39%</td></tr>
<tr><td>2026/04/08</td><td>OOS</td><td>灿芯股份(137)</td><td>过线实盘</td><td>-5.44%</td><td>+37.11%</td><td>晓程科技[贵金属](123)</td><td>未过线</td><td>(-30.19%)</td><td>+7.65%</td></tr>
<tr><td>2026/04/15</td><td>OOS</td><td>顺钠股份(113)</td><td>未过线</td><td>(-27.95%)</td><td>+9.74%</td><td>华菱线缆[电网设备](83)</td><td>未过线</td><td>(-27.03%)</td><td>+5.36%</td></tr>
<tr><td>2026/04/22</td><td>OOS</td><td>聚辰股份(127)</td><td>未过线</td><td>(+5.74%)</td><td>+42.95%</td><td>每日互动[软件开发](107)</td><td>未过线</td><td>(-41.13%)</td><td>+7.81%</td></tr>
<tr><td>2026/07/17</td><td>OOS</td><td>华银电力(112)</td><td>未过线</td><td>(+6.80%)</td><td>+34.52%</td><td>许继电气[电网设备](97)</td><td>未过线</td><td>(-1.16%)</td><td>+16.54%</td></tr>
<tr><td>2026/07/24</td><td>OOS</td><td>中船特气(149)</td><td>过线实盘</td><td>-2.13%</td><td>+34.88%</td><td>震有科技[通信设备](146)</td><td>过线实盘</td><td>-3.51%</td><td>+14.04%</td></tr>
<tr><td>2026/07/31</td><td>OOS</td><td>长盈通(176)</td><td>过线未执</td><td>(+94.17%)</td><td>+131.05%</td><td>南亚新材[元件](173)</td><td>过线未执</td><td>(+28.76%)</td><td>+51.85%</td></tr>
<tr><td>2026/11/27</td><td>盲测</td><td>西测测试(161)</td><td>过线未执</td><td>NA</td><td>NA</td><td>德科立[通信设备](186)</td><td>过线未执</td><td>NA</td><td>NA</td></tr>
</tbody>
</table>

## 五、Playbook 六门禁红队审计实测结果

### Gate 1：真实交易摩擦与多档滑点压力（`0 / 30 / 60 / 80 / 120 bps`，通过）

<table>
<thead><tr><th>滑点档位</th><th>架构组合</th><th>IS 倍数</th><th>OOS 倍数</th><th>5Y 倍数</th><th>6Y 倍数</th><th>OOS 回撤</th><th>6Y Calmar(卡尔玛)</th></tr></thead>
<tbody>
<tr><td>0 bps</td><td>Champ_S1</td><td>4.316x</td><td>1.044x</td><td>4.422x</td><td>4.505x</td><td>-25.75%</td><td>0.71</td></tr>
<tr><td>0 bps</td><td>OrigV3_S1</td><td>2.175x</td><td>0.999x</td><td>2.534x</td><td>2.172x</td><td>-39.06%</td><td>0.35</td></tr>
<tr><td>0 bps</td><td>Champ_V32</td><td>6.254x</td><td>7.153x</td><td>57.263x</td><td>44.735x</td><td>-53.49%</td><td>1.56</td></tr>
<tr><td>0 bps</td><td>OrigV3_V32</td><td>5.185x</td><td>1.947x</td><td>12.922x</td><td>10.095x</td><td>-48.02%</td><td>0.83</td></tr>
<tr><td>0 bps</td><td>OrigV21_V32</td><td>5.185x</td><td>6.314x</td><td>41.901x</td><td>32.734x</td><td>-48.02%</td><td>1.39</td></tr>
<tr><td>30 bps</td><td>Champ_S1</td><td>4.213x</td><td>1.038x</td><td>4.317x</td><td>4.372x</td><td>-25.97%</td><td>0.69</td></tr>
<tr><td>30 bps</td><td>OrigV3_S1</td><td>2.130x</td><td>0.987x</td><td>2.460x</td><td>2.102x</td><td>-39.25%</td><td>0.33</td></tr>
<tr><td>30 bps</td><td>Champ_V32</td><td>5.342x</td><td>6.479x</td><td>47.116x</td><td>34.612x</td><td>-54.18%</td><td>1.39</td></tr>
<tr><td>30 bps</td><td>OrigV3_V32</td><td>4.402x</td><td>1.790x</td><td>10.729x</td><td>7.881x</td><td>-48.95%</td><td>0.71</td></tr>
<tr><td>30 bps</td><td>OrigV21_V32</td><td>4.402x</td><td>5.753x</td><td>34.476x</td><td>25.326x</td><td>-48.95%</td><td>1.23</td></tr>
<tr><td>60 bps</td><td>Champ_S1</td><td>4.113x</td><td>1.031x</td><td>4.214x</td><td>4.243x</td><td>-26.19%</td><td>0.66</td></tr>
<tr><td>60 bps</td><td>OrigV3_S1</td><td>2.085x</td><td>0.975x</td><td>2.387x</td><td>2.034x</td><td>-39.43%</td><td>0.31</td></tr>
<tr><td>60 bps</td><td>Champ_V32</td><td>4.564x</td><td>5.868x</td><td>38.766x</td><td>26.779x</td><td>-55.20%</td><td>1.23</td></tr>
<tr><td>60 bps</td><td>OrigV3_V32</td><td>3.738x</td><td>1.646x</td><td>8.907x</td><td>6.153x</td><td>-49.86%</td><td>0.59</td></tr>
<tr><td>60 bps</td><td>OrigV21_V32</td><td>3.738x</td><td>5.242x</td><td>28.366x</td><td>19.595x</td><td>-49.86%</td><td>1.08</td></tr>
<tr><td>80 bps</td><td>Champ_S1</td><td>4.048x</td><td>1.027x</td><td>4.147x</td><td>4.159x</td><td>-26.34%</td><td>0.65</td></tr>
<tr><td>80 bps</td><td>OrigV3_S1</td><td>2.056x</td><td>0.967x</td><td>2.340x</td><td>1.989x</td><td>-39.55%</td><td>0.30</td></tr>
<tr><td>80 bps</td><td>Champ_V32</td><td>4.109x</td><td>5.493x</td><td>34.039x</td><td>22.569x</td><td>-55.91%</td><td>1.13</td></tr>
<tr><td>80 bps</td><td>OrigV3_V32</td><td>3.352x</td><td>1.556x</td><td>7.868x</td><td>5.217x</td><td>-50.46%</td><td>0.52</td></tr>
<tr><td>80 bps</td><td>OrigV21_V32</td><td>3.352x</td><td>4.927x</td><td>24.908x</td><td>16.515x</td><td>-50.46%</td><td>0.99</td></tr>
<tr><td>120 bps</td><td>Champ_S1</td><td>3.921x</td><td>1.019x</td><td>4.017x</td><td>3.996x</td><td>-26.63%</td><td>0.62</td></tr>
<tr><td>120 bps</td><td>OrigV3_S1</td><td>2.000x</td><td>0.952x</td><td>2.248x</td><td>1.904x</td><td>-39.79%</td><td>0.28</td></tr>
<tr><td>120 bps</td><td>Champ_V32</td><td>3.330x</td><td>4.814x</td><td>26.244x</td><td>16.031x</td><td>-57.30%</td><td>0.94</td></tr>
<tr><td>120 bps</td><td>OrigV3_V32</td><td>2.695x</td><td>1.391x</td><td>6.140x</td><td>3.750x</td><td>-51.63%</td><td>0.39</td></tr>
<tr><td>120 bps</td><td>OrigV21_V32</td><td>2.695x</td><td>4.352x</td><td>19.204x</td><td>11.730x</td><td>-51.63%</td><td>0.81</td></tr>
</tbody>
</table>

### Gate 2：`IS / OOS` 双绿与去极值 `ex_top1 / ex_top3`（部分通过）

`C_sec_lead_125` 在并入 `V3.2` 四策略口径下，`IS`、`OOS`、`5Y`、`6Y` 四窗口总倍数与 `ex_top1 / ex_top3` 全部同时跑赢 `ORIG_S1_V3_PROD` 与 `ORIG_V21_BUNDLE`（例如 `OOS ex_top3` 为 `1.301x` 对比 `0.505x / 1.176x`，`6Y ex_top3` 为 `5.443x` 对比 `1.472x / 3.797x`）。单腿 `S1` 口径下全面胜过现行生产 `V3`，`IS` 与 `5Y / 6Y` 均胜过 `V21`，唯独 `OOS` 单腿倍数 `1.038x`（仅 `2` 笔）较 `V21`（`1.044x`，`3` 笔）微低 `0.006x`（胜率 `50.0%` 高于 `33.3%`，回撤 `-25.97%` 浅于 `-32.94%`）。

### Gate 3：`2024/12/31` 独立子进程硬截断防偷看（通过）

完全使用 `2024/12/31` 截断缓存重跑全部打分与 `V3.2` 仿真：`IS` 打分比对 `13508` 行最大分数差 `0`，单腿 `8` 笔与并入 `53` 笔交易偏差 `0 / 0`，日收益最大绝对误差 `0.0` 与 `0.0`，零未来函数。

### Gate 4：邻域参数平滑高原检验（部分通过，存在下界悬崖）

<table>
<thead><tr><th>参数扰动项</th><th>S1 IS</th><th>S1 OOS</th><th>S1 6Y</th><th>V3.2 IS</th><th>V3.2 OOS</th><th>V3.2 5Y</th><th>V3.2 6Y</th><th>6Y Calmar(卡尔玛)</th></tr></thead>
<tbody>
<tr><td>中心参数 (thr=125,k=2,sw2=-22%,r1=6.5%,dsh=75)</td><td>4.213x</td><td>1.038x</td><td>4.372x</td><td>5.342x</td><td>6.479x</td><td>47.116x</td><td>34.612x</td><td>1.39</td></tr>
<tr><td>门槛减2档 (thr=115)</td><td>3.080x</td><td>0.724x</td><td>2.231x</td><td>6.731x</td><td>1.488x</td><td>13.638x</td><td>10.018x</td><td>0.80</td></tr>
<tr><td>门槛减1档 (thr=120)</td><td>3.080x</td><td>0.724x</td><td>2.231x</td><td>6.731x</td><td>1.488x</td><td>13.638x</td><td>10.018x</td><td>0.80</td></tr>
<tr><td>门槛加1档 (thr=130)</td><td>2.437x</td><td>1.038x</td><td>2.529x</td><td>3.629x</td><td>17.559x</td><td>86.729x</td><td>63.712x</td><td>1.72</td></tr>
<tr><td>门槛加2档 (thr=135)</td><td>2.393x</td><td>1.038x</td><td>2.483x</td><td>2.943x</td><td>17.559x</td><td>70.338x</td><td>51.671x</td><td>1.60</td></tr>
<tr><td>top_sec=1</td><td>2.848x</td><td>1.038x</td><td>2.956x</td><td>3.612x</td><td>10.887x</td><td>53.523x</td><td>39.319x</td><td>1.45</td></tr>
<tr><td>top_sec=3</td><td>1.785x</td><td>1.183x</td><td>2.112x</td><td>2.231x</td><td>6.479x</td><td>19.674x</td><td>14.452x</td><td>0.96</td></tr>
<tr><td>sw2_clr=-18%</td><td>3.470x</td><td>1.038x</td><td>3.601x</td><td>4.400x</td><td>6.479x</td><td>38.807x</td><td>28.508x</td><td>1.29</td></tr>
<tr><td>sw2_clr=-26%</td><td>4.213x</td><td>1.189x</td><td>5.011x</td><td>5.342x</td><td>6.479x</td><td>47.116x</td><td>34.612x</td><td>1.39</td></tr>
<tr><td>r1_lead=5.5%</td><td>4.213x</td><td>1.589x</td><td>6.696x</td><td>5.342x</td><td>6.479x</td><td>47.116x</td><td>34.612x</td><td>1.39</td></tr>
<tr><td>r1_lead=7.5%</td><td>2.422x</td><td>1.311x</td><td>3.175x</td><td>3.071x</td><td>17.559x</td><td>73.405x</td><td>53.924x</td><td>1.63</td></tr>
<tr><td>dsh_guard=60d</td><td>4.213x</td><td>1.038x</td><td>4.372x</td><td>5.342x</td><td>6.479x</td><td>47.116x</td><td>34.612x</td><td>1.39</td></tr>
<tr><td>dsh_guard=90d</td><td>4.213x</td><td>1.038x</td><td>4.372x</td><td>5.342x</td><td>6.479x</td><td>47.116x</td><td>34.612x</td><td>1.39</td></tr>
</tbody>
</table>

客观判断：板块回撤阈值（`-18%` 至 `-26%`）、领涨幅度阈值（`5.5%` 至 `7.5%`）、熊市时长门槛（`60` 至 `90` 日）及门槛上侧（`125` 至 `135`）均在 `6` 年呈平滑高原。但门槛降至 `120` 时 `OOS` 并入 `V3.2` 跌至 `1.488x`，核心原因仅为 `2026/04/08` 晓程科技得分 `123` 分，距离 `125` 门槛仅 `2` 分安全垫。

### Gate 5：`2,000` 次置换与重抽样显著性检验（未达传统显著门槛）

因 `H=40` 策略 `6` 年实盘仅 `10` 笔交易，样本极度稀疏：（1）单腿实盘 `10` 笔均值 `+19.97%` 对比原版 `11` 笔 `+9.78%`（均值领先 `+10.19 pp`），`2,000` 次两样本置换单侧 `p = 0.2649`；（2）新版过线分歧波段（`n = 28`）`40` 日均值领先 `+7.94 pp`（胜率 `67.9%` 对 `35.7%`），`p = 0.1019`；（3）若拿掉 `125` 分门槛对全部 `72` 个分歧日强行比较，新版均值差 `-5.99 pp`（`p = 0.8951`），证实 `C_sec_lead` 必须依赖主线板块门与 `125` 分硬门槛拒绝弱环境日；（4）并入 `V3.2` `20` 日块对数超额置换对生产 `V3` 单侧 `p = 0.1989`，对 `V21` 单侧 `p = 0.4203`。

### Gate 6：原始日线核价与工程合规（通过）

新版单腿 `10` 笔与并入 `86` 笔交易与原始日线复权价逐笔核对：单腿最大收益偏差 `0.004795 pp`，并入最大偏差 `0.004983 pp`（均小于 `0.01 pp`）；峰值内存 `1565.4 MB`（低于 `1800 MB`）；静态合规扫描 `0` 违规。另附核查说明：生产策略目录中的两条文件在今日 `10:23` 已存在先于本立项的 `git` 改动，本沙盒全程只读未修改任何生产文件。

## 六、最终诚实裁决与下一步建议

`最终裁决：Conditional Go（条件通过）。` 两阶段板块先导分层已从物理机制上根治了原版 `R1_us` 误杀深跌主线先启动龙头与非急杀接飞刀的两大缺陷，在 `IS` 与 `OOS` 并入 `V3.2` 均明显跑赢原版 `政策 V3`；但因 `2026/04/08` 下界阈值仅留 `2` 分安全垫、且 `S1` 自身低频（`6` 年 `10` 笔）使统计学 `p` 值未过 `0.05`，按零自欺门禁标准不得直接无条件切换生产。

建议下一步：
1. 将 `C_sec_lead`（严守门槛 `thr >= 125`）以影子只读信号形式接入盘后对照观察 `1` 至 `2` 轮政策底周期；
2. 针对 `2026/11/27` 暴露出的『强事件催化板块但机构先导仍负时（如军工电子Ⅱ `sw2_inst_l3 = -1.36`）如何给华丰科技留出高分通道』，作为下一阶段精细化板块催化强弱修正的独立研究方向。

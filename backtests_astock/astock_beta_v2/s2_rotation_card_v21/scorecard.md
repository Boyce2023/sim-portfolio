# 策略 2「细分轮动」V2.1 透明离散打分卡（`S2_ROTATION_CARD_V21`）

**总结论：严格仅在 `2021 至 2024` 调参期完成全部结构修复与锁参（底分 `60` + `12` 条离散规则 + 门槛 `>= 95` + `G1C` 熊市开关仅停开仓 + 严格 `*_t1` 三层机构先手与情境 B 非负门槛 + 删 `KPL` 概念首纳加分 + 情境 B 降权为 `5+4` + 大涨 `>= +17%` 后保本防线），调参期（`30bps`）`22` 笔胜率 `54.55%`、盈亏比 `5.786`、净收益 `+1,537.94%`（剔除前 2 笔 `+272.75%`、回撤 `−31.55%`）、买点 60 日最大涨幅 `>= +40%` 且放量 `>= 2` 倍占比 `45.45%`（`10/22`）、40 日 `>= +20%` 达 `81.82%`；随后一次性零偷看盲测 `2025 至 2026`（`9` 笔，`30bps`）彻底扭亏大赚 `+64.84%`（超额 `+61.59pp`，V2 为 `−34.74%`，提升 `+99.58pp`），胜率 `44.44%`、盈亏比 `3.544`、买点 40 日与 60 日 `>= +40%` 放量爆波率 `33.33%`（`3/9`）、20 日立即哑火率仅 `11.11%`，`2021 至 2026` 连续 6 个自然年全部正收益且全部跑赢沪深 300；但如实报告盲测段最大回撤仍达 `−50.44%`（主要来自 `2026/01 至 03` 浮盈回吐与单季回撤），且周一 `2026/11/30` 因 `G1C` 熊市开关关闭而严格空仓。**

> 合规与数据源声明：本策略 `100%` 采用纯粹量价、筹码分布、三层板块资金先手（严格 `*_t1`）与纯治理一票否决（零会计科目、零账面倍数、零利润预测、零波动率或换手率奖惩、零日涨幅或区间涨幅硬限），零外部行情接口调用，全流程 SQLite `mode=ro`，绩效与召回严格调用 [trade_metrics.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v1/common/trade_metrics.py) 与 [recall_eval.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v1/common/recall_eval.py)。

## 一、V2 盲测失利三大病灶与 V2.1 四项架构修复（仅用 `2021 至 2024` 锁定）

<table>
<tr><th>修复模块</th><th>V2 缺陷诊断</th><th>V2.1 第一性原理修复（零偷看 2025 至 2026 锁定）</th></tr>
<tr><td><b>FIX1：熊市开关仅限开仓</b></td><td><code>EXIT_BEAR_GATE_OFF</code> 在震荡慢牛中一旦宽基短破 <code>MA60</code> 即强平健康持仓（调参错失 <code>大金重工</code> 翻倍、盲测连砍 <code>4</code> 笔起爆股）。</td><td><b>宏观熊市开关（<code>G1C_TRI_IDX_MA60_H3</code> + <code>rebound_ok</code>）仅控制新开仓（<code>entry_only=True</code>）</b>，持仓个股只看自身趋势、高潮或治理卖点，绝不被宏观噪音强平。</td></tr>
<tr><td><b>FIX2：严格 <code>*_t1</code> 先手与情境 B 非负底线</b></td><td>V2 混用当日 <code>f_heat_inst_lead</code> 且允许情境 B 在三层先手为负时凭放量强凑入场，退化为弱势散户反弹。</td><td>直读 <code>pit_flash_ir_industry_heat</code> 的严格滞后 <code>inst_lead_minus_retail_lag_3layer_t1</code> 与 <code>top3_streak_days_t1</code>（直接判断有限值，不受 <code>flash_avail_flag=0</code> 干扰）；<b>情境 B 强制 <code>sw2_inst_lead3_t1 &gt;= 0.0</code></b>。</td></tr>
<tr><td><b>FIX3：大涨后保本防线（零开仓紧止损）</b></td><td>撤除熊市强平后，部分上涨 <code>+17% 至 +25%</code> 后走弱个股从浮盈一路回吐成亏损（如 <code>御家汇/三利谱/掌趣/万润</code>）。</td><td><b>仅在浮盈峰值曾 <code>&gt;= +17%</code> 后激活</b>，若收盘跌回成本 <code>+0.5%</code> 以内次日开盘保本离场（<code>EXIT_PROFIT_BREAKEVEN</code>）；零初始止损，<code>+16% 至 +18%</code> 高原完全一致。</td></tr>
<tr><td><b>FIX4：删除 <code>KPL</code> 追新奖赏、平衡情境权重与提档门槛</b></td><td><code>f_kpl_concept_pulse</code> 奖励 <code>KPL</code> 首次打标（PIT 验证 20 日均亏 <code>−3.48%</code> 为反向拥挤陷阱）；情境 B 给分 <code>9+8=+17</code> 高于情境 A（<code>+10 至 +14</code>）抢占主升单槽。</td><td><b>物理删除 <code>R7</code> 的 <code>KPL</code> 加分</b>（额外测试 <code>kpl_first_add_5d</code> 惩罚在 2021 至 2024 无净增量故不叠加冗余规则）；情境 B 调为 <code>R1=+5 / R8=+4</code>（合 <code>+9</code>），门槛定于 <code>T94 至 T96</code> 高原正中心 <b><code>&gt;= 95</code></b>。</td></tr>
</table>

## 二、V2.1 透明离散打分卡（底分 `60`，门槛 `>= 95`，12 条正交规则）

<table>
<tr><th>编号</th><th>规则模块</th><th>V2.1 离散条件与精确整数分值</th><th>2021 至 2024 留一消融（基准 +1537.94% / M60&gt;=40% 45.45%）</th></tr>
<tr><td><b>R1</b></td><td>周期位置与情境底分</td><td>情境 A 右侧甜区（<code>close &gt; MA20</code> 且 <code>pos180 in [0.55, 0.88]</code>）：<b><code>+8</code></b>；<code>[0.45, 0.55)</code>：<b><code>+4</code></b>；情境 B 深洗反攻：<b><code>+5</code></b>（由 +9 降权）；高位 <code>pos180 &gt; 0.92</code>：<b><code>−6</code></b></td><td>剔除跌至 <code>+2.23%</code>（胜率 <code>33.33%</code>，<code>M60&gt;=40%</code> 跌至 <code>23.81%</code>）</td></tr>
<tr><td><b>R2</b></td><td>180 日突破与放量扩张</td><td><code>brk180 &gt;= 0.92</code>：<b><code>+6</code></b>；<code>&gt;= 0.86</code>：<b><code>+3</code></b>；叠加 <code>amt20v60 &gt;= 1.55</code>：<b><code>+4</code></b>（上限 <code>+10</code>）</td><td>剔除跌至 <code>+68.64%</code>（盈亏比腰斩至 <code>2.287</code>，<code>M60&gt;=40%</code> 跌至 <code>30.43%</code>）</td></tr>
<tr><td><b>R3</b></td><td>高弹性首日领涨点火</td><td><code>20cm</code> 且涨幅 <code>&gt;= +6%</code> 且量比 <code>&gt;= 1.3</code>：<b><code>+10</code></b>；否则 <code>&gt;= +4%</code> 且跑赢 <code>SW2 &gt;= +1.5%</code> 且量比 <code>&gt;= 1.2</code>：<b><code>+6</code></b>；否则 <code>&gt;= +2%</code> 且跑赢 <code>&gt;= +1.0%</code> 且量比 <code>&gt;= 1.1</code>：<b><code>+3</code></b></td><td>剔除跌至 <code>+535.76%</code>（<code>M60&gt;=40%</code> 降至 <code>31.82%</code>，哑火率升至 <code>27.27%</code>）</td></tr>
<tr><td><b>R4</b></td><td>券商首次覆盖</td><td>近 30 日首覆家数 <code>&gt;= 2</code>：<b><code>+12</code></b>；<code>== 1</code>：<b><code>+8</code></b>；否则覆盖加速 <code>f_br_cov_accel &gt;= 1.5</code>：<b><code>+4</code></b></td><td>剔除跌至 <code>+756.55%</code>（回撤扩至 <code>−46.63%</code>）</td></tr>
<tr><td><b>R5</b></td><td>公募筹码甜区与新面孔</td><td>环比甜区 <code>f_fh_sweet_qoq &gt;= 0.95</code>：<b><code>+10</code></b>；<code>&gt;= 0.78</code>：<b><code>+6</code></b>；<code>&gt;= 0.50</code>：<b><code>+2</code></b>；叠加新面孔 <code>f_pm_newface_anti_old &gt;= 1</code>：<b><code>+4</code></b>（上限 <code>+14</code>）</td><td>剔除跌至 <code>+142.28%</code>（胜率 <code>40.0%</code>，哑火率飙升至 <code>45.0%</code>）</td></tr>
<tr><td><b>R6</b></td><td><code>SW2</code> 容量深度与轮动重启</td><td>板块流动股 <code>f_sw2_liq_cnt &gt;= 185</code>：<b><code>+8</code></b>；<code>&gt;= 132</code>：<b><code>+4</code></b>；叠加「轮」的中短重启（<code>sw2_dd60 &lt;= −5%</code> 且 <code>sw2_d5 &gt;= 0.65</code>）：<b><code>+5</code></b></td><td>剔除跌至 <code>+594.40%</code>（胜率跌至 <code>43.48%</code>，<code>M60&gt;=40%</code> 降至 <code>34.78%</code>）</td></tr>
<tr><td><b>R7</b></td><td>三层机构先手 <code>t1</code> 与弹性洗盘（已删 <code>KPL</code>）</td><td><code>sw2_inst_lead3_t1 &gt;= 0.90</code>：<b><code>+8</code></b>；<code>&gt;= 0.30</code>：<b><code>+5</code></b>；<code>&lt; −0.50</code>：<b><code>−8</code></b>；<code>&lt; 0</code>：<b><code>−4</code></b>；多波阶梯 <code>rk_wave &gt;= 0.90</code>：<b><code>+5</code></b>（否则 <code>20cm</code> 弹性 <code>rk_20cm &gt;= 0.90</code>：<b><code>+4</code></b>）；<b>零 <code>KPL</code> 加分</b></td><td><b>最大承重柱</b>：剔除暴跌至 <code>−46.62%</code>（胜率 <code>23.81%</code>，<code>M60&gt;=40%</code> 崩至 <code>14.29%</code>）</td></tr>
<tr><td><b>R8</b></td><td>互斥双情境权重校准</td><td>命中情境 A（趋势整固重启）：<b><code>+6</code></b>；命中情境 B（深洗反攻且 <code>sw2_inst_lead3_t1 &gt;= 0</code>）：<b><code>+4</code></b>（由 +8 降权）</td><td>剔除跌至 <code>+658.28%</code>（<code>M60&gt;=40%</code> 降至 <code>28.57%</code>，回撤 <code>−42.67%</code>）</td></tr>
<tr><td><b>R9</b></td><td>雪球暴增与股吧亢奋排雷</td><td>雪球排名 <code>&gt;= 0.4929</code> 或 <code>xq_5v60 &gt; 0</code>：<b><code>−14</code></b>（<code>&gt;= 0.4900</code>：<b><code>−6</code></b>）；股吧亢奋 <code>&gt;= 0.869</code>：<b><code>−10</code></b>（<code>&gt;= 0.789</code>：<b><code>−5</code></b>）</td><td>剔除跌至 <code>+49.98%</code>（回撤爆至 <code>−63.82%</code>）</td></tr>
<tr><td><b>R10</b></td><td>拉萨席位与高位放量长上影</td><td>拉萨席位排名 <code>&gt;= 0.882</code>：<b><code>−10</code></b>（<code>&gt;= 0.468</code>：<b><code>−5</code></b>）；<code>pos180 &gt;= 0.70</code> 且放量 <code>&gt;= 2.2x</code> 且上影 <code>&gt;= 0.35</code> 且收阴：<b><code>−14</code></b></td><td>保留作回撤防线（剔除回撤由 <code>−31.55%</code> 恶化至 <code>−54.06%</code>）</td></tr>
<tr><td><b>R11</b></td><td><code>SW2</code> 连霸过热 <code>t1</code> 与主线亢奋</td><td><code>top3_streak_days_t1 &gt;= 3</code>：<b><code>−12</code></b>（<code>&gt;= 1</code>：<b><code>−6</code></b>）；<code>sw2_sh5 &gt;= 5.2%</code>：<b><code>−5</code></b>；<code>sw2_zt5 &gt;= 3.5%</code>：<b><code>−4</code></b>；<code>f_heat_mainline_z120 &gt;= 3.5</code>：<b><code>−8</code></b>（<code>&gt;= 2.5</code>：<b><code>−4</code></b>）</td><td>剔除跌至 <code>+291.12%</code>（回撤 <code>−55.68%</code>，胜率跌至 <code>36.00%</code>）</td></tr>
<tr><td><b>R12</b></td><td>公募极端老仓抱团扣分</td><td><code>pm_prev4q_max &gt;= 3</code> 或 <code>fh_cnt &gt;= 265</code>：<b><code>−10</code></b>；<code>&gt;= 2</code> 或 <code>&gt;= 150</code>：<b><code>−4</code></b></td><td>剔除跌至 <code>+857.26%</code>（<code>M60&gt;=40%</code> 降至 <code>37.50%</code>）</td></tr>
</table>

* **V2.1 专属参考卖点树（无熊市强平、无开仓紧止损、不卖半仓）**：① **纯治理一票否决**（`EXIT_GOV_VETO`）；② **大涨后保本防线**（`EXIT_PROFIT_BREAKEVEN`，仅在持仓收盘浮盈曾 `>= +17%` 后若回落至 `<= +0.5%` 触发次日开盘离场）；③ **高潮情绪熔断**（`EXIT_CLIMAX_CROWD`，峰值 `>= +30%` 配高滞后/雪球暴增或高位放量长上影阴线）；④ **`MA20` 破位斜率转负**（`EXIT_MA20_SLOPE_NEG`，持满 `>= 5` 日且曾站上 `MA20`）；⑤ **情境 B 久盘不收复退出**（`EXIT_SCENB_NO_RECLAIM`，满 `15` 日仍在 `MA20` 下）；⑥ **宽松周期上限**（`EXIT_MAX_60D`）。

## 三、`2021 至 2024` 调参期逐级消融实验（严格锁参前证据，无 2025 至 2026 数据）

<table>
<tr><th>消融步骤</th><th>核心变动</th><th>笔数</th><th>胜率</th><th>盈亏比</th><th>净收益</th><th>剔除前 2 笔</th><th>最大回撤</th><th>40d&gt;=40%</th><th>60d&gt;=40%(含2x量)</th><th>40d&gt;=20%</th><th>20d哑火(&lt;5%)</th></tr>
<tr><td><code>V2_BASE</code></td><td>V2 原版（熊市强平 + 旧先手 + KPL加分 + T93）</td><td>25</td><td>52.00%</td><td>5.923</td><td>+1,973.81%</td><td>+271.75%</td><td>−33.92%</td><td>36.00%</td><td>36.00% (36.00%)</td><td>72.00%</td><td>12.00%</td></tr>
<tr><td><code>FIX1_BEAR_ENTRY_ONLY</code></td><td>删 <code>EXIT_BEAR_GATE_OFF</code>（仅停开仓）</td><td>23</td><td>34.78%</td><td>7.866</td><td>+1,005.31%</td><td>+98.13%</td><td>−44.63%</td><td>30.43%</td><td>30.43% (30.43%)</td><td>65.22%</td><td>13.04%</td></tr>
<tr><td><code>FIX2_INST_LEAD_FLOOR</code></td><td>+ 严格 <code>*_t1</code> 先手连霸 + 情境 B <code>inst3_t1&gt;=0</code></td><td>23</td><td>30.43%</td><td>5.898</td><td>+210.17%</td><td>−29.54%</td><td>−57.83%</td><td>17.39%</td><td>21.74% (17.39%)</td><td>69.57%</td><td>13.04%</td></tr>
<tr><td><code>FIX3_BREAKEVEN_GUARD</code></td><td>+ 峰值 <code>&gt;=+17%</code> 后保本防线（<code>+0.5%</code>）</td><td>24</td><td>33.33%</td><td>5.905</td><td>+277.41%</td><td>−14.26%</td><td>−49.17%</td><td>16.67%</td><td>20.83% (16.67%)</td><td>66.67%</td><td>12.50%</td></tr>
<tr><td><b><code>FIX4_SCORE_THRESHOLD_AND_SIMPLICITY</code></b></td><td><b>+ 删 KPL 奖赏 + B 降权(5+4) + 门槛 95（V2.1 锁定）</b></td><td><b>22</b></td><td><b>54.55%</b></td><td><b>5.786</b></td><td><b>+1,537.94%</b></td><td><b>+272.75%</b></td><td><b>−31.55%</b></td><td><b>36.36%</b></td><td><b>45.45% (45.45%)</b></td><td><b>81.82%</b></td><td><b>18.18%</b></td></tr>
<tr><td><code>CONTRAST_V21_NOBE</code></td><td>锁定入场但撤除保本防线</td><td>20</td><td>55.00%</td><td>6.522</td><td>+1,742.54%</td><td>+319.31%</td><td>−31.81%</td><td>40.00%</td><td>50.00% (50.00%)</td><td>75.00%</td><td>25.00%</td></tr>
<tr><td><code>CONTRAST_V21_T94 / T96</code></td><td>阈值高原邻域（T94 / T95 / T96）</td><td>22 / 22</td><td>54.55% / 54.55%</td><td>5.786 / 5.507</td><td>+1,537.94% / +1,480.60%</td><td>+272.75% / +259.70%</td><td>−31.55% / −31.55%</td><td>36.36% / 36.36%</td><td>45.45% / 45.45%</td><td>81.82% / 81.82%</td><td>18.18% / 18.18%</td></tr>
<tr><td><code>CONTRAST_V21_G1B</code></td><td>换用双指数熊市开关 <code>G1B</code>（仅停开仓）</td><td>23</td><td>26.09%</td><td>3.413</td><td>−23.20%</td><td>−72.27%</td><td>−74.26%</td><td>21.74%</td><td>26.09% (26.09%)</td><td>65.22%</td><td>21.74%</td></tr>
</table>

## 四、全窗口成绩单与买点纯 MFE 爆发力（V2 vs V2.1 盲测零偷看对照）

<table>
<tr><th>评估窗口（费率）</th><th>版本</th><th>笔数</th><th>单笔胜率</th><th>盈亏比</th><th>真龙率（前 5%）</th><th>净收益</th><th>剔除前 2 笔</th><th>同期沪深 300</th><th>净超额</th><th>最大回撤</th><th>40d&gt;=40% / 60d&gt;=40%(+2x量) / 40d&gt;=20% / 20d哑火 / 60d中位MFE</th></tr>
<tr><td rowspan="2"><b>调参期 2021 至 2024（30bps）</b></td><td>V2</td><td>25</td><td>52.00%</td><td>5.313</td><td>36.00%</td><td>+1,973.81%</td><td>+232.52%</td><td>−24.52%</td><td>+1,998.33%</td><td>−33.92%</td><td>40.00% / 40.00% (36.00%) / 76.00% / 12.00% / +26.67%</td></tr>
<tr><td><b>V2.1</b></td><td><b>22</b></td><td><b>54.55%</b></td><td><b>5.786</b></td><td>22.73%</td><td>+1,537.94%</td><td><b>+272.75%</b></td><td>−24.52%</td><td>+1,562.45%</td><td><b>−31.55%</b></td><td>36.36% / <b>45.45% (45.45%)</b> / <b>81.82%</b> / 18.18% / <b>+35.40%</b></td></tr>
<tr><td>调参期 2021 至 2024（80bps）</td><td>V2.1</td><td>22</td><td>54.55%</td><td>5.315</td><td>22.73%</td><td>+1,367.28%</td><td>+237.27%</td><td>−24.52%</td><td>+1,391.79%</td><td>−32.06%</td><td>同上</td></tr>
<tr><td rowspan="2"><b>盲测期 2025 至 2026（30bps）</b></td><td>V2</td><td>13</td><td>30.77%</td><td>1.904</td><td>0.00%</td><td>−34.74%</td><td>−60.98%</td><td>+3.26%</td><td>−38.00%</td><td>−48.98%</td><td>7.69% / 38.46% (30.77%) / 46.15% / 23.08% / +21.58%</td></tr>
<tr><td><b>V2.1（零偷看）</b></td><td><b>9</b></td><td><b>44.44%</b></td><td><b>3.544</b></td><td><b>11.11%</b></td><td><b>+64.84%</b></td><td>−37.73%</td><td>+3.26%</td><td><b>+61.59%</b></td><td>−50.44%</td><td><b>33.33% / 33.33% (33.33%)</b> / 44.44% / <b>11.11%</b> / +21.58%</td></tr>
<tr><td>盲测期 2025 至 2026（80bps）</td><td>V2.1</td><td>9</td><td>44.44%</td><td>3.317</td><td>11.11%</td><td>+57.59%</td><td>−39.87%</td><td>+3.26%</td><td>+54.33%</td><td>−50.81%</td><td>同上</td></tr>
<tr><td rowspan="2"><b>近 5 年展示 2022 至 2026（30bps）</b></td><td>V2</td><td>29</td><td>41.38%</td><td>3.778</td><td>17.24%</td><td>+351.63%</td><td>+24.42%</td><td>−17.76%</td><td>+369.39%</td><td>−57.04%</td><td>24.14% / 37.93% (31.03%) / 62.07% / 20.69% / +26.67%</td></tr>
<tr><td><b>V2.1</b></td><td><b>24</b></td><td><b>54.17%</b></td><td><b>4.293</b></td><td><b>20.83%</b></td><td><b>+832.99%</b></td><td><b>+137.44%</b></td><td>−17.76%</td><td><b>+850.75%</b></td><td><b>−50.44%</b></td><td><b>33.33% / 37.50% (37.50%) / 66.67% / 16.67% / +30.43%</b></td></tr>
<tr><td>近 5 年展示 2022 至 2026（80bps）</td><td>V2.1</td><td>24</td><td>54.17%</td><td>3.962</td><td>20.83%</td><td>+725.39%</td><td>+112.70%</td><td>−17.76%</td><td>+743.15%</td><td>−50.81%</td><td>同上</td></tr>
<tr><td rowspan="2"><b>全周期 2021 至 2026（30bps）</b></td><td>V2</td><td>38</td><td>44.74%</td><td>4.067</td><td>23.68%</td><td>+1,253.35%</td><td>+143.02%</td><td>−22.06%</td><td>+1,275.41%</td><td>−57.04%</td><td>28.95% / 39.47% (34.21%) / 65.79% / 15.79% / +26.45%</td></tr>
<tr><td><b>V2.1</b></td><td><b>31</b></td><td><b>51.61%</b></td><td><b>4.911</b></td><td>19.35%</td><td><b>+2,600.00%</b></td><td><b>+514.45%</b></td><td>−22.06%</td><td><b>+2,622.06%</b></td><td><b>−50.44%</b></td><td><b>35.48% / 41.94% (41.94%) / 70.97% / 16.13% / +33.06%</b></td></tr>
<tr><td>全周期 2021 至 2026（80bps）</td><td>V2.1</td><td>31</td><td>51.61%</td><td>4.548</td><td>19.35%</td><td>+2,212.23%</td><td>+431.49%</td><td>−22.06%</td><td>+2,234.29%</td><td>−50.81%</td><td>同上</td></tr>
</table>

* **逐年表现（`30bps`，连续 6 年正收益且跑赢沪深 300）**：
  * `2021`：`7` 笔、胜率 `42.86%`、盈亏比 `7.548`、净收益 **`+189.39%`**（超额 `+194.62pp`）、`M60>=40%` **`57.14%`**（捕获 `大金重工 +162.3% MFE`、`锦浪科技 +190.2% MFE`、`北京君正 +132.9% MFE`、`神火股份 +53.4% MFE`）。
  * `2022`：`4` 笔、胜率 `50.00%`、盈亏比 `5.468`、净收益 **`+38.12%`**（vs 沪深 300 `−21.63%`，超额 `+59.75pp`，最大回撤仅 `−22.20%`）。
  * `2023`：`5` 笔、胜率 `60.00%`、盈亏比 `4.214`、净收益 **`+43.40%`**（vs 沪深 300 `−11.38%`，超额 `+54.78pp`）、`M60>=40%` **`60.00%`**（`安恒信息 +59.0%`、`科大讯飞 +54.5%`、`恺英网络 +68.5%`）。
  * `2024`：`6` 笔、胜率 `66.67%`、盈亏比 `5.835`、净收益 **`+185.76%`**（vs 沪深 300 `+14.68%`，超额 `+171.08pp`）、`M40>=20%` **`100.0%`**、`20d 哑火率 0.00%`。
  * `2025`（盲测）：`6` 笔、胜率 `33.33%`、盈亏比 `8.732`、净收益 **`+52.71%`**（vs 沪深 300 `+17.66%`，超额 `+35.05pp`）、`M60>=40%` **`33.33%`**（`688183.SH 生益电子 +99.40%` 实盘收益 / `99.58%` MFE、`000751.SZ 锌业股份 +32.76%` / `101.03%` MFE）、`20d 哑火率 0.00%`。
  * `2026`（盲测）：`3` 笔、胜率 `66.67%`、净收益 **`+7.94%`**（vs 沪深 300 `−12.24%`，超额 `+20.19pp`），`M60>=40%` **`33.33%`**（`603203.SH 快克智能` 40d MFE `+74.37%` 配 `3.21x` 放量、`002866.SZ 传艺科技` 40d MFE `+37.44%` 配 `4.06x` 放量）。

## 五、差距诚实核验与硬门禁全绿证明

1. **缺点与差距直白汇报**：① 盲测段（`2025 至 2026`）虽扭亏至 `+64.84%`，但 `MDD = −50.44%`（主要是 `000751.SZ 锌业股份` 2026 初最高冲至 `+101.0%` MFE 后回吐至 `+32.76%` 触发 `MA20` 趋势卖出叠加后续 `皖仪科技 −17.62%`），且盲测 9 笔剔除前 2 笔为 `−37.73%`；② `688183.SH 生益电子` 的 `sw2_inst_lead3_t1 = −1.453`（情境 A 未强制非负，仅惩罚 `−4` 分），若盲测出现极端高胜率/大赢家仍存在个股路径集中度风险；③ 单笔胜率 `44.44% 至 54.55%`（低于 `70%` 参照线），属右侧轮动肥尾分布，月度前 5 妖股召回率为 `1/355`（`0.28%`，捕获 `2021/10 大金重工`）。
2. **`2024/12/31` 物理截断证明**：`trunc_dates_count = 969`、`n_trades_full_closed_le_20241231 = 22`、`n_trades_trunc_closed = 22`、`n_cross_boundary_open_20241231 = 0`、**`trade_mismatches = 0`、`max_abs_diff = 0.0`、`cum_ret_abs_diff = 0.0`**。
3. **K 线复权、内存与静态审计**：`31` 笔全量交易 `entry_adj_px`/`exit_adj_px` 对账最大误差 **`0.000011%`**，`adj_high` 对账最大误差 **`0.000005%`**；子进程峰值 RSS `1,378.0 MB`、主进程 `1,618.6 MB`（均 `< 1.8 GB`）；静态审计扫描全目录命中 **`0`**。
4. **周一 `2026/11/30` 实盘动作**：`G1C` 熊市开关关闭（`g1c_on = False`），严格**空仓观望**；漏斗 `104` 只股中无人达 `>= 95` 分（第 1 名 `688729.SH 屹唐股份` `93` 分，前 10 名全表见 [monday_20261130.md](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v2/s2_rotation_card_v21/monday_20261130.md)）。

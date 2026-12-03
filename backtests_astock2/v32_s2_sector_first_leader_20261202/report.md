# V3.2 轮动 V3（S2）板块先选两阶段与本地 PIT（点时点）题材双轨升级审计报告

## 核心结论

`裁决：No Go（不升级替换现行生产 轮动 V3 S2_ROT1；保留现行原版并入 V3.3 最优）。`

严格执行 `IS (2021/01 至 2024/12)` 校准与 `OOS（样本外，2025/01 至 2026/11）` 一次性盲测后，所有五类板块先选与题材双轨架构（申万 A/B/C/D 家族及本地开盘啦 `PIT（点时点）` 题材 E 家族）均未能在主口径 `Mode B` 上实现 `IS` 与 `OOS（样本外）` 稳定双赢。在 `IS` 上凭借简洁 3 杠杆（`+8` 双热共振、`-12` 双冷剔除、`+3` 板块放量、`tie_sec` 排序）锁定为主冠军的 `E2_dual_soft_95`，单腿 `Mode B` 从原版 `3.433x` 翻倍至 `8.064x`（`2021/2022/2023/2024` 连续四年正收益），但盲测 `OOS（样本外）` 跌至 `2.170x`（回撤 `-66.77%`），明显跑输现行生产 `S2_ORIG` 的 `3.977x`（回撤 `-58.84%`）；并入原版 `V3.2` 四策略 `OOS（样本外）` 也由 `5.753x` 降至 `3.245x`（`ProdS1` 基准下由 `1.790x` 降至 `0.794x`），并入新版 `V3.3 (C_sec_lead_125)` `OOS（样本外）` 由 `6.479x` 降至 `3.778x`。

**核心发现在于揭示了两项关键物理边界：** 第一，`轮动 V3` 在 `2025/01 至 2026/11` 出现横截面机制反转。`IS` 期双热共振池（申万 `Top 15` 叠加开盘啦 `5` 日 `Top 8`）`10` 日均赚 `+1.15%`，到 `OOS（样本外）` 反转为全池最差的 `-0.87%`；而申万 `16 至 30` 名二线蓄势板块与非 `KPL` 热门早轮动股分别大赚 `+3.59%` 与 `+2.22%`。第二，`E2_dual_soft_95` 在 `Mode A（波段峰值移动止盈）` 下其实全面跑赢原版（单腿 `OOS` 为 `2,252.6x` 对 `1,461.1x`，`V3.2` 为 `3,943.0x` 对 `3,609.1x`，`V3.3` 为 `3,215.3x` 对 `2,944.4x`），但因双热题材股冲高回落快（`10` 日 `MFE` 高达 `17.44%`，第 `10` 日开盘净收 `-0.87%`），固定 `10` 日持有的 `Mode B` 反而吃尽回吐。保留现行 `S2_ROT1` 不动并入 `V3.3 (C_sec_lead_125)` 即可直接取得 `IS 5.342x / OOS 6.479x / 5Y 47.116x / 6Y 34.612x`。

## 一、IS (2021 至 2024) 物理结构与机制消融

在 `IS` 截断集（`2021/01/04 至 2024/12/30`，共 `416` 个活跃日、`500,918` 条合格底池）上，`PASS_91` 池（`2,016` 条，`363` 日）呈现明显的「冷门孤票拖累、双热共振领跑」特征：`sw2_rk_el <= 15` 板块 `10` 日均赚 `+0.55%`（胜率 `43.3%`），`sw2_rk_el > 30` 冷门股均亏 `-1.31%`；叠加本地开盘啦 `PIT（点时点）` 题材后，`sw2_rk_el <= 15` 且 `kpl_best_5d_rk <= 8` 双热共振档跃升至 `+1.15%`（`MFE10 = 17.42%`），而单靠 `SW2`（`-1.21%`）、单靠 `KPL`（`-0.60%`）或双冷（`-0.78%`）全为负收益。同时，现行 `S2_ORIG` 在 `IS` 的 `49` 笔实盘交易中，`sw2_rk_el > 30` 的 `14` 笔均亏 `-0.47%`（如兔宝宝 `-23.02%`、天泽信息 `-19.60%`），看似强烈支持引入板块过滤。

进一步的 `IS` 机制 `ablation（消融）`（下表）揭示了一个重要警告：在 `E3_dual_rot` 中，单独叠加个股龙头打分 `ldr_boost`（`ABL_stock_ldr_only_95`）单腿反而崩至 `0.663x`（回撤 `-70.30%`）；纯做板块门控不加协同打分（`ABL_E3_pure_gate_89`）仅 `0.571x`；纯 `KPL` 两阶段不约束申万（`E1_kpl_top8_103`）更跌至 `0.729x`（回撤 `-72.35%`）。只有当「申万宽主线或新轮动」与「开盘啦 `KPL` 题材」形成双轨约束时（`E2_dual_soft_95` 与 `E3_dual_rot_101`），`IS` 才涌现出超越 `S2_ORIG` 的收益与平滑平台。

### 表 1：`IS` 核心机制 `ablation（消融）` 对照（`Mode B`，`30 bps`）

<table>
<thead><tr><th>消融组</th><th>IS 单腿倍数</th><th>IS 单腿回撤</th><th>IS V3.2 倍数</th><th>IS V3.3 倍数</th><th>IS 年化拆分</th></tr></thead>
<tbody>
<tr><td>S2_ORIG</td><td>3.433x</td><td>-57.09%</td><td>4.402x</td><td>5.342x</td><td>21:0.97x(20) 22:1.11x(9) 23:1.26x(8) 24:2.52x(12)</td></tr>
<tr><td>E2_dual_soft_95</td><td>8.064x</td><td>-58.19%</td><td>5.334x</td><td>14.210x</td><td>21:2.25x(20) 22:1.28x(10) 23:1.91x(8) 24:1.46x(13)</td></tr>
<tr><td>E3_dual_rot_101</td><td>6.400x</td><td>-40.56%</td><td>7.708x</td><td>13.977x</td><td>21:2.58x(20) 22:0.91x(9) 23:1.66x(8) 24:1.63x(12)</td></tr>
<tr><td>ABL_stock_ldr_only_95</td><td>0.663x</td><td>-70.30%</td><td>5.890x</td><td>10.289x</td><td>21:0.90x(20) 22:1.12x(10) 23:0.87x(8) 24:0.76x(13)</td></tr>
<tr><td>ABL_B14_antiS3_ldr_99</td><td>1.732x</td><td>-55.30%</td><td>1.400x</td><td>3.161x</td><td>21:1.15x(20) 22:0.79x(9) 23:1.74x(8) 24:1.09x(13)</td></tr>
<tr><td>ABL_KPLrot_ldr_101</td><td>3.804x</td><td>-57.80%</td><td>5.437x</td><td>8.210x</td><td>21:4.22x(20) 22:0.59x(10) 23:1.58x(8) 24:0.97x(12)</td></tr>
<tr><td>ABL_E3_noLdr_93</td><td>0.923x</td><td>-67.48%</td><td>2.907x</td><td>9.725x</td><td>21:1.88x(20) 22:0.79x(9) 23:1.10x(8) 24:0.56x(12)</td></tr>
<tr><td>ABL_E3_pure_gate_89</td><td>0.571x</td><td>-77.42%</td><td>1.254x</td><td>7.718x</td><td>21:1.18x(20) 22:0.74x(8) 23:1.17x(8) 24:0.56x(13)</td></tr>
</tbody>
</table>

## 二、全五类架构对照与 `OOS（样本外）` 盲测总表（7 项核心指标）

严格按 `IS` 表现锁定各家族唯一代表与双轨候选（`E2_dual_soft_95` 为 `IS` 主冠军、`E3_dual_rot_101` 为 `IS` 两阶段轮动协同候选），一次性冻结全部参数在 `OOS (2025/01/01 至 2026/11/27)` 盲测。

### 表 2：单腿 `轮动 V3`（`Standalone_S2`，`H = 10`）`Mode B` 主口径全家族对比

<table>
<thead><tr><th>方案</th><th>窗口</th><th>总笔数</th><th>S2 笔数</th><th>倍数</th><th>CAGR%</th><th>MDD%</th><th>Sharpe</th><th>Calmar(卡尔玛)</th><th>胜率%</th><th>盈亏比</th><th>去Top1</th><th>去Top3</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>49</td><td>49</td><td>3.433x</td><td>36.07%</td><td>-57.09%</td><td>0.79</td><td>0.63</td><td>59.2%</td><td>1.32</td><td>1.663x</td><td>0.696x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>3.977x</td><td>106.41%</td><td>-58.84%</td><td>1.30</td><td>1.81</td><td>42.9%</td><td>2.86</td><td>2.146x</td><td>0.778x</td></tr>
<tr><td></td><td>5Y</td><td>57</td><td>57</td><td>12.172x</td><td>66.45%</td><td>-58.84%</td><td>1.08</td><td>1.13</td><td>50.9%</td><td>2.22</td><td>5.898x</td><td>1.825x</td></tr>
<tr><td></td><td>6Y</td><td>77</td><td>77</td><td>13.651x</td><td>55.63%</td><td>-58.84%</td><td>0.98</td><td>0.95</td><td>53.2%</td><td>1.77</td><td>6.614x</td><td>2.047x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>51</td><td>51</td><td>4.705x</td><td>47.22%</td><td>-49.59%</td><td>0.90</td><td>0.95</td><td>56.9%</td><td>1.53</td><td>2.556x</td><td>1.079x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>3.380x</td><td>89.53%</td><td>-58.84%</td><td>1.18</td><td>1.52</td><td>39.3%</td><td>3.04</td><td>1.823x</td><td>0.655x</td></tr>
<tr><td></td><td>5Y</td><td>59</td><td>59</td><td>10.859x</td><td>62.62%</td><td>-58.84%</td><td>1.02</td><td>1.06</td><td>49.2%</td><td>2.23</td><td>5.858x</td><td>1.889x</td></tr>
<tr><td></td><td>6Y</td><td>79</td><td>79</td><td>15.903x</td><td>59.71%</td><td>-58.84%</td><td>1.00</td><td>1.01</td><td>50.6%</td><td>1.94</td><td>8.580x</td><td>2.766x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (91)</td><td>IS</td><td>47</td><td>47</td><td>3.645x</td><td>38.12%</td><td>-49.59%</td><td>0.82</td><td>0.77</td><td>53.2%</td><td>1.77</td><td>1.766x</td><td>0.739x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>3.380x</td><td>89.53%</td><td>-58.84%</td><td>1.18</td><td>1.52</td><td>39.3%</td><td>3.04</td><td>1.823x</td><td>0.655x</td></tr>
<tr><td></td><td>5Y</td><td>55</td><td>55</td><td>8.412x</td><td>54.37%</td><td>-58.84%</td><td>0.97</td><td>0.92</td><td>45.5%</td><td>2.59</td><td>4.076x</td><td>1.305x</td></tr>
<tr><td></td><td>6Y</td><td>75</td><td>75</td><td>12.320x</td><td>52.95%</td><td>-58.84%</td><td>0.95</td><td>0.90</td><td>48.0%</td><td>2.16</td><td>5.969x</td><td>1.911x</td></tr>
<tr><td>D4 冷门一票否决 rk<=35 (89)</td><td>IS</td><td>51</td><td>51</td><td>3.874x</td><td>40.24%</td><td>-56.86%</td><td>0.83</td><td>0.71</td><td>56.9%</td><td>1.47</td><td>2.105x</td><td>0.916x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>3.380x</td><td>89.53%</td><td>-58.84%</td><td>1.18</td><td>1.52</td><td>39.3%</td><td>3.04</td><td>1.823x</td><td>0.655x</td></tr>
<tr><td></td><td>5Y</td><td>59</td><td>59</td><td>11.676x</td><td>65.04%</td><td>-58.84%</td><td>1.05</td><td>1.11</td><td>47.5%</td><td>2.42</td><td>6.299x</td><td>2.031x</td></tr>
<tr><td></td><td>6Y</td><td>79</td><td>79</td><td>13.095x</td><td>54.54%</td><td>-58.84%</td><td>0.96</td><td>0.93</td><td>50.6%</td><td>1.90</td><td>7.065x</td><td>2.278x</td></tr>
<tr><td>A1 sw2_el 进总分 (95)</td><td>IS</td><td>51</td><td>51</td><td>1.714x</td><td>14.40%</td><td>-63.30%</td><td>0.52</td><td>0.23</td><td>51.0%</td><td>1.44</td><td>1.053x</td><td>0.465x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>1.256x</td><td>12.70%</td><td>-71.79%</td><td>0.52</td><td>0.18</td><td>35.7%</td><td>2.65</td><td>0.678x</td><td>0.243x</td></tr>
<tr><td></td><td>5Y</td><td>59</td><td>59</td><td>1.297x</td><td>5.44%</td><td>-71.79%</td><td>0.40</td><td>0.08</td><td>42.4%</td><td>1.92</td><td>0.700x</td><td>0.251x</td></tr>
<tr><td></td><td>6Y</td><td>79</td><td>79</td><td>2.152x</td><td>13.85%</td><td>-71.79%</td><td>0.52</td><td>0.19</td><td>45.6%</td><td>1.78</td><td>1.161x</td><td>0.417x</td></tr>
<tr><td>A2 申万子项进总分 (99)</td><td>IS</td><td>50</td><td>50</td><td>2.385x</td><td>24.24%</td><td>-62.33%</td><td>0.65</td><td>0.39</td><td>46.0%</td><td>2.04</td><td>1.296x</td><td>0.547x</td></tr>
<tr><td></td><td>OOS</td><td>27</td><td>27</td><td>3.181x</td><td>83.57%</td><td>-62.27%</td><td>1.18</td><td>1.34</td><td>44.4%</td><td>2.57</td><td>1.716x</td><td>0.602x</td></tr>
<tr><td></td><td>5Y</td><td>57</td><td>57</td><td>6.810x</td><td>47.86%</td><td>-62.33%</td><td>0.91</td><td>0.77</td><td>45.6%</td><td>2.40</td><td>3.674x</td><td>1.179x</td></tr>
<tr><td></td><td>6Y</td><td>77</td><td>77</td><td>7.586x</td><td>40.90%</td><td>-62.33%</td><td>0.84</td><td>0.66</td><td>45.5%</td><td>2.26</td><td>4.093x</td><td>1.314x</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>51</td><td>51</td><td>4.003x</td><td>41.40%</td><td>-55.30%</td><td>0.86</td><td>0.75</td><td>45.1%</td><td>2.56</td><td>1.747x</td><td>0.761x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>1.505x</td><td>23.92%</td><td>-59.36%</td><td>0.64</td><td>0.40</td><td>50.0%</td><td>1.57</td><td>0.893x</td><td>0.357x</td></tr>
<tr><td></td><td>5Y</td><td>59</td><td>59</td><td>4.887x</td><td>38.19%</td><td>-59.36%</td><td>0.82</td><td>0.64</td><td>47.5%</td><td>2.12</td><td>2.133x</td><td>0.766x</td></tr>
<tr><td></td><td>6Y</td><td>79</td><td>79</td><td>6.023x</td><td>35.51%</td><td>-59.36%</td><td>0.79</td><td>0.60</td><td>46.8%</td><td>2.09</td><td>2.629x</td><td>0.944x</td></tr>
<tr><td>B2 新轮动 Top10 (97)</td><td>IS</td><td>50</td><td>50</td><td>3.685x</td><td>38.51%</td><td>-51.24%</td><td>0.84</td><td>0.75</td><td>48.0%</td><td>2.22</td><td>1.609x</td><td>0.722x</td></tr>
<tr><td></td><td>OOS</td><td>27</td><td>27</td><td>1.354x</td><td>17.23%</td><td>-62.35%</td><td>0.56</td><td>0.28</td><td>48.1%</td><td>1.62</td><td>0.804x</td><td>0.370x</td></tr>
<tr><td></td><td>5Y</td><td>57</td><td>57</td><td>5.262x</td><td>40.29%</td><td>-62.35%</td><td>0.85</td><td>0.65</td><td>50.9%</td><td>1.94</td><td>2.297x</td><td>0.838x</td></tr>
<tr><td></td><td>6Y</td><td>77</td><td>77</td><td>4.989x</td><td>31.26%</td><td>-62.35%</td><td>0.74</td><td>0.50</td><td>48.1%</td><td>1.95</td><td>2.178x</td><td>0.794x</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>51</td><td>51</td><td>5.698x</td><td>54.43%</td><td>-49.85%</td><td>1.01</td><td>1.09</td><td>52.9%</td><td>2.06</td><td>2.487x</td><td>0.977x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>1.827x</td><td>37.21%</td><td>-68.71%</td><td>0.78</td><td>0.54</td><td>46.4%</td><td>1.91</td><td>0.986x</td><td>0.370x</td></tr>
<tr><td></td><td>5Y</td><td>59</td><td>59</td><td>6.647x</td><td>47.13%</td><td>-68.71%</td><td>0.91</td><td>0.69</td><td>49.2%</td><td>2.10</td><td>2.902x</td><td>0.929x</td></tr>
<tr><td></td><td>6Y</td><td>79</td><td>79</td><td>10.410x</td><td>48.66%</td><td>-68.71%</td><td>0.92</td><td>0.71</td><td>50.6%</td><td>1.93</td><td>4.544x</td><td>1.455x</td></tr>
<tr><td>C2 纯宽主线门 Top15 (89)</td><td>IS</td><td>51</td><td>51</td><td>4.264x</td><td>43.65%</td><td>-55.25%</td><td>0.87</td><td>0.79</td><td>52.9%</td><td>1.74</td><td>2.316x</td><td>1.008x</td></tr>
<tr><td></td><td>OOS</td><td>27</td><td>27</td><td>0.440x</td><td>-34.98%</td><td>-74.47%</td><td>-0.26</td><td>-0.47</td><td>29.6%</td><td>2.45</td><td>0.237x</td><td>0.091x</td></tr>
<tr><td></td><td>5Y</td><td>58</td><td>58</td><td>1.189x</td><td>3.60%</td><td>-78.21%</td><td>0.38</td><td>0.05</td><td>41.4%</td><td>1.99</td><td>0.641x</td><td>0.211x</td></tr>
<tr><td></td><td>6Y</td><td>78</td><td>78</td><td>1.878x</td><td>11.25%</td><td>-78.21%</td><td>0.49</td><td>0.14</td><td>44.9%</td><td>1.80</td><td>1.013x</td><td>0.333x</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 门 (91)</td><td>IS</td><td>48</td><td>48</td><td>1.969x</td><td>18.44%</td><td>-48.56%</td><td>0.58</td><td>0.38</td><td>56.2%</td><td>1.21</td><td>1.210x</td><td>0.566x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>3.985x</td><td>106.62%</td><td>-55.59%</td><td>1.28</td><td>1.92</td><td>50.0%</td><td>2.29</td><td>2.150x</td><td>0.822x</td></tr>
<tr><td></td><td>5Y</td><td>56</td><td>56</td><td>3.833x</td><td>31.51%</td><td>-55.59%</td><td>0.74</td><td>0.57</td><td>50.0%</td><td>1.84</td><td>2.068x</td><td>0.768x</td></tr>
<tr><td></td><td>6Y</td><td>76</td><td>76</td><td>7.846x</td><td>41.71%</td><td>-55.59%</td><td>0.85</td><td>0.75</td><td>53.9%</td><td>1.60</td><td>4.233x</td><td>1.573x</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 龙头 (103)</td><td>IS</td><td>49</td><td>49</td><td>0.729x</td><td>-7.58%</td><td>-72.35%</td><td>0.20</td><td>-0.10</td><td>51.0%</td><td>1.10</td><td>0.448x</td><td>0.210x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>2.825x</td><td>72.49%</td><td>-66.88%</td><td>1.06</td><td>1.08</td><td>42.9%</td><td>2.67</td><td>1.524x</td><td>0.583x</td></tr>
<tr><td></td><td>5Y</td><td>57</td><td>57</td><td>1.038x</td><td>0.75%</td><td>-82.44%</td><td>0.36</td><td>0.01</td><td>42.1%</td><td>1.86</td><td>0.560x</td><td>0.208x</td></tr>
<tr><td></td><td>6Y</td><td>77</td><td>77</td><td>2.060x</td><td>13.01%</td><td>-82.44%</td><td>0.52</td><td>0.16</td><td>48.1%</td><td>1.59</td><td>1.111x</td><td>0.413x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>51</td><td>51</td><td>8.064x</td><td>68.42%</td><td>-58.19%</td><td>1.10</td><td>1.18</td><td>54.9%</td><td>1.90</td><td>4.381x</td><td>1.731x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>2.170x</td><td>50.18%</td><td>-66.77%</td><td>0.90</td><td>0.75</td><td>32.1%</td><td>3.71</td><td>1.171x</td><td>0.420x</td></tr>
<tr><td></td><td>5Y</td><td>59</td><td>59</td><td>7.994x</td><td>52.78%</td><td>-66.77%</td><td>0.94</td><td>0.79</td><td>44.1%</td><td>2.51</td><td>4.313x</td><td>1.391x</td></tr>
<tr><td></td><td>6Y</td><td>79</td><td>79</td><td>17.497x</td><td>62.31%</td><td>-66.77%</td><td>1.02</td><td>0.93</td><td>46.8%</td><td>2.31</td><td>9.439x</td><td>3.044x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (97)</td><td>IS</td><td>51</td><td>51</td><td>5.056x</td><td>49.89%</td><td>-58.19%</td><td>0.92</td><td>0.86</td><td>51.0%</td><td>1.95</td><td>2.747x</td><td>1.085x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>2.170x</td><td>50.18%</td><td>-66.77%</td><td>0.90</td><td>0.75</td><td>32.1%</td><td>3.71</td><td>1.171x</td><td>0.420x</td></tr>
<tr><td></td><td>5Y</td><td>59</td><td>59</td><td>5.713x</td><td>42.66%</td><td>-66.77%</td><td>0.84</td><td>0.64</td><td>42.4%</td><td>2.52</td><td>3.082x</td><td>0.994x</td></tr>
<tr><td></td><td>6Y</td><td>79</td><td>79</td><td>10.969x</td><td>49.98%</td><td>-66.77%</td><td>0.91</td><td>0.75</td><td>44.3%</td><td>2.39</td><td>5.918x</td><td>1.908x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>49</td><td>49</td><td>6.400x</td><td>58.98%</td><td>-40.56%</td><td>1.12</td><td>1.45</td><td>61.2%</td><td>1.46</td><td>3.122x</td><td>1.234x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>1.735x</td><td>33.54%</td><td>-73.05%</td><td>0.75</td><td>0.46</td><td>50.0%</td><td>1.71</td><td>0.936x</td><td>0.367x</td></tr>
<tr><td></td><td>5Y</td><td>57</td><td>57</td><td>4.203x</td><td>34.01%</td><td>-73.05%</td><td>0.79</td><td>0.47</td><td>54.4%</td><td>1.56</td><td>2.050x</td><td>0.657x</td></tr>
<tr><td></td><td>6Y</td><td>77</td><td>77</td><td>11.103x</td><td>50.29%</td><td>-73.05%</td><td>0.97</td><td>0.69</td><td>57.1%</td><td>1.51</td><td>5.417x</td><td>1.734x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (99)</td><td>IS</td><td>49</td><td>49</td><td>4.366x</td><td>44.49%</td><td>-58.93%</td><td>0.95</td><td>0.76</td><td>53.1%</td><td>1.79</td><td>2.130x</td><td>0.842x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>28</td><td>1.509x</td><td>24.09%</td><td>-73.05%</td><td>0.65</td><td>0.33</td><td>50.0%</td><td>1.63</td><td>0.814x</td><td>0.319x</td></tr>
<tr><td></td><td>5Y</td><td>57</td><td>57</td><td>2.854x</td><td>23.84%</td><td>-73.05%</td><td>0.65</td><td>0.33</td><td>49.1%</td><td>1.76</td><td>1.392x</td><td>0.446x</td></tr>
<tr><td></td><td>6Y</td><td>77</td><td>77</td><td>6.586x</td><td>37.57%</td><td>-73.05%</td><td>0.83</td><td>0.51</td><td>51.9%</td><td>1.70</td><td>3.213x</td><td>1.029x</td></tr>
</tbody>
</table>

### 表 3：单腿 `轮动 V3`（`Standalone_S2`）`Mode A（峰值移动止盈）` 参考口径

<table>
<thead><tr><th>方案</th><th>窗口</th><th>总笔数</th><th>S2 笔数</th><th>倍数</th><th>CAGR%</th><th>MDD%</th><th>Sharpe</th><th>Calmar(卡尔玛)</th><th>胜率%</th><th>盈亏比</th><th>去Top1</th><th>去Top3</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>93</td><td>93</td><td>6.53e+04x</td><td>1494.08%</td><td>-21.50%</td><td>4.27</td><td>69.48</td><td>77.4%</td><td>7.83</td><td>3.33e+04x</td><td>1.05e+04x</td></tr>
<tr><td></td><td>OOS</td><td>54</td><td>54</td><td>1461.109x</td><td>4484.44%</td><td>-24.13%</td><td>5.16</td><td>185.84</td><td>79.6%</td><td>5.70</td><td>803.014x</td><td>285.822x</td></tr>
<tr><td></td><td>5Y</td><td>110</td><td>110</td><td>3.27e+06x</td><td>2028.93%</td><td>-24.13%</td><td>4.49</td><td>84.08</td><td>79.1%</td><td>8.09</td><td>1.67e+06x</td><td>5.11e+05x</td></tr>
<tr><td></td><td>6Y</td><td>147</td><td>147</td><td>9.54e+07x</td><td>2140.84%</td><td>-24.13%</td><td>4.57</td><td>88.72</td><td>78.2%</td><td>6.91</td><td>4.86e+07x</td><td>1.49e+07x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>92</td><td>92</td><td>1.54e+05x</td><td>1874.00%</td><td>-18.44%</td><td>4.54</td><td>101.60</td><td>79.3%</td><td>9.89</td><td>8.27e+04x</td><td>2.60e+04x</td></tr>
<tr><td></td><td>OOS</td><td>54</td><td>54</td><td>1267.764x</td><td>4155.27%</td><td>-20.42%</td><td>4.99</td><td>203.54</td><td>75.9%</td><td>5.16</td><td>696.753x</td><td>228.770x</td></tr>
<tr><td></td><td>5Y</td><td>108</td><td>108</td><td>2.03e+06x</td><td>1831.57%</td><td>-20.42%</td><td>4.31</td><td>89.72</td><td>75.0%</td><td>7.56</td><td>1.09e+06x</td><td>3.32e+05x</td></tr>
<tr><td></td><td>6Y</td><td>146</td><td>146</td><td>1.95e+08x</td><td>2428.64%</td><td>-20.42%</td><td>4.68</td><td>118.96</td><td>78.1%</td><td>6.99</td><td>1.05e+08x</td><td>3.19e+07x</td></tr>
<tr><td>A1 sw2_el 进总分 (95)</td><td>IS</td><td>91</td><td>91</td><td>2.39e+05x</td><td>2104.89%</td><td>-15.58%</td><td>4.74</td><td>135.12</td><td>86.8%</td><td>8.31</td><td>1.34e+05x</td><td>4.33e+04x</td></tr>
<tr><td></td><td>OOS</td><td>63</td><td>63</td><td>1372.410x</td><td>4336.18%</td><td>-27.18%</td><td>4.75</td><td>159.52</td><td>69.8%</td><td>5.33</td><td>562.348x</td><td>203.475x</td></tr>
<tr><td></td><td>5Y</td><td>117</td><td>117</td><td>5.72e+06x</td><td>2285.78%</td><td>-27.18%</td><td>4.48</td><td>84.09</td><td>76.9%</td><td>5.83</td><td>2.34e+06x</td><td>7.37e+05x</td></tr>
<tr><td></td><td>6Y</td><td>154</td><td>154</td><td>3.29e+08x</td><td>2662.28%</td><td>-27.18%</td><td>4.71</td><td>97.94</td><td>79.9%</td><td>5.84</td><td>1.35e+08x</td><td>4.23e+07x</td></tr>
<tr><td>A2 申万子项进总分 (99)</td><td>IS</td><td>95</td><td>95</td><td>6.51e+05x</td><td>2731.25%</td><td>-14.42%</td><td>5.01</td><td>189.46</td><td>86.3%</td><td>7.26</td><td>3.63e+05x</td><td>1.18e+05x</td></tr>
<tr><td></td><td>OOS</td><td>56</td><td>56</td><td>933.994x</td><td>3524.68%</td><td>-28.38%</td><td>5.05</td><td>124.22</td><td>75.0%</td><td>6.05</td><td>536.746x</td><td>223.901x</td></tr>
<tr><td></td><td>5Y</td><td>112</td><td>112</td><td>5.47e+06x</td><td>2264.52%</td><td>-28.38%</td><td>4.71</td><td>79.81</td><td>81.2%</td><td>7.14</td><td>3.05e+06x</td><td>9.89e+05x</td></tr>
<tr><td></td><td>6Y</td><td>151</td><td>151</td><td>6.08e+08x</td><td>2965.96%</td><td>-28.38%</td><td>5.02</td><td>104.53</td><td>82.1%</td><td>6.53</td><td>3.39e+08x</td><td>1.10e+08x</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>102</td><td>102</td><td>2.25e+04x</td><td>1121.99%</td><td>-20.00%</td><td>4.28</td><td>56.11</td><td>80.4%</td><td>6.48</td><td>8246.005x</td><td>3144.660x</td></tr>
<tr><td></td><td>OOS</td><td>54</td><td>54</td><td>621.656x</td><td>2827.27%</td><td>-15.43%</td><td>5.13</td><td>183.18</td><td>79.6%</td><td>6.03</td><td>346.975x</td><td>128.440x</td></tr>
<tr><td></td><td>5Y</td><td>119</td><td>119</td><td>3.27e+05x</td><td>1230.90%</td><td>-20.00%</td><td>4.36</td><td>61.56</td><td>79.0%</td><td>6.34</td><td>1.20e+05x</td><td>3.83e+04x</td></tr>
<tr><td></td><td>6Y</td><td>156</td><td>156</td><td>1.40e+07x</td><td>1519.48%</td><td>-20.00%</td><td>4.56</td><td>75.99</td><td>80.1%</td><td>6.28</td><td>5.13e+06x</td><td>1.64e+06x</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>92</td><td>92</td><td>2.15e+04x</td><td>1107.86%</td><td>-20.00%</td><td>4.23</td><td>55.40</td><td>83.7%</td><td>6.23</td><td>7870.855x</td><td>3011.696x</td></tr>
<tr><td></td><td>OOS</td><td>60</td><td>60</td><td>1427.339x</td><td>4428.51%</td><td>-15.91%</td><td>5.12</td><td>278.38</td><td>75.0%</td><td>6.12</td><td>789.399x</td><td>269.940x</td></tr>
<tr><td></td><td>5Y</td><td>118</td><td>118</td><td>6.68e+05x</td><td>1440.10%</td><td>-20.00%</td><td>4.30</td><td>72.02</td><td>78.8%</td><td>6.41</td><td>2.45e+05x</td><td>7.78e+04x</td></tr>
<tr><td></td><td>6Y</td><td>152</td><td>152</td><td>3.07e+07x</td><td>1749.45%</td><td>-20.00%</td><td>4.53</td><td>87.49</td><td>80.3%</td><td>6.00</td><td>1.12e+07x</td><td>3.57e+06x</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 门 (91)</td><td>IS</td><td>85</td><td>85</td><td>2.17e+04x</td><td>1110.62%</td><td>-16.35%</td><td>4.06</td><td>67.94</td><td>81.2%</td><td>6.65</td><td>1.25e+04x</td><td>5070.878x</td></tr>
<tr><td></td><td>OOS</td><td>54</td><td>54</td><td>904.319x</td><td>3463.76%</td><td>-20.42%</td><td>4.68</td><td>169.67</td><td>81.5%</td><td>4.55</td><td>481.578x</td><td>171.411x</td></tr>
<tr><td></td><td>5Y</td><td>104</td><td>104</td><td>3.57e+05x</td><td>1254.99%</td><td>-20.42%</td><td>3.95</td><td>61.47</td><td>78.8%</td><td>6.39</td><td>1.90e+05x</td><td>6.48e+04x</td></tr>
<tr><td></td><td>6Y</td><td>139</td><td>139</td><td>1.96e+07x</td><td>1614.63%</td><td>-20.42%</td><td>4.26</td><td>79.09</td><td>81.3%</td><td>5.62</td><td>1.05e+07x</td><td>3.57e+06x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>94</td><td>94</td><td>2.42e+05x</td><td>2110.05%</td><td>-15.92%</td><td>4.58</td><td>132.54</td><td>88.3%</td><td>9.85</td><td>1.35e+05x</td><td>4.37e+04x</td></tr>
<tr><td></td><td>OOS</td><td>64</td><td>64</td><td>2252.583x</td><td>5654.08%</td><td>-27.18%</td><td>5.22</td><td>208.01</td><td>76.6%</td><td>5.57</td><td>976.478x</td><td>353.321x</td></tr>
<tr><td></td><td>5Y</td><td>121</td><td>121</td><td>1.39e+07x</td><td>2760.15%</td><td>-27.18%</td><td>4.70</td><td>101.54</td><td>81.8%</td><td>6.80</td><td>6.03e+06x</td><td>1.90e+06x</td></tr>
<tr><td></td><td>6Y</td><td>158</td><td>158</td><td>5.44e+08x</td><td>2908.66%</td><td>-27.18%</td><td>4.79</td><td>107.01</td><td>83.5%</td><td>6.61</td><td>2.36e+08x</td><td>7.42e+07x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>95</td><td>95</td><td>3.51e+04x</td><td>1265.24%</td><td>-16.41%</td><td>4.45</td><td>77.13</td><td>82.1%</td><td>7.11</td><td>1.69e+04x</td><td>6389.199x</td></tr>
<tr><td></td><td>OOS</td><td>58</td><td>58</td><td>1698.789x</td><td>4861.90%</td><td>-22.75%</td><td>5.20</td><td>213.75</td><td>81.0%</td><td>4.90</td><td>978.496x</td><td>336.882x</td></tr>
<tr><td></td><td>5Y</td><td>117</td><td>117</td><td>4.25e+05x</td><td>1304.20%</td><td>-22.75%</td><td>4.24</td><td>57.34</td><td>78.6%</td><td>5.68</td><td>2.04e+05x</td><td>6.75e+04x</td></tr>
<tr><td></td><td>6Y</td><td>153</td><td>153</td><td>5.97e+07x</td><td>1969.58%</td><td>-22.75%</td><td>4.69</td><td>86.59</td><td>81.7%</td><td>5.91</td><td>2.86e+07x</td><td>9.49e+06x</td></tr>
</tbody>
</table>

### 表 4：并入原版 `V3.2` 四策略（`Merged_V32_Bundle` 基准，`Mode B` 主口径）

<table>
<thead><tr><th>方案</th><th>窗口</th><th>总笔数</th><th>S2 笔数</th><th>倍数</th><th>CAGR%</th><th>MDD%</th><th>Sharpe</th><th>Calmar(卡尔玛)</th><th>胜率%</th><th>盈亏比</th><th>去Top1</th><th>去Top3</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>55</td><td>31</td><td>4.402x</td><td>44.80%</td><td>-59.25%</td><td>0.88</td><td>0.76</td><td>61.8%</td><td>1.20</td><td>2.133x</td><td>1.007x</td></tr>
<tr><td></td><td>OOS</td><td>31</td><td>19</td><td>5.753x</td><td>150.55%</td><td>-48.95%</td><td>1.52</td><td>3.08</td><td>51.6%</td><td>2.74</td><td>3.104x</td><td>1.176x</td></tr>
<tr><td></td><td>5Y</td><td>65</td><td>33</td><td>34.476x</td><td>105.81%</td><td>-48.95%</td><td>1.35</td><td>2.16</td><td>58.5%</td><td>2.11</td><td>16.705x</td><td>5.169x</td></tr>
<tr><td></td><td>6Y</td><td>86</td><td>50</td><td>25.326x</td><td>72.79%</td><td>-59.25%</td><td>1.11</td><td>1.23</td><td>58.1%</td><td>1.64</td><td>12.271x</td><td>3.797x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>57</td><td>32</td><td>4.324x</td><td>44.15%</td><td>-59.20%</td><td>0.87</td><td>0.75</td><td>59.6%</td><td>1.28</td><td>2.095x</td><td>0.989x</td></tr>
<tr><td></td><td>OOS</td><td>30</td><td>19</td><td>3.278x</td><td>86.49%</td><td>-60.55%</td><td>1.16</td><td>1.43</td><td>53.3%</td><td>1.94</td><td>1.768x</td><td>0.707x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>20.845x</td><td>85.74%</td><td>-60.55%</td><td>1.21</td><td>1.42</td><td>57.6%</td><td>1.88</td><td>10.100x</td><td>3.296x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>14.174x</td><td>56.63%</td><td>-60.55%</td><td>0.97</td><td>0.94</td><td>57.5%</td><td>1.49</td><td>6.868x</td><td>2.241x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (91)</td><td>IS</td><td>54</td><td>30</td><td>1.879x</td><td>17.07%</td><td>-59.20%</td><td>0.57</td><td>0.29</td><td>55.6%</td><td>1.23</td><td>0.910x</td><td>0.381x</td></tr>
<tr><td></td><td>OOS</td><td>30</td><td>19</td><td>3.278x</td><td>86.49%</td><td>-60.55%</td><td>1.16</td><td>1.43</td><td>53.3%</td><td>1.94</td><td>1.768x</td><td>0.707x</td></tr>
<tr><td></td><td>5Y</td><td>63</td><td>32</td><td>9.060x</td><td>56.72%</td><td>-60.55%</td><td>0.98</td><td>0.94</td><td>54.0%</td><td>1.84</td><td>4.390x</td><td>1.433x</td></tr>
<tr><td></td><td>6Y</td><td>84</td><td>49</td><td>6.161x</td><td>36.03%</td><td>-60.55%</td><td>0.78</td><td>0.59</td><td>54.8%</td><td>1.46</td><td>2.985x</td><td>0.974x</td></tr>
<tr><td>D4 冷门一票否决 rk<=35 (89)</td><td>IS</td><td>57</td><td>32</td><td>5.035x</td><td>49.73%</td><td>-56.08%</td><td>0.92</td><td>0.89</td><td>61.4%</td><td>1.25</td><td>2.440x</td><td>1.152x</td></tr>
<tr><td></td><td>OOS</td><td>30</td><td>19</td><td>3.278x</td><td>86.49%</td><td>-60.55%</td><td>1.16</td><td>1.43</td><td>53.3%</td><td>1.94</td><td>1.768x</td><td>0.707x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>20.845x</td><td>85.74%</td><td>-60.55%</td><td>1.21</td><td>1.42</td><td>57.6%</td><td>1.88</td><td>10.100x</td><td>3.296x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>16.505x</td><td>60.72%</td><td>-60.55%</td><td>1.01</td><td>1.00</td><td>58.6%</td><td>1.46</td><td>7.997x</td><td>2.610x</td></tr>
<tr><td>A1 sw2_el 进总分 (95)</td><td>IS</td><td>57</td><td>32</td><td>1.824x</td><td>16.20%</td><td>-69.36%</td><td>0.56</td><td>0.23</td><td>54.4%</td><td>1.22</td><td>1.173x</td><td>0.554x</td></tr>
<tr><td></td><td>OOS</td><td>31</td><td>19</td><td>2.432x</td><td>59.44%</td><td>-65.45%</td><td>0.97</td><td>0.91</td><td>48.4%</td><td>2.10</td><td>1.312x</td><td>0.524x</td></tr>
<tr><td></td><td>5Y</td><td>67</td><td>34</td><td>4.864x</td><td>38.06%</td><td>-69.36%</td><td>0.81</td><td>0.55</td><td>52.2%</td><td>1.64</td><td>2.624x</td><td>1.049x</td></tr>
<tr><td></td><td>6Y</td><td>88</td><td>51</td><td>4.436x</td><td>28.67%</td><td>-69.36%</td><td>0.70</td><td>0.41</td><td>52.3%</td><td>1.49</td><td>2.393x</td><td>0.931x</td></tr>
<tr><td>A2 申万子项进总分 (99)</td><td>IS</td><td>56</td><td>32</td><td>1.955x</td><td>18.22%</td><td>-51.91%</td><td>0.58</td><td>0.35</td><td>50.0%</td><td>1.49</td><td>1.201x</td><td>0.579x</td></tr>
<tr><td></td><td>OOS</td><td>30</td><td>18</td><td>6.858x</td><td>174.75%</td><td>-61.60%</td><td>1.68</td><td>2.84</td><td>56.7%</td><td>2.36</td><td>3.700x</td><td>1.323x</td></tr>
<tr><td></td><td>5Y</td><td>65</td><td>33</td><td>13.436x</td><td>69.84%</td><td>-61.60%</td><td>1.10</td><td>1.13</td><td>52.3%</td><td>2.04</td><td>7.249x</td><td>2.591x</td></tr>
<tr><td></td><td>6Y</td><td>86</td><td>50</td><td>13.405x</td><td>55.16%</td><td>-61.60%</td><td>0.97</td><td>0.90</td><td>52.3%</td><td>1.82</td><td>7.232x</td><td>2.585x</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>57</td><td>32</td><td>3.673x</td><td>38.39%</td><td>-47.84%</td><td>0.82</td><td>0.80</td><td>49.1%</td><td>1.79</td><td>2.500x</td><td>1.229x</td></tr>
<tr><td></td><td>OOS</td><td>31</td><td>19</td><td>1.484x</td><td>23.02%</td><td>-60.36%</td><td>0.64</td><td>0.38</td><td>51.6%</td><td>1.54</td><td>0.898x</td><td>0.414x</td></tr>
<tr><td></td><td>5Y</td><td>67</td><td>34</td><td>4.314x</td><td>34.72%</td><td>-60.36%</td><td>0.77</td><td>0.58</td><td>52.2%</td><td>1.58</td><td>2.610x</td><td>1.173x</td></tr>
<tr><td></td><td>6Y</td><td>88</td><td>51</td><td>5.450x</td><td>33.24%</td><td>-60.36%</td><td>0.76</td><td>0.55</td><td>50.0%</td><td>1.69</td><td>3.297x</td><td>1.483x</td></tr>
<tr><td>B2 新轮动 Top10 (97)</td><td>IS</td><td>57</td><td>32</td><td>4.076x</td><td>42.03%</td><td>-50.00%</td><td>0.87</td><td>0.84</td><td>54.4%</td><td>1.57</td><td>2.774x</td><td>1.436x</td></tr>
<tr><td></td><td>OOS</td><td>30</td><td>18</td><td>1.239x</td><td>11.88%</td><td>-64.04%</td><td>0.50</td><td>0.19</td><td>50.0%</td><td>1.39</td><td>0.819x</td><td>0.452x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>33</td><td>3.286x</td><td>27.45%</td><td>-64.04%</td><td>0.69</td><td>0.43</td><td>54.5%</td><td>1.38</td><td>2.171x</td><td>1.025x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>50</td><td>5.048x</td><td>31.52%</td><td>-64.04%</td><td>0.74</td><td>0.49</td><td>52.9%</td><td>1.50</td><td>3.335x</td><td>1.575x</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>57</td><td>32</td><td>3.542x</td><td>37.15%</td><td>-51.39%</td><td>0.81</td><td>0.72</td><td>56.1%</td><td>1.32</td><td>2.411x</td><td>1.248x</td></tr>
<tr><td></td><td>OOS</td><td>31</td><td>19</td><td>0.949x</td><td>-2.73%</td><td>-66.74%</td><td>0.33</td><td>-0.04</td><td>45.2%</td><td>1.68</td><td>0.512x</td><td>0.236x</td></tr>
<tr><td></td><td>5Y</td><td>67</td><td>34</td><td>2.262x</td><td>18.11%</td><td>-74.36%</td><td>0.58</td><td>0.24</td><td>50.7%</td><td>1.48</td><td>1.220x</td><td>0.549x</td></tr>
<tr><td></td><td>6Y</td><td>88</td><td>51</td><td>3.361x</td><td>22.77%</td><td>-74.36%</td><td>0.64</td><td>0.31</td><td>52.3%</td><td>1.42</td><td>1.813x</td><td>0.815x</td></tr>
<tr><td>C2 纯宽主线门 Top15 (89)</td><td>IS</td><td>56</td><td>32</td><td>1.371x</td><td>8.21%</td><td>-55.36%</td><td>0.46</td><td>0.15</td><td>53.6%</td><td>1.18</td><td>0.842x</td><td>0.406x</td></tr>
<tr><td></td><td>OOS</td><td>30</td><td>20</td><td>1.025x</td><td>1.33%</td><td>-70.72%</td><td>0.39</td><td>0.02</td><td>43.3%</td><td>1.80</td><td>0.553x</td><td>0.221x</td></tr>
<tr><td></td><td>5Y</td><td>65</td><td>35</td><td>1.801x</td><td>12.74%</td><td>-71.52%</td><td>0.52</td><td>0.18</td><td>46.2%</td><td>1.71</td><td>0.972x</td><td>0.361x</td></tr>
<tr><td></td><td>6Y</td><td>86</td><td>52</td><td>1.406x</td><td>5.94%</td><td>-71.52%</td><td>0.43</td><td>0.08</td><td>50.0%</td><td>1.36</td><td>0.759x</td><td>0.282x</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 门 (91)</td><td>IS</td><td>55</td><td>30</td><td>1.770x</td><td>15.33%</td><td>-56.11%</td><td>0.54</td><td>0.27</td><td>60.0%</td><td>0.97</td><td>1.205x</td><td>0.670x</td></tr>
<tr><td></td><td>OOS</td><td>31</td><td>19</td><td>5.474x</td><td>144.11%</td><td>-46.41%</td><td>1.46</td><td>3.11</td><td>54.8%</td><td>2.45</td><td>2.953x</td><td>1.180x</td></tr>
<tr><td></td><td>5Y</td><td>65</td><td>33</td><td>7.155x</td><td>49.36%</td><td>-56.11%</td><td>0.91</td><td>0.88</td><td>55.4%</td><td>1.70</td><td>3.860x</td><td>1.543x</td></tr>
<tr><td></td><td>6Y</td><td>86</td><td>49</td><td>9.690x</td><td>46.86%</td><td>-56.11%</td><td>0.89</td><td>0.84</td><td>58.1%</td><td>1.39</td><td>5.228x</td><td>2.090x</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 龙头 (103)</td><td>IS</td><td>55</td><td>30</td><td>0.958x</td><td>-1.08%</td><td>-67.82%</td><td>0.33</td><td>-0.02</td><td>56.4%</td><td>0.96</td><td>0.589x</td><td>0.298x</td></tr>
<tr><td></td><td>OOS</td><td>31</td><td>19</td><td>4.769x</td><td>127.07%</td><td>-49.56%</td><td>1.38</td><td>2.56</td><td>51.6%</td><td>2.55</td><td>2.573x</td><td>1.028x</td></tr>
<tr><td></td><td>5Y</td><td>65</td><td>33</td><td>3.476x</td><td>28.92%</td><td>-67.82%</td><td>0.71</td><td>0.43</td><td>50.8%</td><td>1.67</td><td>1.875x</td><td>0.697x</td></tr>
<tr><td></td><td>6Y</td><td>86</td><td>49</td><td>4.567x</td><td>29.31%</td><td>-67.82%</td><td>0.71</td><td>0.43</td><td>54.7%</td><td>1.38</td><td>2.464x</td><td>0.916x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>57</td><td>32</td><td>5.334x</td><td>51.90%</td><td>-53.09%</td><td>0.94</td><td>0.98</td><td>56.1%</td><td>1.51</td><td>2.584x</td><td>1.131x</td></tr>
<tr><td></td><td>OOS</td><td>31</td><td>19</td><td>3.245x</td><td>85.50%</td><td>-65.45%</td><td>1.14</td><td>1.31</td><td>48.4%</td><td>2.33</td><td>1.751x</td><td>0.700x</td></tr>
<tr><td></td><td>5Y</td><td>67</td><td>34</td><td>16.427x</td><td>76.94%</td><td>-65.45%</td><td>1.13</td><td>1.18</td><td>53.7%</td><td>1.95</td><td>7.959x</td><td>2.598x</td></tr>
<tr><td></td><td>6Y</td><td>88</td><td>51</td><td>17.307x</td><td>62.01%</td><td>-65.45%</td><td>1.01</td><td>0.95</td><td>53.4%</td><td>1.76</td><td>8.386x</td><td>2.737x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (97)</td><td>IS</td><td>57</td><td>32</td><td>5.178x</td><td>50.78%</td><td>-53.09%</td><td>0.93</td><td>0.96</td><td>56.1%</td><td>1.50</td><td>2.509x</td><td>1.098x</td></tr>
<tr><td></td><td>OOS</td><td>31</td><td>19</td><td>3.245x</td><td>85.50%</td><td>-65.45%</td><td>1.14</td><td>1.31</td><td>48.4%</td><td>2.33</td><td>1.751x</td><td>0.700x</td></tr>
<tr><td></td><td>5Y</td><td>67</td><td>34</td><td>15.947x</td><td>75.87%</td><td>-65.45%</td><td>1.12</td><td>1.16</td><td>53.7%</td><td>1.95</td><td>7.727x</td><td>2.522x</td></tr>
<tr><td></td><td>6Y</td><td>88</td><td>51</td><td>16.801x</td><td>61.20%</td><td>-65.45%</td><td>1.00</td><td>0.94</td><td>53.4%</td><td>1.76</td><td>8.141x</td><td>2.657x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>56</td><td>32</td><td>7.708x</td><td>66.54%</td><td>-53.82%</td><td>1.09</td><td>1.24</td><td>57.1%</td><td>1.59</td><td>4.735x</td><td>2.073x</td></tr>
<tr><td></td><td>OOS</td><td>31</td><td>19</td><td>1.950x</td><td>41.99%</td><td>-61.40%</td><td>0.83</td><td>0.68</td><td>51.6%</td><td>1.69</td><td>1.052x</td><td>0.497x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>3.628x</td><td>30.05%</td><td>-61.40%</td><td>0.72</td><td>0.49</td><td>53.0%</td><td>1.53</td><td>1.957x</td><td>0.794x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>15.031x</td><td>58.19%</td><td>-61.40%</td><td>0.99</td><td>0.95</td><td>55.2%</td><td>1.63</td><td>8.109x</td><td>3.204x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (99)</td><td>IS</td><td>57</td><td>32</td><td>9.203x</td><td>74.07%</td><td>-48.80%</td><td>1.16</td><td>1.52</td><td>57.9%</td><td>1.64</td><td>5.920x</td><td>2.795x</td></tr>
<tr><td></td><td>OOS</td><td>31</td><td>19</td><td>1.950x</td><td>41.99%</td><td>-61.40%</td><td>0.83</td><td>0.68</td><td>51.6%</td><td>1.69</td><td>1.052x</td><td>0.497x</td></tr>
<tr><td></td><td>5Y</td><td>67</td><td>34</td><td>4.958x</td><td>38.60%</td><td>-61.40%</td><td>0.81</td><td>0.63</td><td>55.2%</td><td>1.49</td><td>2.675x</td><td>1.203x</td></tr>
<tr><td></td><td>6Y</td><td>88</td><td>51</td><td>17.945x</td><td>63.01%</td><td>-61.40%</td><td>1.04</td><td>1.03</td><td>55.7%</td><td>1.66</td><td>9.681x</td><td>4.115x</td></tr>
</tbody>
</table>

### 表 5：并入原版 `V3.2` 生产 `S1 >= 133` 基准（`Merged_V32_ProdS1`，`Mode B` 主口径）

<table>
<thead><tr><th>方案</th><th>窗口</th><th>总笔数</th><th>S2 笔数</th><th>倍数</th><th>CAGR%</th><th>MDD%</th><th>Sharpe</th><th>Calmar(卡尔玛)</th><th>胜率%</th><th>盈亏比</th><th>去Top1</th><th>去Top3</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>55</td><td>31</td><td>4.402x</td><td>44.80%</td><td>-59.25%</td><td>0.88</td><td>0.76</td><td>61.8%</td><td>1.20</td><td>2.133x</td><td>1.007x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>16</td><td>1.790x</td><td>35.76%</td><td>-48.95%</td><td>0.77</td><td>0.73</td><td>50.0%</td><td>1.82</td><td>1.027x</td><td>0.505x</td></tr>
<tr><td></td><td>5Y</td><td>62</td><td>30</td><td>10.729x</td><td>62.22%</td><td>-48.95%</td><td>1.03</td><td>1.27</td><td>58.1%</td><td>1.77</td><td>5.198x</td><td>2.003x</td></tr>
<tr><td></td><td>6Y</td><td>83</td><td>47</td><td>7.881x</td><td>41.82%</td><td>-59.25%</td><td>0.84</td><td>0.71</td><td>57.8%</td><td>1.39</td><td>3.819x</td><td>1.472x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>57</td><td>32</td><td>4.324x</td><td>44.15%</td><td>-59.20%</td><td>0.87</td><td>0.75</td><td>59.6%</td><td>1.28</td><td>2.095x</td><td>0.989x</td></tr>
<tr><td></td><td>OOS</td><td>27</td><td>16</td><td>1.071x</td><td>3.68%</td><td>-56.15%</td><td>0.43</td><td>0.07</td><td>51.9%</td><td>1.22</td><td>0.648x</td><td>0.380x</td></tr>
<tr><td></td><td>5Y</td><td>63</td><td>31</td><td>6.812x</td><td>47.87%</td><td>-56.15%</td><td>0.90</td><td>0.85</td><td>57.1%</td><td>1.60</td><td>3.301x</td><td>1.359x</td></tr>
<tr><td></td><td>6Y</td><td>84</td><td>48</td><td>4.632x</td><td>29.62%</td><td>-59.20%</td><td>0.71</td><td>0.50</td><td>57.1%</td><td>1.27</td><td>2.244x</td><td>0.924x</td></tr>
<tr><td>A1 sw2_el 进总分 (95)</td><td>IS</td><td>57</td><td>32</td><td>1.824x</td><td>16.20%</td><td>-69.36%</td><td>0.56</td><td>0.23</td><td>54.4%</td><td>1.22</td><td>1.173x</td><td>0.554x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>16</td><td>0.605x</td><td>-23.16%</td><td>-68.81%</td><td>0.01</td><td>-0.34</td><td>46.4%</td><td>1.11</td><td>0.366x</td><td>0.225x</td></tr>
<tr><td></td><td>5Y</td><td>64</td><td>31</td><td>1.211x</td><td>3.98%</td><td>-76.97%</td><td>0.39</td><td>0.05</td><td>51.6%</td><td>1.24</td><td>0.733x</td><td>0.346x</td></tr>
<tr><td></td><td>6Y</td><td>85</td><td>48</td><td>1.104x</td><td>1.69%</td><td>-76.97%</td><td>0.37</td><td>0.02</td><td>51.8%</td><td>1.20</td><td>0.668x</td><td>0.292x</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>57</td><td>32</td><td>3.673x</td><td>38.39%</td><td>-47.84%</td><td>0.82</td><td>0.80</td><td>49.1%</td><td>1.79</td><td>2.500x</td><td>1.229x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>16</td><td>0.515x</td><td>-29.38%</td><td>-72.48%</td><td>-0.15</td><td>-0.41</td><td>46.4%</td><td>1.06</td><td>0.312x</td><td>0.213x</td></tr>
<tr><td></td><td>5Y</td><td>64</td><td>31</td><td>1.499x</td><td>8.60%</td><td>-73.07%</td><td>0.45</td><td>0.12</td><td>50.0%</td><td>1.37</td><td>0.907x</td><td>0.428x</td></tr>
<tr><td></td><td>6Y</td><td>85</td><td>48</td><td>1.893x</td><td>11.41%</td><td>-73.07%</td><td>0.50</td><td>0.16</td><td>48.2%</td><td>1.50</td><td>1.145x</td><td>0.541x</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>57</td><td>32</td><td>3.542x</td><td>37.15%</td><td>-51.39%</td><td>0.81</td><td>0.72</td><td>56.1%</td><td>1.32</td><td>2.411x</td><td>1.248x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>16</td><td>0.294x</td><td>-47.42%</td><td>-76.85%</td><td>-0.56</td><td>-0.62</td><td>42.9%</td><td>0.76</td><td>0.215x</td><td>0.158x</td></tr>
<tr><td></td><td>5Y</td><td>64</td><td>31</td><td>0.701x</td><td>-6.99%</td><td>-86.23%</td><td>0.21</td><td>-0.08</td><td>50.0%</td><td>1.12</td><td>0.477x</td><td>0.242x</td></tr>
<tr><td></td><td>6Y</td><td>85</td><td>48</td><td>1.041x</td><td>0.68%</td><td>-86.23%</td><td>0.34</td><td>0.01</td><td>51.8%</td><td>1.15</td><td>0.708x</td><td>0.360x</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 门 (91)</td><td>IS</td><td>55</td><td>30</td><td>1.770x</td><td>15.33%</td><td>-56.11%</td><td>0.54</td><td>0.27</td><td>60.0%</td><td>0.97</td><td>1.205x</td><td>0.670x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>16</td><td>2.051x</td><td>45.81%</td><td>-43.05%</td><td>0.86</td><td>1.06</td><td>53.6%</td><td>1.67</td><td>1.241x</td><td>0.611x</td></tr>
<tr><td></td><td>5Y</td><td>62</td><td>30</td><td>2.681x</td><td>22.27%</td><td>-56.11%</td><td>0.63</td><td>0.40</td><td>54.8%</td><td>1.38</td><td>1.622x</td><td>0.742x</td></tr>
<tr><td></td><td>6Y</td><td>83</td><td>46</td><td>3.631x</td><td>24.38%</td><td>-56.11%</td><td>0.65</td><td>0.43</td><td>57.8%</td><td>1.17</td><td>2.197x</td><td>1.004x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>57</td><td>32</td><td>5.334x</td><td>51.90%</td><td>-53.09%</td><td>0.94</td><td>0.98</td><td>56.1%</td><td>1.51</td><td>2.584x</td><td>1.131x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>16</td><td>0.794x</td><td>-11.39%</td><td>-67.78%</td><td>0.25</td><td>-0.17</td><td>46.4%</td><td>1.34</td><td>0.480x</td><td>0.236x</td></tr>
<tr><td></td><td>5Y</td><td>64</td><td>31</td><td>4.021x</td><td>32.80%</td><td>-67.78%</td><td>0.75</td><td>0.48</td><td>53.1%</td><td>1.56</td><td>1.948x</td><td>0.792x</td></tr>
<tr><td></td><td>6Y</td><td>85</td><td>48</td><td>4.236x</td><td>27.67%</td><td>-67.78%</td><td>0.69</td><td>0.41</td><td>52.9%</td><td>1.47</td><td>2.052x</td><td>0.799x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>56</td><td>32</td><td>7.708x</td><td>66.54%</td><td>-53.82%</td><td>1.09</td><td>1.24</td><td>57.1%</td><td>1.59</td><td>4.735x</td><td>2.073x</td></tr>
<tr><td></td><td>OOS</td><td>28</td><td>16</td><td>0.305x</td><td>-46.35%</td><td>-80.31%</td><td>-0.49</td><td>-0.58</td><td>46.4%</td><td>0.52</td><td>0.256x</td><td>0.190x</td></tr>
<tr><td></td><td>5Y</td><td>63</td><td>31</td><td>0.568x</td><td>-10.89%</td><td>-80.31%</td><td>0.17</td><td>-0.14</td><td>50.8%</td><td>1.04</td><td>0.349x</td><td>0.177x</td></tr>
<tr><td></td><td>6Y</td><td>84</td><td>48</td><td>2.354x</td><td>15.59%</td><td>-80.31%</td><td>0.55</td><td>0.19</td><td>53.6%</td><td>1.26</td><td>1.446x</td><td>0.633x</td></tr>
</tbody>
</table>

### 表 6：并入新版 `V3.3 (S1 C_sec_lead_125)` 四策略（`Merged_V33_C125`，`Mode B` 主口径）

<table>
<thead><tr><th>方案</th><th>窗口</th><th>总笔数</th><th>S2 笔数</th><th>倍数</th><th>CAGR%</th><th>MDD%</th><th>Sharpe</th><th>Calmar(卡尔玛)</th><th>胜率%</th><th>盈亏比</th><th>去Top1</th><th>去Top3</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>53</td><td>31</td><td>5.342x</td><td>51.97%</td><td>-59.25%</td><td>0.94</td><td>0.88</td><td>60.4%</td><td>1.40</td><td>2.715x</td><td>1.115x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>6.479x</td><td>166.68%</td><td>-54.18%</td><td>1.60</td><td>3.08</td><td>54.5%</td><td>2.16</td><td>3.495x</td><td>1.301x</td></tr>
<tr><td></td><td>5Y</td><td>65</td><td>34</td><td>47.116x</td><td>119.34%</td><td>-54.18%</td><td>1.42</td><td>2.20</td><td>58.5%</td><td>2.11</td><td>23.948x</td><td>7.410x</td></tr>
<tr><td></td><td>6Y</td><td>86</td><td>51</td><td>34.612x</td><td>82.17%</td><td>-59.25%</td><td>1.17</td><td>1.39</td><td>58.1%</td><td>1.67</td><td>17.592x</td><td>5.443x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>54</td><td>31</td><td>9.174x</td><td>73.94%</td><td>-59.20%</td><td>1.12</td><td>1.25</td><td>63.0%</td><td>1.42</td><td>4.663x</td><td>1.914x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>15.624x</td><td>323.33%</td><td>-61.11%</td><td>2.07</td><td>5.29</td><td>54.5%</td><td>2.63</td><td>7.276x</td><td>2.330x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>210.796x</td><td>197.70%</td><td>-61.11%</td><td>1.79</td><td>3.24</td><td>60.6%</td><td>2.36</td><td>98.164x</td><td>26.917x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>143.338x</td><td>131.70%</td><td>-61.11%</td><td>1.46</td><td>2.16</td><td>59.8%</td><td>1.85</td><td>66.750x</td><td>18.303x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (91)</td><td>IS</td><td>52</td><td>30</td><td>2.996x</td><td>31.53%</td><td>-59.20%</td><td>0.74</td><td>0.53</td><td>55.8%</td><td>1.42</td><td>1.523x</td><td>0.564x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>15.624x</td><td>323.33%</td><td>-61.11%</td><td>2.07</td><td>5.29</td><td>54.5%</td><td>2.63</td><td>7.276x</td><td>2.330x</td></tr>
<tr><td></td><td>5Y</td><td>64</td><td>33</td><td>68.846x</td><td>136.97%</td><td>-61.11%</td><td>1.49</td><td>2.24</td><td>54.7%</td><td>2.42</td><td>32.060x</td><td>8.791x</td></tr>
<tr><td></td><td>6Y</td><td>85</td><td>50</td><td>46.814x</td><td>91.73%</td><td>-61.11%</td><td>1.22</td><td>1.50</td><td>55.3%</td><td>1.88</td><td>21.800x</td><td>5.978x</td></tr>
<tr><td>D4 冷门一票否决 rk<=35 (89)</td><td>IS</td><td>54</td><td>31</td><td>9.825x</td><td>76.94%</td><td>-56.08%</td><td>1.15</td><td>1.37</td><td>63.0%</td><td>1.46</td><td>4.994x</td><td>2.050x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>15.624x</td><td>323.33%</td><td>-61.11%</td><td>2.07</td><td>5.29</td><td>54.5%</td><td>2.63</td><td>7.276x</td><td>2.330x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>193.887x</td><td>192.67%</td><td>-61.11%</td><td>1.77</td><td>3.15</td><td>59.1%</td><td>2.47</td><td>90.289x</td><td>24.758x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>153.515x</td><td>134.40%</td><td>-61.11%</td><td>1.48</td><td>2.20</td><td>59.8%</td><td>1.87</td><td>71.489x</td><td>19.603x</td></tr>
<tr><td>A1 sw2_el 进总分 (95)</td><td>IS</td><td>54</td><td>31</td><td>12.560x</td><td>88.13%</td><td>-49.73%</td><td>1.24</td><td>1.77</td><td>61.1%</td><td>1.62</td><td>6.384x</td><td>2.477x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>5.581x</td><td>146.59%</td><td>-65.93%</td><td>1.47</td><td>2.22</td><td>57.6%</td><td>1.72</td><td>3.011x</td><td>1.081x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>76.861x</td><td>142.35%</td><td>-65.93%</td><td>1.53</td><td>2.16</td><td>62.1%</td><td>1.79</td><td>39.066x</td><td>12.509x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>70.092x</td><td>105.28%</td><td>-65.93%</td><td>1.32</td><td>1.60</td><td>59.8%</td><td>1.65</td><td>35.626x</td><td>11.408x</td></tr>
<tr><td>A2 申万子项进总分 (99)</td><td>IS</td><td>53</td><td>31</td><td>5.360x</td><td>52.09%</td><td>-51.72%</td><td>0.94</td><td>1.01</td><td>52.8%</td><td>1.87</td><td>2.724x</td><td>1.010x</td></tr>
<tr><td></td><td>OOS</td><td>32</td><td>19</td><td>11.138x</td><td>254.42%</td><td>-62.14%</td><td>1.93</td><td>4.09</td><td>59.4%</td><td>2.15</td><td>5.187x</td><td>1.661x</td></tr>
<tr><td></td><td>5Y</td><td>64</td><td>33</td><td>59.833x</td><td>130.29%</td><td>-62.14%</td><td>1.48</td><td>2.10</td><td>56.2%</td><td>2.26</td><td>27.863x</td><td>7.640x</td></tr>
<tr><td></td><td>6Y</td><td>85</td><td>50</td><td>59.696x</td><td>99.78%</td><td>-62.14%</td><td>1.29</td><td>1.61</td><td>55.3%</td><td>2.03</td><td>27.799x</td><td>7.623x</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>54</td><td>31</td><td>11.466x</td><td>83.90%</td><td>-53.66%</td><td>1.21</td><td>1.56</td><td>50.0%</td><td>2.60</td><td>5.828x</td><td>2.393x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>3.764x</td><td>100.54%</td><td>-60.92%</td><td>1.26</td><td>1.65</td><td>51.5%</td><td>2.05</td><td>2.234x</td><td>0.892x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>34.164x</td><td>105.43%</td><td>-60.92%</td><td>1.34</td><td>1.73</td><td>53.0%</td><td>2.32</td><td>17.364x</td><td>6.218x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>43.158x</td><td>89.11%</td><td>-60.92%</td><td>1.22</td><td>1.46</td><td>50.6%</td><td>2.35</td><td>21.936x</td><td>7.854x</td></tr>
<tr><td>B2 新轮动 Top10 (97)</td><td>IS</td><td>54</td><td>31</td><td>9.877x</td><td>77.18%</td><td>-53.66%</td><td>1.18</td><td>1.44</td><td>53.7%</td><td>2.17</td><td>5.020x</td><td>2.061x</td></tr>
<tr><td></td><td>OOS</td><td>32</td><td>19</td><td>2.572x</td><td>64.19%</td><td>-57.28%</td><td>1.01</td><td>1.12</td><td>50.0%</td><td>1.93</td><td>1.527x</td><td>0.666x</td></tr>
<tr><td></td><td>5Y</td><td>65</td><td>33</td><td>16.535x</td><td>77.18%</td><td>-57.28%</td><td>1.16</td><td>1.35</td><td>53.8%</td><td>2.05</td><td>8.404x</td><td>3.009x</td></tr>
<tr><td></td><td>6Y</td><td>86</td><td>50</td><td>25.402x</td><td>72.88%</td><td>-57.28%</td><td>1.12</td><td>1.27</td><td>52.3%</td><td>2.06</td><td>12.911x</td><td>4.623x</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>54</td><td>31</td><td>10.106x</td><td>78.19%</td><td>-51.72%</td><td>1.18</td><td>1.51</td><td>57.4%</td><td>1.90</td><td>5.137x</td><td>2.109x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>3.421x</td><td>90.71%</td><td>-67.21%</td><td>1.19</td><td>1.35</td><td>48.5%</td><td>2.14</td><td>1.846x</td><td>0.723x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>23.267x</td><td>89.95%</td><td>-67.21%</td><td>1.24</td><td>1.34</td><td>53.0%</td><td>2.16</td><td>11.826x</td><td>3.787x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>34.568x</td><td>82.13%</td><td>-67.21%</td><td>1.18</td><td>1.22</td><td>54.0%</td><td>1.95</td><td>17.570x</td><td>5.626x</td></tr>
<tr><td>C2 纯宽主线门 Top15 (89)</td><td>IS</td><td>53</td><td>31</td><td>6.298x</td><td>58.34%</td><td>-55.36%</td><td>0.99</td><td>1.05</td><td>58.5%</td><td>1.53</td><td>3.201x</td><td>1.186x</td></tr>
<tr><td></td><td>OOS</td><td>32</td><td>22</td><td>0.740x</td><td>-14.59%</td><td>-73.59%</td><td>0.15</td><td>-0.20</td><td>40.6%</td><td>1.75</td><td>0.399x</td><td>0.160x</td></tr>
<tr><td></td><td>5Y</td><td>64</td><td>36</td><td>5.971x</td><td>43.95%</td><td>-74.65%</td><td>0.86</td><td>0.59</td><td>48.4%</td><td>1.98</td><td>3.035x</td><td>0.988x</td></tr>
<tr><td></td><td>6Y</td><td>85</td><td>53</td><td>4.663x</td><td>29.77%</td><td>-74.65%</td><td>0.72</td><td>0.40</td><td>51.8%</td><td>1.55</td><td>2.370x</td><td>0.771x</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 门 (91)</td><td>IS</td><td>53</td><td>30</td><td>5.295x</td><td>51.63%</td><td>-49.06%</td><td>0.95</td><td>1.05</td><td>62.3%</td><td>1.26</td><td>2.691x</td><td>1.105x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>5.022x</td><td>133.31%</td><td>-54.18%</td><td>1.42</td><td>2.46</td><td>57.6%</td><td>1.86</td><td>2.709x</td><td>1.064x</td></tr>
<tr><td></td><td>5Y</td><td>65</td><td>34</td><td>19.639x</td><td>83.50%</td><td>-54.18%</td><td>1.18</td><td>1.54</td><td>58.5%</td><td>1.79</td><td>9.982x</td><td>3.249x</td></tr>
<tr><td></td><td>6Y</td><td>86</td><td>50</td><td>26.595x</td><td>74.23%</td><td>-54.18%</td><td>1.12</td><td>1.37</td><td>60.5%</td><td>1.47</td><td>13.517x</td><td>4.399x</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 龙头 (103)</td><td>IS</td><td>52</td><td>29</td><td>4.733x</td><td>47.44%</td><td>-55.41%</td><td>0.89</td><td>0.86</td><td>59.6%</td><td>1.33</td><td>2.406x</td><td>0.892x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>7.607x</td><td>190.12%</td><td>-49.56%</td><td>1.67</td><td>3.84</td><td>57.6%</td><td>2.12</td><td>4.104x</td><td>1.611x</td></tr>
<tr><td></td><td>5Y</td><td>64</td><td>33</td><td>27.401x</td><td>96.39%</td><td>-55.41%</td><td>1.25</td><td>1.74</td><td>56.2%</td><td>2.00</td><td>13.927x</td><td>4.533x</td></tr>
<tr><td></td><td>6Y</td><td>85</td><td>49</td><td>36.000x</td><td>83.39%</td><td>-55.41%</td><td>1.17</td><td>1.51</td><td>58.8%</td><td>1.60</td><td>18.298x</td><td>5.955x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>54</td><td>31</td><td>14.210x</td><td>94.02%</td><td>-53.09%</td><td>1.27</td><td>1.77</td><td>61.1%</td><td>1.64</td><td>7.222x</td><td>2.803x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>3.778x</td><td>100.93%</td><td>-65.93%</td><td>1.24</td><td>1.53</td><td>48.5%</td><td>2.19</td><td>2.038x</td><td>0.732x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>50.957x</td><td>122.87%</td><td>-65.93%</td><td>1.43</td><td>1.86</td><td>57.6%</td><td>2.01</td><td>25.900x</td><td>8.293x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>53.686x</td><td>96.22%</td><td>-65.93%</td><td>1.26</td><td>1.46</td><td>56.3%</td><td>1.82</td><td>27.287x</td><td>8.737x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (97)</td><td>IS</td><td>54</td><td>31</td><td>13.794x</td><td>92.59%</td><td>-53.09%</td><td>1.26</td><td>1.74</td><td>61.1%</td><td>1.63</td><td>7.011x</td><td>2.721x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>3.778x</td><td>100.93%</td><td>-65.93%</td><td>1.24</td><td>1.53</td><td>48.5%</td><td>2.19</td><td>2.038x</td><td>0.732x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>49.467x</td><td>121.53%</td><td>-65.93%</td><td>1.42</td><td>1.84</td><td>57.6%</td><td>2.00</td><td>25.142x</td><td>8.051x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>52.117x</td><td>95.24%</td><td>-65.93%</td><td>1.25</td><td>1.44</td><td>56.3%</td><td>1.81</td><td>26.489x</td><td>8.482x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>53</td><td>31</td><td>13.977x</td><td>93.22%</td><td>-53.66%</td><td>1.28</td><td>1.74</td><td>54.7%</td><td>2.01</td><td>7.104x</td><td>2.633x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>8.881x</td><td>214.69%</td><td>-47.56%</td><td>1.82</td><td>4.51</td><td>60.6%</td><td>2.06</td><td>4.791x</td><td>1.877x</td></tr>
<tr><td></td><td>5Y</td><td>65</td><td>34</td><td>29.959x</td><td>100.00%</td><td>-53.66%</td><td>1.29</td><td>1.86</td><td>55.4%</td><td>2.07</td><td>15.227x</td><td>4.876x</td></tr>
<tr><td></td><td>6Y</td><td>86</td><td>51</td><td>124.131x</td><td>126.13%</td><td>-53.66%</td><td>1.46</td><td>2.35</td><td>57.0%</td><td>2.03</td><td>63.092x</td><td>20.203x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (99)</td><td>IS</td><td>54</td><td>31</td><td>16.687x</td><td>101.97%</td><td>-53.66%</td><td>1.35</td><td>1.90</td><td>55.6%</td><td>2.07</td><td>8.481x</td><td>3.291x</td></tr>
<tr><td></td><td>OOS</td><td>33</td><td>20</td><td>8.881x</td><td>214.69%</td><td>-47.56%</td><td>1.82</td><td>4.51</td><td>60.6%</td><td>2.06</td><td>4.791x</td><td>1.877x</td></tr>
<tr><td></td><td>5Y</td><td>66</td><td>34</td><td>40.941x</td><td>113.15%</td><td>-53.66%</td><td>1.39</td><td>2.11</td><td>57.6%</td><td>2.02</td><td>20.809x</td><td>6.663x</td></tr>
<tr><td></td><td>6Y</td><td>87</td><td>51</td><td>148.197x</td><td>133.01%</td><td>-53.66%</td><td>1.51</td><td>2.48</td><td>57.5%</td><td>2.08</td><td>75.324x</td><td>24.119x</td></tr>
</tbody>
</table>

### 表 7：并入 `V3.2 Bundle` 与 `V3.3 C125` `Mode A` 参考口径汇总

**V3.2 Bundle `Mode A`：**

<table>
<thead><tr><th>方案</th><th>窗口</th><th>总笔数</th><th>S2 笔数</th><th>倍数</th><th>CAGR%</th><th>MDD%</th><th>Sharpe</th><th>Calmar(卡尔玛)</th><th>胜率%</th><th>盈亏比</th><th>去Top1</th><th>去Top3</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>113</td><td>69</td><td>1.37e+06x</td><td>3310.25%</td><td>-24.36%</td><td>4.90</td><td>135.90</td><td>82.3%</td><td>6.79</td><td>6.99e+05x</td><td>2.21e+05x</td></tr>
<tr><td></td><td>OOS</td><td>64</td><td>38</td><td>3609.083x</td><td>7269.54%</td><td>-19.27%</td><td>5.51</td><td>377.32</td><td>76.6%</td><td>6.41</td><td>1904.182x</td><td>658.580x</td></tr>
<tr><td></td><td>5Y</td><td>134</td><td>75</td><td>8.36e+07x</td><td>4021.89%</td><td>-19.27%</td><td>5.02</td><td>208.76</td><td>80.6%</td><td>8.07</td><td>4.26e+07x</td><td>1.20e+07x</td></tr>
<tr><td></td><td>6Y</td><td>177</td><td>107</td><td>4.95e+09x</td><td>4271.91%</td><td>-24.36%</td><td>5.10</td><td>175.37</td><td>80.2%</td><td>6.57</td><td>2.52e+09x</td><td>7.14e+08x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>116</td><td>74</td><td>1.21e+06x</td><td>3204.27%</td><td>-17.91%</td><td>4.95</td><td>178.96</td><td>80.2%</td><td>6.38</td><td>6.50e+05x</td><td>2.32e+05x</td></tr>
<tr><td></td><td>OOS</td><td>61</td><td>37</td><td>1274.260x</td><td>4166.70%</td><td>-17.66%</td><td>5.20</td><td>235.97</td><td>73.8%</td><td>5.51</td><td>700.323x</td><td>321.277x</td></tr>
<tr><td></td><td>5Y</td><td>129</td><td>73</td><td>2.50e+07x</td><td>3123.52%</td><td>-17.91%</td><td>4.89</td><td>174.45</td><td>78.3%</td><td>7.16</td><td>1.35e+07x</td><td>4.37e+06x</td></tr>
<tr><td></td><td>6Y</td><td>177</td><td>111</td><td>1.54e+09x</td><td>3488.10%</td><td>-17.91%</td><td>5.03</td><td>194.81</td><td>78.0%</td><td>5.93</td><td>8.29e+08x</td><td>2.69e+08x</td></tr>
<tr><td>A1 sw2_el 进总分 (95)</td><td>IS</td><td>103</td><td>65</td><td>8.66e+05x</td><td>2939.64%</td><td>-18.75%</td><td>4.84</td><td>156.74</td><td>84.5%</td><td>6.63</td><td>4.66e+05x</td><td>1.66e+05x</td></tr>
<tr><td></td><td>OOS</td><td>66</td><td>40</td><td>3207.948x</td><td>6827.54%</td><td>-19.66%</td><td>5.27</td><td>347.29</td><td>69.7%</td><td>6.08</td><td>1314.463x</td><td>475.615x</td></tr>
<tr><td></td><td>5Y</td><td>131</td><td>76</td><td>5.93e+07x</td><td>3742.94%</td><td>-19.66%</td><td>4.90</td><td>190.39</td><td>76.3%</td><td>6.60</td><td>2.43e+07x</td><td>7.72e+06x</td></tr>
<tr><td></td><td>6Y</td><td>169</td><td>105</td><td>2.78e+09x</td><td>3864.19%</td><td>-19.66%</td><td>4.98</td><td>196.56</td><td>78.7%</td><td>6.02</td><td>1.14e+09x</td><td>3.62e+08x</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>117</td><td>78</td><td>6.70e+05x</td><td>2751.63%</td><td>-20.67%</td><td>4.86</td><td>133.15</td><td>86.3%</td><td>6.49</td><td>3.85e+05x</td><td>1.37e+05x</td></tr>
<tr><td></td><td>OOS</td><td>60</td><td>37</td><td>865.820x</td><td>3383.29%</td><td>-17.66%</td><td>5.06</td><td>191.60</td><td>81.7%</td><td>4.91</td><td>514.019x</td><td>223.944x</td></tr>
<tr><td></td><td>5Y</td><td>137</td><td>84</td><td>1.10e+07x</td><td>2627.82%</td><td>-20.67%</td><td>4.74</td><td>127.16</td><td>83.9%</td><td>5.76</td><td>6.34e+06x</td><td>2.23e+06x</td></tr>
<tr><td></td><td>6Y</td><td>177</td><td>115</td><td>5.81e+08x</td><td>2941.63%</td><td>-20.67%</td><td>4.92</td><td>142.35</td><td>84.7%</td><td>5.72</td><td>3.34e+08x</td><td>1.17e+08x</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>110</td><td>73</td><td>8.82e+05x</td><td>2953.77%</td><td>-20.67%</td><td>4.90</td><td>142.93</td><td>89.1%</td><td>8.39</td><td>5.07e+05x</td><td>1.81e+05x</td></tr>
<tr><td></td><td>OOS</td><td>66</td><td>42</td><td>718.269x</td><td>3057.88%</td><td>-17.66%</td><td>4.82</td><td>173.17</td><td>72.7%</td><td>5.57</td><td>426.421x</td><td>174.999x</td></tr>
<tr><td></td><td>5Y</td><td>139</td><td>86</td><td>1.32e+07x</td><td>2731.46%</td><td>-20.67%</td><td>4.73</td><td>132.18</td><td>81.3%</td><td>6.65</td><td>7.61e+06x</td><td>2.67e+06x</td></tr>
<tr><td></td><td>6Y</td><td>176</td><td>115</td><td>6.34e+08x</td><td>2986.95%</td><td>-20.67%</td><td>4.87</td><td>144.54</td><td>83.0%</td><td>6.43</td><td>3.64e+08x</td><td>1.28e+08x</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 门 (91)</td><td>IS</td><td>109</td><td>68</td><td>1.04e+06x</td><td>3085.32%</td><td>-17.91%</td><td>4.84</td><td>172.31</td><td>84.4%</td><td>7.20</td><td>5.62e+05x</td><td>1.91e+05x</td></tr>
<tr><td></td><td>OOS</td><td>62</td><td>39</td><td>1375.207x</td><td>4340.92%</td><td>-19.27%</td><td>4.92</td><td>225.31</td><td>75.8%</td><td>4.99</td><td>725.571x</td><td>237.268x</td></tr>
<tr><td></td><td>5Y</td><td>132</td><td>78</td><td>2.80e+07x</td><td>3197.99%</td><td>-19.27%</td><td>4.73</td><td>165.99</td><td>80.3%</td><td>6.56</td><td>1.48e+07x</td><td>4.23e+06x</td></tr>
<tr><td></td><td>6Y</td><td>171</td><td>107</td><td>1.44e+09x</td><td>3445.51%</td><td>-19.27%</td><td>4.86</td><td>178.84</td><td>81.3%</td><td>5.93</td><td>7.58e+08x</td><td>2.17e+08x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>108</td><td>70</td><td>3.44e+06x</td><td>4189.11%</td><td>-17.91%</td><td>5.13</td><td>233.96</td><td>89.8%</td><td>8.18</td><td>1.85e+06x</td><td>6.28e+05x</td></tr>
<tr><td></td><td>OOS</td><td>65</td><td>39</td><td>3943.032x</td><td>7619.97%</td><td>-19.66%</td><td>5.47</td><td>387.60</td><td>73.8%</td><td>7.11</td><td>2340.893x</td><td>870.283x</td></tr>
<tr><td></td><td>5Y</td><td>134</td><td>80</td><td>2.57e+08x</td><td>5082.51%</td><td>-19.66%</td><td>5.17</td><td>258.53</td><td>81.3%</td><td>8.57</td><td>1.38e+08x</td><td>4.69e+07x</td></tr>
<tr><td></td><td>6Y</td><td>173</td><td>109</td><td>1.36e+10x</td><td>5083.86%</td><td>-19.66%</td><td>5.24</td><td>258.60</td><td>83.8%</td><td>7.24</td><td>7.29e+09x</td><td>2.48e+09x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>112</td><td>73</td><td>5.86e+05x</td><td>2657.01%</td><td>-17.91%</td><td>4.81</td><td>148.39</td><td>85.7%</td><td>6.13</td><td>3.37e+05x</td><td>1.17e+05x</td></tr>
<tr><td></td><td>OOS</td><td>61</td><td>37</td><td>1016.469x</td><td>3689.32%</td><td>-22.75%</td><td>4.92</td><td>162.20</td><td>72.1%</td><td>6.11</td><td>589.469x</td><td>223.271x</td></tr>
<tr><td></td><td>5Y</td><td>134</td><td>81</td><td>8.24e+06x</td><td>2470.33%</td><td>-22.75%</td><td>4.58</td><td>108.61</td><td>76.9%</td><td>6.40</td><td>4.74e+06x</td><td>1.61e+06x</td></tr>
<tr><td></td><td>6Y</td><td>173</td><td>110</td><td>5.95e+08x</td><td>2954.68%</td><td>-22.75%</td><td>4.84</td><td>129.90</td><td>80.9%</td><td>5.90</td><td>3.42e+08x</td><td>1.16e+08x</td></tr>
</tbody>
</table>

**V3.3 C125 `Mode A`：**

<table>
<thead><tr><th>方案</th><th>窗口</th><th>总笔数</th><th>S2 笔数</th><th>倍数</th><th>CAGR%</th><th>MDD%</th><th>Sharpe</th><th>Calmar(卡尔玛)</th><th>胜率%</th><th>盈亏比</th><th>去Top1</th><th>去Top3</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>107</td><td>64</td><td>1.28e+06x</td><td>3250.65%</td><td>-24.36%</td><td>4.84</td><td>133.45</td><td>81.3%</td><td>7.41</td><td>6.18e+05x</td><td>1.58e+05x</td></tr>
<tr><td></td><td>OOS</td><td>60</td><td>35</td><td>2944.374x</td><td>6522.67%</td><td>-19.27%</td><td>5.22</td><td>338.56</td><td>75.0%</td><td>6.66</td><td>1553.476x</td><td>507.130x</td></tr>
<tr><td></td><td>5Y</td><td>124</td><td>67</td><td>6.40e+07x</td><td>3804.40%</td><td>-20.00%</td><td>4.86</td><td>190.22</td><td>79.0%</td><td>8.77</td><td>3.09e+07x</td><td>7.92e+06x</td></tr>
<tr><td></td><td>6Y</td><td>167</td><td>99</td><td>3.77e+09x</td><td>4073.71%</td><td>-24.36%</td><td>4.96</td><td>167.24</td><td>79.0%</td><td>7.02</td><td>1.82e+09x</td><td>4.66e+08x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>107</td><td>66</td><td>5.33e+05x</td><td>2592.22%</td><td>-20.00%</td><td>4.67</td><td>129.61</td><td>81.3%</td><td>6.17</td><td>2.57e+05x</td><td>6.95e+04x</td></tr>
<tr><td></td><td>OOS</td><td>59</td><td>35</td><td>1586.309x</td><td>4686.63%</td><td>-17.08%</td><td>5.01</td><td>274.46</td><td>72.9%</td><td>6.11</td><td>871.823x</td><td>307.435x</td></tr>
<tr><td></td><td>5Y</td><td>121</td><td>67</td><td>2.04e+07x</td><td>2993.25%</td><td>-20.00%</td><td>4.69</td><td>149.66</td><td>78.5%</td><td>7.38</td><td>9.87e+06x</td><td>2.67e+06x</td></tr>
<tr><td></td><td>6Y</td><td>166</td><td>101</td><td>8.45e+08x</td><td>3141.00%</td><td>-20.00%</td><td>4.78</td><td>157.05</td><td>78.3%</td><td>6.04</td><td>4.08e+08x</td><td>1.10e+08x</td></tr>
<tr><td>A1 sw2_el 进总分 (95)</td><td>IS</td><td>98</td><td>60</td><td>8.44e+05x</td><td>2920.77%</td><td>-20.00%</td><td>4.83</td><td>146.04</td><td>83.7%</td><td>7.20</td><td>4.08e+05x</td><td>1.10e+05x</td></tr>
<tr><td></td><td>OOS</td><td>63</td><td>39</td><td>1382.369x</td><td>4353.05%</td><td>-19.66%</td><td>4.88</td><td>221.42</td><td>69.8%</td><td>5.52</td><td>820.683x</td><td>318.232x</td></tr>
<tr><td></td><td>5Y</td><td>123</td><td>70</td><td>2.49e+07x</td><td>3120.47%</td><td>-20.00%</td><td>4.73</td><td>156.02</td><td>75.6%</td><td>6.81</td><td>1.20e+07x</td><td>3.25e+06x</td></tr>
<tr><td></td><td>6Y</td><td>161</td><td>99</td><td>1.17e+09x</td><td>3323.35%</td><td>-20.00%</td><td>4.84</td><td>166.17</td><td>78.3%</td><td>6.14</td><td>5.64e+08x</td><td>1.52e+08x</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>108</td><td>70</td><td>7.53e+05x</td><td>2835.46%</td><td>-20.00%</td><td>4.83</td><td>141.77</td><td>87.0%</td><td>7.72</td><td>3.64e+05x</td><td>1.05e+05x</td></tr>
<tr><td></td><td>OOS</td><td>64</td><td>40</td><td>695.600x</td><td>3005.16%</td><td>-17.13%</td><td>5.06</td><td>175.48</td><td>78.1%</td><td>5.06</td><td>400.663x</td><td>174.558x</td></tr>
<tr><td></td><td>5Y</td><td>132</td><td>79</td><td>9.95e+06x</td><td>2571.20%</td><td>-20.00%</td><td>4.72</td><td>128.56</td><td>82.6%</td><td>6.53</td><td>4.81e+06x</td><td>1.39e+06x</td></tr>
<tr><td></td><td>6Y</td><td>172</td><td>110</td><td>5.24e+08x</td><td>2889.13%</td><td>-20.00%</td><td>4.90</td><td>144.46</td><td>83.7%</td><td>6.31</td><td>2.53e+08x</td><td>7.31e+07x</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>104</td><td>68</td><td>7.27e+05x</td><td>2809.54%</td><td>-20.00%</td><td>4.89</td><td>140.48</td><td>87.5%</td><td>9.32</td><td>3.51e+05x</td><td>1.01e+05x</td></tr>
<tr><td></td><td>OOS</td><td>63</td><td>41</td><td>758.187x</td><td>3148.83%</td><td>-20.23%</td><td>4.86</td><td>155.61</td><td>71.4%</td><td>6.04</td><td>436.713x</td><td>165.562x</td></tr>
<tr><td></td><td>5Y</td><td>130</td><td>80</td><td>1.15e+07x</td><td>2651.99%</td><td>-20.23%</td><td>4.74</td><td>131.06</td><td>79.2%</td><td>7.54</td><td>5.57e+06x</td><td>1.61e+06x</td></tr>
<tr><td></td><td>6Y</td><td>167</td><td>109</td><td>5.51e+08x</td><td>2914.86%</td><td>-20.23%</td><td>4.88</td><td>144.05</td><td>81.4%</td><td>7.09</td><td>2.66e+08x</td><td>7.69e+07x</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 门 (91)</td><td>IS</td><td>96</td><td>59</td><td>7.69e+05x</td><td>2851.27%</td><td>-20.00%</td><td>4.67</td><td>142.56</td><td>84.4%</td><td>8.82</td><td>3.72e+05x</td><td>1.00e+05x</td></tr>
<tr><td></td><td>OOS</td><td>61</td><td>39</td><td>1383.352x</td><td>4354.71%</td><td>-19.27%</td><td>4.80</td><td>226.03</td><td>77.0%</td><td>5.05</td><td>729.868x</td><td>230.868x</td></tr>
<tr><td></td><td>5Y</td><td>123</td><td>71</td><td>2.77e+07x</td><td>3191.05%</td><td>-20.00%</td><td>4.63</td><td>159.55</td><td>79.7%</td><td>7.36</td><td>1.34e+07x</td><td>3.55e+06x</td></tr>
<tr><td></td><td>6Y</td><td>157</td><td>98</td><td>1.06e+09x</td><td>3270.18%</td><td>-20.00%</td><td>4.71</td><td>163.51</td><td>81.5%</td><td>6.65</td><td>5.14e+08x</td><td>1.36e+08x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>99</td><td>65</td><td>4.24e+06x</td><td>4419.60%</td><td>-21.96%</td><td>5.11</td><td>201.23</td><td>89.9%</td><td>6.78</td><td>2.05e+06x</td><td>5.53e+05x</td></tr>
<tr><td></td><td>OOS</td><td>65</td><td>39</td><td>3215.292x</td><td>6835.86%</td><td>-19.66%</td><td>5.34</td><td>347.72</td><td>75.4%</td><td>6.93</td><td>1908.849x</td><td>709.661x</td></tr>
<tr><td></td><td>5Y</td><td>128</td><td>75</td><td>2.49e+08x</td><td>5049.00%</td><td>-20.00%</td><td>5.14</td><td>252.45</td><td>82.8%</td><td>8.64</td><td>1.20e+08x</td><td>3.25e+07x</td></tr>
<tr><td></td><td>6Y</td><td>164</td><td>104</td><td>1.36e+10x</td><td>5088.74%</td><td>-21.96%</td><td>5.18</td><td>231.70</td><td>84.1%</td><td>6.98</td><td>6.59e+09x</td><td>1.78e+09x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>103</td><td>64</td><td>1.13e+06x</td><td>3149.63%</td><td>-20.00%</td><td>4.95</td><td>157.48</td><td>88.3%</td><td>6.40</td><td>5.47e+05x</td><td>1.58e+05x</td></tr>
<tr><td></td><td>OOS</td><td>60</td><td>37</td><td>2129.104x</td><td>5486.28%</td><td>-22.75%</td><td>5.25</td><td>241.20</td><td>73.3%</td><td>6.89</td><td>1226.356x</td><td>422.216x</td></tr>
<tr><td></td><td>5Y</td><td>124</td><td>72</td><td>3.33e+07x</td><td>3317.73%</td><td>-22.75%</td><td>4.84</td><td>145.86</td><td>79.0%</td><td>7.19</td><td>1.61e+07x</td><td>4.65e+06x</td></tr>
<tr><td></td><td>6Y</td><td>163</td><td>101</td><td>2.41e+09x</td><td>3769.78%</td><td>-22.75%</td><td>5.05</td><td>165.74</td><td>82.8%</td><td>6.43</td><td>1.16e+09x</td><td>3.36e+08x</td></tr>
</tbody>
</table>

## 三、纯申万 `sw2` 两阶段 vs 本地 `KPL PIT（点时点）` 双轨 vs `S3` 碰撞检验

1. **纯申万两阶段（B 类新轮动与 C 类宽主线）全面跑输**：无论是强调近 `1 至 5` 日新轮动、规避 `S3` 加速的 `B_top10_antiS3_95`（`OOS` 单腿 `1.505x`、`V3.2` `1.484x`、`V3.3` `3.764x`），还是模仿 `S1` 宽主线选股的 `C_top14_97`（`OOS` 单腿 `1.827x`、`V3.2` `0.949x`、`V3.3` `3.421x`），均被现行 `S2_ORIG`（`OOS` 单腿 `3.977x`、`V3.2` `5.753x`、`V3.3` `6.479x`）压制。
2. **纯 `KPL` 题材单轨（E1 类）出现跨期倒挂**：`E1_pure_top8_91` 仅在 `OOS` 单腿勉强打平 `S2_ORIG`（`3.985x` 对 `3.977x`），但 `IS` 仅 `1.969x`（落后原版 `-42.6%`）且并入 `V3.3` `OOS` 为 `5.022x` 仍逊于原版 `6.479x`。`E1_kpl_top8_103` 在 `IS` 单腿更惨跌至 `0.729x`。
3. **双轨协同（`E2 / E3`）的真实表现拆解**：`E3_dual_rot_101` 将 `S2` 与 `S3` 同申万板块碰撞率压至全场最低 `4.0%`（原版 `IS 6.5% / OOS 11.3%`），且在 `V3.3` 下把全周期 `6Y` 推高至 `124.131x`（`OOS 8.881x`）；但剥离 `V3.3` 档位耦合后，其单腿 `OOS` 仅为 `1.735x`（回撤 `-73.05%`）、并入 `V3.2 Bundle` 为 `1.950x`、并入 `V3.2 ProdS1` 为 `0.305x`，属于高度依赖特定日历槽位对接的脆弱超额。

### 表 8：`S3 主升浪` 板块重叠与 `V3.3` 补位贡献审计

<table>
<thead><tr><th>方案</th><th>窗口</th><th>S3 活跃日</th><th>同日双发</th><th>同申万板块率</th><th>同股票次数</th><th>V3.3 实发 S2 笔</th><th>非 S3 板块 S2 笔</th><th>V3.3 S2 胜率</th><th>V3.3 S2 均赚</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>106</td><td>77</td><td>6.5%</td><td>1</td><td>31</td><td>24</td><td>51.6%</td><td>-0.59%</td></tr>
<tr><td>ORIG S2_ROT1 (91)</td><td>OOS</td><td>63</td><td>53</td><td>11.3%</td><td>1</td><td>20</td><td>16</td><td>55.0%</td><td>+10.69%</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>106</td><td>81</td><td>6.2%</td><td>1</td><td>31</td><td>24</td><td>54.8%</td><td>+0.96%</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>OOS</td><td>63</td><td>54</td><td>11.1%</td><td>1</td><td>20</td><td>18</td><td>55.0%</td><td>+17.89%</td></tr>
<tr><td>A1 sw2_el 进总分 (95)</td><td>IS</td><td>106</td><td>81</td><td>8.6%</td><td>0</td><td>31</td><td>24</td><td>51.6%</td><td>+2.36%</td></tr>
<tr><td>A1 sw2_el 进总分 (95)</td><td>OOS</td><td>63</td><td>55</td><td>9.1%</td><td>1</td><td>20</td><td>17</td><td>60.0%</td><td>+10.91%</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>106</td><td>81</td><td>2.5%</td><td>0</td><td>31</td><td>25</td><td>32.3%</td><td>+1.13%</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>OOS</td><td>63</td><td>53</td><td>1.9%</td><td>0</td><td>20</td><td>18</td><td>50.0%</td><td>+8.16%</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>106</td><td>82</td><td>6.1%</td><td>0</td><td>31</td><td>26</td><td>45.2%</td><td>+0.88%</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>OOS</td><td>63</td><td>55</td><td>12.7%</td><td>1</td><td>20</td><td>17</td><td>45.0%</td><td>+7.82%</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 门 (91)</td><td>IS</td><td>106</td><td>70</td><td>5.7%</td><td>1</td><td>30</td><td>24</td><td>56.7%</td><td>+0.38%</td></tr>
<tr><td>E1 纯 KPL 题材 Top8 门 (91)</td><td>OOS</td><td>63</td><td>51</td><td>9.8%</td><td>1</td><td>20</td><td>15</td><td>60.0%</td><td>+9.27%</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>106</td><td>79</td><td>8.9%</td><td>0</td><td>31</td><td>25</td><td>51.6%</td><td>+2.94%</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>OOS</td><td>63</td><td>55</td><td>9.1%</td><td>1</td><td>20</td><td>16</td><td>45.0%</td><td>+8.53%</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>106</td><td>75</td><td>4.0%</td><td>2</td><td>31</td><td>26</td><td>48.4%</td><td>+5.19%</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>OOS</td><td>63</td><td>50</td><td>4.0%</td><td>0</td><td>20</td><td>18</td><td>65.0%</td><td>+13.01%</td></tr>
</tbody>
</table>

## 四、`OOS` 失效根因深度复盘：为何 `S1` 两阶段大成功而 `S2` 必须保留原版？

### 表 9：`IS` 与 `OOS` `PASS_91` 合格样本前瞻收益的截面翻转

<table>
<thead><tr><th>截面子池（sc_orig >= 91 且通过避雷）</th><th>IS 笔数</th><th>IS 10日均赚</th><th>IS 10日胜率</th><th>IS MFE10</th><th>OOS 笔数</th><th>OOS 10日均赚</th><th>OOS 10日胜率</th><th>OOS MFE10</th></tr></thead>
<tbody>
<tr><td>全量 PASS_91</td><td>2016</td><td>-0.05%</td><td>40.8%</td><td>15.84%</td><td>2011</td><td>+0.97%</td><td>42.5%</td><td>17.09%</td></tr>
<tr><td>申万 Top15 (sw2_rk_el <= 15)</td><td>1030</td><td>+0.55%</td><td>43.3%</td><td>16.43%</td><td>787</td><td>-0.00%</td><td>40.7%</td><td>17.57%</td></tr>
<tr><td>申万 16 至 30 名 (二线蓄势)</td><td>415</td><td>+0.20%</td><td>38.1%</td><td>16.07%</td><td>498</td><td>+3.59%</td><td>48.4%</td><td>18.20%</td></tr>
<tr><td>申万冷门 (sw2_rk_el > 30)</td><td>571</td><td>-1.31%</td><td>38.2%</td><td>14.62%</td><td>726</td><td>+0.21%</td><td>40.5%</td><td>15.81%</td></tr>
<tr><td>双热共振 (sw2<=15 且 kpl_5d<=8)</td><td>768</td><td>+1.15%</td><td>44.3%</td><td>17.42%</td><td>647</td><td>-0.87%</td><td>38.6%</td><td>17.44%</td></tr>
<tr><td>申万热但非 KPL 热门 (kpl > 8)</td><td>262</td><td>-1.21%</td><td>40.5%</td><td>13.53%</td><td>140</td><td>+4.00%</td><td>50.0%</td><td>18.14%</td></tr>
<tr><td>非 KPL 热门总池 (kpl_5d > 8)</td><td>677</td><td>-0.95%</td><td>40.2%</td><td>14.07%</td><td>556</td><td>+2.22%</td><td>45.5%</td><td>16.20%</td></tr>
</tbody>
</table>

1. **大样本结构与物理机制对比**：`政策 V3 (S1)` 的成功源于它捕捉 `40` 日政策深跌出清拐点，出清后的宏观或政策催化需要申万二级板块整体资金（`sw2_inst_l3`）先于个股筑底才能走出一波趋势主升。反观 `轮动 V3 (S2)` 捕捉的是 `4 至 10` 日快速轮动，当个股在 `2025 至 2026` 量化轮动市中同时冲上申万 `Top 15` 与开盘啦 `Top 8` 时，往往已是短线博弈最拥挤的时刻，虽然 `10` 日内仍能冲出 `17.44%` 的日内极值（故 `Mode A` 亮眼），但在固定第 `10` 日开盘退出的 `Mode B` 口径下反而出现 `-0.87%` 的回撤均值回归。
2. **个股强形态先于申万指数启动**：拆解 `S2_ORIG` 在 `OOS` 的 `28` 笔成交，核心大赚头功几乎全部来自板块尚未进入 `Top 15` 的早期轮动股，例如 `2025/12/24` 信维通信（`+74.35%`，当日 `sw2_rk_el = 42` 且 `kpl = 999`）、`2025/11/06` 华盛锂电（`+48.83%`，`sw2_rk_el = 61`）、`2025/02/11` 长盛轴承（`+54.09%`，`sw2_rk_el = 24`，而 `E2` 当日把高热软件开发股鼎捷数智排在其前反而亏 `-6.43%`）与 `2026/04/10` 光智科技（`+45.68%`，`kpl_5d = 9`）。
3. **剔除 `D1_cold30` 在 `V3.3 OOS` 的单日错位假象**：`D1_cold30` 在 `V3.3 OOS` 看似 `15.624x`，实则单腿、并入 `V3.2 Bundle` 与 `V3.2 ProdS1` 全数跑输原版。唯一差异仅是 `2025/10/30` 剔除科大国创（`-12.61%`）后空仓顺延 1 日至 `2025/10/31` 买到海科新源（`+114.74%`），属单一日历相位巧合，不具备统计可迁移性。

## 五、Playbook 六门禁红队审计结果

### Gate 1：全样本滑点压力测试（`0 / 30 / 60 / 120 bps`，`Mode B`）

**单腿 `Standalone_S2`：**

<table>
<thead><tr><th>方案</th><th>窗口</th><th>0 bps</th><th>30 bps</th><th>60 bps</th><th>120 bps</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>3.970x</td><td>3.433x</td><td>2.968x</td><td>2.218x</td></tr>
<tr><td></td><td>OOS</td><td>4.332x</td><td>3.977x</td><td>3.651x</td><td>3.077x</td></tr>
<tr><td></td><td>6Y</td><td>17.199x</td><td>13.651x</td><td>10.835x</td><td>6.825x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>5.474x</td><td>4.705x</td><td>4.043x</td><td>2.986x</td></tr>
<tr><td></td><td>OOS</td><td>3.682x</td><td>3.380x</td><td>3.103x</td><td>2.615x</td></tr>
<tr><td></td><td>6Y</td><td>20.157x</td><td>15.903x</td><td>12.546x</td><td>7.809x</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>4.658x</td><td>4.003x</td><td>3.440x</td><td>2.541x</td></tr>
<tr><td></td><td>OOS</td><td>1.639x</td><td>1.505x</td><td>1.381x</td><td>1.164x</td></tr>
<tr><td></td><td>6Y</td><td>7.634x</td><td>6.023x</td><td>4.752x</td><td>2.958x</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>6.631x</td><td>5.698x</td><td>4.897x</td><td>3.617x</td></tr>
<tr><td></td><td>OOS</td><td>1.990x</td><td>1.827x</td><td>1.677x</td><td>1.413x</td></tr>
<tr><td></td><td>6Y</td><td>13.195x</td><td>10.410x</td><td>8.213x</td><td>5.112x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>9.384x</td><td>8.064x</td><td>6.930x</td><td>5.118x</td></tr>
<tr><td></td><td>OOS</td><td>2.363x</td><td>2.170x</td><td>1.992x</td><td>1.679x</td></tr>
<tr><td></td><td>6Y</td><td>22.178x</td><td>17.497x</td><td>13.804x</td><td>8.592x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>7.402x</td><td>6.400x</td><td>5.533x</td><td>4.136x</td></tr>
<tr><td></td><td>OOS</td><td>1.890x</td><td>1.735x</td><td>1.593x</td><td>1.342x</td></tr>
<tr><td></td><td>6Y</td><td>13.989x</td><td>11.103x</td><td>8.812x</td><td>5.551x</td></tr>
</tbody>
</table>

**并入 `V3.2 Bundle`：**

<table>
<thead><tr><th>方案</th><th>窗口</th><th>0 bps</th><th>30 bps</th><th>60 bps</th><th>120 bps</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>5.185x</td><td>4.402x</td><td>3.738x</td><td>2.695x</td></tr>
<tr><td></td><td>OOS</td><td>6.314x</td><td>5.753x</td><td>5.242x</td><td>4.352x</td></tr>
<tr><td></td><td>6Y</td><td>32.734x</td><td>25.326x</td><td>19.595x</td><td>11.730x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>5.123x</td><td>4.324x</td><td>3.650x</td><td>2.600x</td></tr>
<tr><td></td><td>OOS</td><td>3.587x</td><td>3.278x</td><td>2.996x</td><td>2.502x</td></tr>
<tr><td></td><td>6Y</td><td>18.375x</td><td>14.174x</td><td>10.934x</td><td>6.506x</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>4.352x</td><td>3.673x</td><td>3.100x</td><td>2.209x</td></tr>
<tr><td></td><td>OOS</td><td>1.628x</td><td>1.484x</td><td>1.352x</td><td>1.122x</td></tr>
<tr><td></td><td>6Y</td><td>7.087x</td><td>5.450x</td><td>4.192x</td><td>2.479x</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>4.197x</td><td>3.542x</td><td>2.990x</td><td>2.130x</td></tr>
<tr><td></td><td>OOS</td><td>1.041x</td><td>0.949x</td><td>0.864x</td><td>0.718x</td></tr>
<tr><td></td><td>6Y</td><td>4.370x</td><td>3.361x</td><td>2.585x</td><td>1.529x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>6.319x</td><td>5.334x</td><td>4.502x</td><td>3.207x</td></tr>
<tr><td></td><td>OOS</td><td>3.561x</td><td>3.245x</td><td>2.957x</td><td>2.455x</td></tr>
<tr><td></td><td>6Y</td><td>22.504x</td><td>17.307x</td><td>13.311x</td><td>7.873x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>9.105x</td><td>7.708x</td><td>6.526x</td><td>4.677x</td></tr>
<tr><td></td><td>OOS</td><td>2.140x</td><td>1.950x</td><td>1.777x</td><td>1.475x</td></tr>
<tr><td></td><td>6Y</td><td>19.486x</td><td>15.031x</td><td>11.595x</td><td>6.899x</td></tr>
</tbody>
</table>

**并入 `V3.3 C125`：**

<table>
<thead><tr><th>方案</th><th>窗口</th><th>0 bps</th><th>30 bps</th><th>60 bps</th><th>120 bps</th></tr></thead>
<tbody>
<tr><td>ORIG S2_ROT1 (91)</td><td>IS</td><td>6.254x</td><td>5.342x</td><td>4.564x</td><td>3.330x</td></tr>
<tr><td></td><td>OOS</td><td>7.153x</td><td>6.479x</td><td>5.868x</td><td>4.814x</td></tr>
<tr><td></td><td>6Y</td><td>44.735x</td><td>34.612x</td><td>26.779x</td><td>16.031x</td></tr>
<tr><td>D1 冷门一票否决 rk<=30 (89)</td><td>IS</td><td>10.772x</td><td>9.174x</td><td>7.813x</td><td>5.668x</td></tr>
<tr><td></td><td>OOS</td><td>17.251x</td><td>15.624x</td><td>14.151x</td><td>11.609x</td></tr>
<tr><td></td><td>6Y</td><td>185.818x</td><td>143.338x</td><td>110.569x</td><td>65.793x</td></tr>
<tr><td>B1 新轮动 Top10 避 S3 (95)</td><td>IS</td><td>13.462x</td><td>11.466x</td><td>9.765x</td><td>7.083x</td></tr>
<tr><td></td><td>OOS</td><td>4.156x</td><td>3.764x</td><td>3.409x</td><td>2.797x</td></tr>
<tr><td></td><td>6Y</td><td>55.949x</td><td>43.158x</td><td>33.292x</td><td>19.810x</td></tr>
<tr><td>C1 宽主线 Top14 龙头 (97)</td><td>IS</td><td>11.866x</td><td>10.106x</td><td>8.607x</td><td>6.243x</td></tr>
<tr><td></td><td>OOS</td><td>3.777x</td><td>3.421x</td><td>3.098x</td><td>2.541x</td></tr>
<tr><td></td><td>6Y</td><td>44.813x</td><td>34.568x</td><td>26.665x</td><td>15.867x</td></tr>
<tr><td>E2 申万加 KPL 双轨软共振 (95)</td><td>IS</td><td>16.684x</td><td>14.210x</td><td>12.102x</td><td>8.779x</td></tr>
<tr><td></td><td>OOS</td><td>4.171x</td><td>3.778x</td><td>3.422x</td><td>2.807x</td></tr>
<tr><td></td><td>6Y</td><td>69.596x</td><td>53.686x</td><td>41.413x</td><td>24.642x</td></tr>
<tr><td>E3 申万加 KPL 轮动龙头 (101)</td><td>IS</td><td>16.362x</td><td>13.977x</td><td>11.940x</td><td>8.713x</td></tr>
<tr><td></td><td>OOS</td><td>9.805x</td><td>8.881x</td><td>8.044x</td><td>6.598x</td></tr>
<tr><td></td><td>6Y</td><td>160.437x</td><td>124.131x</td><td>96.041x</td><td>57.492x</td></tr>
</tbody>
</table>

### Gate 2：`IS / OOS` 双绿检验与集中度门禁
* **结论：FAIL（未通过）**。无任何候选方案能在 `Standalone_S2`、`Merged_V32_Bundle`、`Merged_V32_ProdS1`、`Merged_V33_C125` 四个评估口径的 `IS` 与 `OOS` 同步跑赢 `S2_ORIG`；`E2_dual_soft_95` 单腿 `OOS ex_top3` 为 `0.420x`（原版 `0.778x`），`E3_dual_rot_101` 单腿 `OOS ex_top3` 为 `0.367x`。

### Gate 3：`2024/12/31` 独立子进程硬截断审计
* **结论：PASS（100% 零泄漏）**。独立截断验证子进程仅读取 `s2_elig_trunc_kpl.parquet`、`NF_TRUNC` 与 `BD_TRUNC`（峰值 `RSS` 分别 `1449.7 MB` 与 `1032.4 MB`）。`IS` 全部 `500,918` 行打分差异：`sc_E2_dual_soft = 0`、`sc_E3_dual_rot = 0`、`tie_sec = 0.0`；`E2 / E3 / B95` 三大方案在 `Standalone / V3.2 / V3.3` 共 `9` 条曲线截至 `2024/12/31` 逐日净值序列最大绝对误差均为 **`0.0`**，成交股票与进场日期序列 `100%` 逐笔一致。

### Gate 4：邻域参数平滑高原检验

<table>
<thead><tr><th>模型</th><th>微扰轴</th><th>参数点</th><th>评估口径</th><th>IS 倍数</th><th>OOS（样本外）倍数</th><th>6Y 倍数</th><th>6Y 回撤</th></tr></thead>
<tbody>
<tr><td>E2_dual_soft</td><td>thr</td><td>thr=91</td><td>Standalone_S2</td><td>9.664x</td><td>2.170x</td><td>20.969x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>thr</td><td>thr=91</td><td>Merged_V33_C125</td><td>12.740x</td><td>3.778x</td><td>48.133x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>thr</td><td>thr=93</td><td>Standalone_S2</td><td>9.664x</td><td>2.170x</td><td>20.969x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>thr</td><td>thr=93</td><td>Merged_V33_C125</td><td>12.740x</td><td>3.778x</td><td>48.133x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>thr</td><td>thr=95</td><td>Standalone_S2</td><td>8.064x</td><td>2.170x</td><td>17.497x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>thr</td><td>thr=95</td><td>Merged_V33_C125</td><td>14.210x</td><td>3.778x</td><td>53.686x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>thr</td><td>thr=97</td><td>Standalone_S2</td><td>5.056x</td><td>2.170x</td><td>10.969x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>thr</td><td>thr=97</td><td>Merged_V33_C125</td><td>13.794x</td><td>3.778x</td><td>52.117x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>thr</td><td>thr=99</td><td>Standalone_S2</td><td>2.916x</td><td>0.557x</td><td>1.625x</td><td>-80.01%</td></tr>
<tr><td>E2_dual_soft</td><td>thr</td><td>thr=99</td><td>Merged_V33_C125</td><td>6.891x</td><td>0.777x</td><td>5.357x</td><td>-80.71%</td></tr>
<tr><td>E2_dual_soft</td><td>box</td><td>box_12_6</td><td>Standalone_S2</td><td>9.484x</td><td>2.093x</td><td>19.854x</td><td>-65.76%</td></tr>
<tr><td>E2_dual_soft</td><td>box</td><td>box_12_6</td><td>Merged_V33_C125</td><td>15.096x</td><td>3.886x</td><td>58.667x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>box</td><td>box_15_8</td><td>Standalone_S2</td><td>8.064x</td><td>2.170x</td><td>17.497x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>box</td><td>box_15_8</td><td>Merged_V33_C125</td><td>14.210x</td><td>3.778x</td><td>53.686x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>box</td><td>box_18_10</td><td>Standalone_S2</td><td>5.061x</td><td>1.998x</td><td>10.110x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>box</td><td>box_18_10</td><td>Merged_V33_C125</td><td>9.003x</td><td>4.142x</td><td>37.288x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>box</td><td>box_22_12</td><td>Standalone_S2</td><td>7.049x</td><td>2.002x</td><td>14.114x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>box</td><td>box_22_12</td><td>Merged_V33_C125</td><td>12.283x</td><td>4.003x</td><td>49.170x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>top_k</td><td>top6</td><td>Standalone_S2</td><td>8.064x</td><td>2.170x</td><td>17.497x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>top_k</td><td>top6</td><td>Merged_V33_C125</td><td>14.210x</td><td>3.778x</td><td>53.686x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>top_k</td><td>top9</td><td>Standalone_S2</td><td>8.064x</td><td>2.170x</td><td>17.497x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>top_k</td><td>top9</td><td>Merged_V33_C125</td><td>14.210x</td><td>3.778x</td><td>53.686x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>top_k</td><td>top12</td><td>Standalone_S2</td><td>8.064x</td><td>2.170x</td><td>17.497x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>top_k</td><td>top12</td><td>Merged_V33_C125</td><td>14.210x</td><td>3.778x</td><td>53.686x</td><td>-65.93%</td></tr>
<tr><td>E2_dual_soft</td><td>top_k</td><td>top16</td><td>Standalone_S2</td><td>8.064x</td><td>2.170x</td><td>17.497x</td><td>-66.77%</td></tr>
<tr><td>E2_dual_soft</td><td>top_k</td><td>top16</td><td>Merged_V33_C125</td><td>14.210x</td><td>3.778x</td><td>53.686x</td><td>-65.93%</td></tr>
<tr><td>E3_dual_rot</td><td>thr</td><td>thr=97</td><td>Standalone_S2</td><td>2.811x</td><td>1.303x</td><td>3.662x</td><td>-75.09%</td></tr>
<tr><td>E3_dual_rot</td><td>thr</td><td>thr=97</td><td>Merged_V33_C125</td><td>16.642x</td><td>8.881x</td><td>147.795x</td><td>-47.56%</td></tr>
<tr><td>E3_dual_rot</td><td>thr</td><td>thr=99</td><td>Standalone_S2</td><td>4.366x</td><td>1.509x</td><td>6.586x</td><td>-73.05%</td></tr>
<tr><td>E3_dual_rot</td><td>thr</td><td>thr=99</td><td>Merged_V33_C125</td><td>16.687x</td><td>8.881x</td><td>148.197x</td><td>-53.66%</td></tr>
<tr><td>E3_dual_rot</td><td>thr</td><td>thr=101</td><td>Standalone_S2</td><td>6.400x</td><td>1.735x</td><td>11.103x</td><td>-73.05%</td></tr>
<tr><td>E3_dual_rot</td><td>thr</td><td>thr=101</td><td>Merged_V33_C125</td><td>13.977x</td><td>8.881x</td><td>124.131x</td><td>-53.66%</td></tr>
<tr><td>E3_dual_rot</td><td>thr</td><td>thr=103</td><td>Standalone_S2</td><td>4.582x</td><td>4.247x</td><td>19.457x</td><td>-48.82%</td></tr>
<tr><td>E3_dual_rot</td><td>thr</td><td>thr=103</td><td>Merged_V33_C125</td><td>7.772x</td><td>9.774x</td><td>75.969x</td><td>-53.66%</td></tr>
<tr><td>E3_dual_rot</td><td>thr</td><td>thr=105</td><td>Standalone_S2</td><td>0.524x</td><td>0.860x</td><td>0.451x</td><td>-86.43%</td></tr>
<tr><td>E3_dual_rot</td><td>thr</td><td>thr=105</td><td>Merged_V33_C125</td><td>4.162x</td><td>1.426x</td><td>5.936x</td><td>-74.55%</td></tr>
<tr><td>E3_dual_rot</td><td>box</td><td>b10_k6</td><td>Standalone_S2</td><td>6.884x</td><td>2.069x</td><td>14.243x</td><td>-71.30%</td></tr>
<tr><td>E3_dual_rot</td><td>box</td><td>b10_k6</td><td>Merged_V33_C125</td><td>13.895x</td><td>11.464x</td><td>159.291x</td><td>-55.33%</td></tr>
<tr><td>E3_dual_rot</td><td>box</td><td>b14_k8</td><td>Standalone_S2</td><td>6.400x</td><td>1.735x</td><td>11.103x</td><td>-73.05%</td></tr>
<tr><td>E3_dual_rot</td><td>box</td><td>b14_k8</td><td>Merged_V33_C125</td><td>13.977x</td><td>8.881x</td><td>124.131x</td><td>-53.66%</td></tr>
<tr><td>E3_dual_rot</td><td>box</td><td>b18_k10</td><td>Standalone_S2</td><td>7.579x</td><td>0.717x</td><td>5.437x</td><td>-79.64%</td></tr>
<tr><td>E3_dual_rot</td><td>box</td><td>b18_k10</td><td>Merged_V33_C125</td><td>16.031x</td><td>4.065x</td><td>65.164x</td><td>-59.52%</td></tr>
</tbody>
</table>

* `E2_dual_soft` 在 `thr = 91 至 97`、双轨箱体 `box_12_6` 至 `box_22_12` 与 `top_k = 6 至 16` 上表现平滑无悬崖（仅 `99` 分过度收紧后下跌），但全高原在 `OOS` 单腿均稳定停留在 `2.0x 至 2.17x`，进一步证明其 `OOS` 劣势来自板块过滤机制本身而非个别阈值失误。`E3_dual_rot` 在 `thr >= 105` 及 `b18_k10` 存在明显脆弱边界。

### Gate 5：`2,000` 次置换检验与成交重抽样
* 对每日对数超额收益按 `5` 日分块进行 `2,000` 次符号置换（相对 `S2_ORIG`）：
  * `E2_dual_soft_95`：`Standalone (IS p=0.2684, OOS p=0.7336, 6Y p=0.4573)`；`V3.2 (IS p=0.4318, OOS p=0.7991)`；`V3.3 (IS p=0.1464, OOS p=0.7146)`。
  * `E3_dual_rot_101`：`Standalone (IS p=0.3488, OOS p=0.7601, 6Y p=0.5382)`；`V3.2 (IS p=0.3578, OOS p=0.8596)`；`V3.3 (IS p=0.2599, OOS p=0.3788, 6Y p=0.2464)`。
  * 所有核心候选在任何基准下均远未达到统计显著性，进一步验证 `No Go` 裁决。

### Gate 6：K 线原件核对、静态审计与内存边界
* **K 线原件核对**：对 `S2_ORIG`、`E2_dual_soft_95`、`E3_dual_rot_101`、`B_top10_antiS3_95` 共 `12` 条曲线的全部实盘成交逐笔直读 `a_daily.parquet` 与 `a_delisted_daily.parquet` 重算税后收益率，**全部 `12` 组最大收益率误差仅 `0.004983` 个百分点（均严格小于 `0.01 pp`）**；唯一出现 `1.9623%` 绝对复权价格偏移的交易为 `2025/03/28` 一品红（`300723.SZ`），系缓存切片后除权因子更新为 `1.019623` 等比缩放买卖价所致，收益率与原件精确一致。
* **静态审计与内存**：`run_static_audit` 扫描全目录所有源码与产出文件，违禁财务与波动词命中 **`0`** 次；全流程 `Step4` 峰值 `RSS = 1682.7 MB`（严格低于 `1800 MB` 上限）；生产目录 `backtests_astock/v3_long_term_strategy/` 零文件修改。

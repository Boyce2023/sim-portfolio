<!--
Status: COLD_REFERENCE
Owner: astock
Trigger: 查阅新因子回测十大真实过拟合陷阱案例或 factor_lab 命令行示例时按需翻阅
CodeGate: sim-portfolio/factor_lab/run_factor_audit.py
Last-Verified: 2026-12-22
-->

# A 股短线新因子回测案例库与工具附录（冷参考）

> 从 `sim-portfolio/prompts/ASTOCK_NEW_FACTOR_SOP.md` 拆出的冷参考附录（保留全部历史真实案例与命令行示例，零信息丢失）。

## 一、十大高频造假与过拟合陷阱案例库（全源自本系统真实回测）

每次跑新因子前对照自查，命中任意一条立刻停手修正：

| 陷阱编号 | 陷阱名称 | 真实案例与实数教训 | 拦截关卡 |
|---|---|---|---|
| **T1** | **已过线切片错觉** | `20cm L1` 在已过线的 `51` 笔交割单里切片，首板前一天盘中破 `-7%` 的 `13` 笔胜率 `76.9%`、笔均 `+8.06%`；但真正加分塞进打分表后，`2026 OOS` 从 `1.97x` 单调摔到 `1.04x`，因为加分把大量 `60` 至 `69` 分的亏钱边缘票拉过了 `70` 线 | `Gate 2`（原打分表真注入 + `add_n` 解剖） |
| **T2** | **单边或双向伪高原** | `20cm L2` 把盘中破 `-7%` 当反指时，`-10` 分（`2.69x`）与否决（`2.76x`）三期全涨，但轻扣 `-5` 分在 `2026 OOS` 暴跌到 `4.68x`，甚至反向加 `+5` 分也靠 `1` 笔换票运气涨到 `2.75x` | `Gate 3`（双向对称 + 折返否决） |
| **T3** | **反指误杀稳赚低爆发单** | `s_1to2` 里首板前一天收破 `-7%` 的票笔均 `+3.39%` 低于无洗盘 `+4.98%`，直觉想扣分；实装后三期全跌（五年 `252.90x` 摔到 `151.76x`），因为 `+3.39%` 远好过空仓或次优替补 | `Gate 2`（`drop_n` 真实收益审查） |
| **T4** | **救市日扎堆幻觉** | 全市场低位无板首板前一天长下影深洗（`711` 笔）原始胜率 `59.5%`，但按日等权为 `-0.35%`（两期全亏），只因 `2024-02` 救市日单天扎堆拉偏笔数均值 | `Gate 1`（按日等权 + 剥离大盘日与最挤 `5` 天） |
| **T5** | **预过滤缓存样本偏差** | 放松成交额或机构净买下限时，若只在预筛 `>=0.8` 亿旧缓存测，完全测不到低量期新放进来的 `84` 笔假机构亏钱单（胜率 `38.1%`，净值 `0.30x`） | `Gate 0` / 无偏母池先行 |
| **T6** | **绝对金额盲改大盘比例** | 缩量市把成交额门槛按大盘总量等比缩放；实测 `s_1to2`、`20cm L2`、`s_abn12` 三处全败，因为游资与公募单票进出有固定绝对资金下限 | `Gate 1` 至 `Gate 3`（拆单边上下限 + 双期对照） |
| **T7** | **纯单仓槽位级联运气** | `s_abn12` 单跑五年 `8.45x`，但混入主仓排在早盘前面时，因 `09:25` 先占槽锁死了 `2025-12-19 神剑股份` 等翻倍大牛，令主仓两年净值从 `92,951x` 跌到 `87,619x` | `Gate 5`（全仓前视镜 + 去级联运气剥离） |
| **T8** | **脚本与回测口径静默漂移** | 实盘脚本漏接 `reg_risk_10d > 0`、漏用重置版严重异动、把停牌 `0.0` 当 `-100%`、或混用龙虎榜 `1` 日与 `3` 日字段 | `Gate 6`（最近 `10` 日逐票逐分误差 `== 0.0` 对账） |
| **T9** | **严门槛尾部策略降门槛伪增益** | `20cm L1` 门槛 `70` 位于 97.9% 高分位，裸降到 `67` 单跑即由 `8.62x` 跳至 `174.49x`，导致任意 `+3/+5` 加分孤腿假过关，进全仓反拖垮至 `79,645x` | `Gate 2` + `Gate 5`（对照同笔数裸降门槛 + 全仓前视镜） |
| **T10** | **跨板块内部特征正交漏检** | `F031`（60 日涨停基因）在 `Gate 4` 仅查 `10cm` 原子列过关，进 `20cm L4` 与 `prev_zt_cnt_60d` 相关高达 `0.7886`；且 `Gate 5` 必查 `stripTop1` 防单笔暴击 | `Gate 4` + `Gate 5`（补查目标策略全特征列 + 强核 `stripTop1`） |
| **T11** | **正值扣分翻号与死分支零权重误判** | `2026-12-22` 全量因子衰退排查初筛误把 `s_20cm_l4_v11` 正值存储被减的 `b1_250`/`b1_pen` 算反，且把 `s_20cm_l1_lowopen` 里 `elig_b==0` 的永零死分支 `b_pcnt` 误报为 `p=0.02` 反转；精确打分拆解与 LOO 证实权重为 `0`、`0/0` 变动 | `Gate 2`（按真实打分加减号对齐 + 先核权重 `>0` 再报反转） |

## 二、一键标准化工程工具使用说明（`sim-portfolio/factor_lab/`）

1. **目录结构**：
   - `sim-portfolio/factor_lab/factor_test_kit.py`：核心引擎库（`Gate 0` 覆盖与截断、`Gate 1` 全市场扫描、`Gate 2+3` `10cm`/`20cm` 双向阶梯注入、`Gate 4` 正交核查、`Gate 6` 账本读写）。
   - `sim-portfolio/factor_lab/run_factor_audit.py`：命令行入口，产出 `audit_summary.json`、`gate1_fullmarket.csv`、`gate23_10cm.csv`、`gate23_20cm.csv`、`gate4_ortho.csv` 与 `VERDICT.md`。
   - `sim-portfolio/factor_lab/plugins/`：新因子插件目录（定义 `FACTOR_META`、`compute_sfc_factor(sfc)`、`INJECT_SPECS`）。
   - `sim-portfolio/factor_lab/FACTOR_REGISTRY.jsonl` 与 `FACTOR_REGISTRY.md`：双席共享永久新因子账本。
2. **标准调用命令**：
   ```bash
   # 完整 Gate 0 -> Gate 4 审计
   /opt/homebrew/bin/python3.13 sim-portfolio/factor_lab/run_factor_audit.py \
     --plugin sim-portfolio/factor_lab/plugins/example_d0_washout.py

   # 快速 Gate 0 + Gate 1 初筛（~5秒）
   /opt/homebrew/bin/python3.13 sim-portfolio/factor_lab/run_factor_audit.py \
     --plugin sim-portfolio/factor_lab/plugins/example_d0_washout.py --gates 0,1

   # 登记进 FACTOR_REGISTRY
   /opt/homebrew/bin/python3.13 sim-portfolio/factor_lab/run_factor_audit.py \
     --plugin sim-portfolio/factor_lab/plugins/example_d0_washout.py --register
   ```
3. **多因子批量扇出与重回测队列路由（S20）**：同时跑 `> 3` 个候选因子或全矩阵扫参时优先走原生 `run_workflow`（主会话只收 `<2KB` 终表）；凡 `>6GB` 重回测必包 `infra/heavy_backtest_lock.py` 排队防 Swap 抖动，找现成工具先查 `infra/find_tool.py`；盘后漏斗与次日卖树展示优先用原生 `generative_ui`。

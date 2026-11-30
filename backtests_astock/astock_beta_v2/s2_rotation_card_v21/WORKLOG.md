# 策略 2「细分轮动」V2.1 研发日志（WORKLOG）

* 目录：[s2_rotation_card_v21](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v2/s2_rotation_card_v21/)
* 核心目标：在不偷看 `2025 至 2026` 的前提下，仅用 `2021 至 2024` 调参期根治 V2 的 4 项结构缺陷（熊市开关强平锯齿、缺少严格 `*_t1` 三层先手、大涨后回吐亏损、误奖 `KPL` 反向拥挤陷阱与情境 B 过高权重抢槽），并按纯买点最大潜涨（`mfe_h_20/40/60`）与爆量倍率（`vol_x_40/60 >= 2.0`）锁定最优买点卡。

## 开发与验证流水

1. **底座复用与因果 `*_t1` 覆盖**（[s2_v21_cache.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v2/s2_rotation_card_v21/s2_v21_cache.py)）：
   * 复用 `_cache_nofin_full` / `_cache_nofin_trunc_20241231` 与 `s2_rotation_card/_cache_v2_extra`，零重算重型矩阵；从 `pit_flash_ir_industry_heat_2021_2026.parquet` 直接读取 `inst_lead_minus_retail_lag_3layer_t1` 与 `top3_streak_days_t1`（直接判定 `np.isfinite()`，彻底脱离 `flash_avail_flag=0` 断档陷阱）。
2. **严格 `2021 至 2024` 锁参实证**（[ablation_2021_2024.csv](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/astock_beta_v2/s2_rotation_card_v21/ablation_2021_2024.csv)）：
   * 先将熊市开关 `G1C` 改为 `entry_only`（停开仓不强平），随后接入 `*_t1` 先手与情境 B `sw2_inst_lead3_t1 >= 0` 底线，叠加峰值 `>= +17%` 后保护 `+0.5%` 成本防线（零开仓紧止损），最后删除 `R7` 中 `f_kpl_concept_pulse` 加分并将情境 B 由 `9+8` 降至 `5+4`、门槛定于 `T94 至 T96` 高原正中心 `95` 分。
   * 同步测试在删除 `KPL` 加分后额外追加 `kpl_first_add_5d & r5 >= 8%` 惩罚，实测 `2021 至 2024` 收益/胜率/MFE 完全零变化（`+1680.11% / 54.55%`），按简洁原则剔除。
   * `12` 条规则全部通过 `2021 至 2024` 留一消融（`DROP_R7` 收益暴跌至 `−46.62%`、`M60>=40%` 崩至 `14.29%`）。
3. **一次性零偷看盲测与门禁全绿**：
   * `2025 至 2026` 盲测（`9` 笔、`30bps`）净收益 **`+64.84%`**（vs V2 `−34.74%`，提升 `+99.58pp`），胜率 `44.44%`、盈亏比 `3.544`、`M60>=40%`（含 `>=2x` 量能）达 `33.33%`、哑火率降至 `11.11%`，`2021 至 2026` 连续 6 年全部正收益且跑赢沪深 300。
   * `2024/12/31` 截断验证 `max_abs_diff = 0.0`、`trade_mismatches = 0`；子进程与主进程峰值 RSS 分别控制在 `1,378.0 MB` 与 `1,618.6 MB`；原始 K 线开收及最高价复权误差 `<= 0.000011%`；全目录静态禁用词扫描 `0` 命中。

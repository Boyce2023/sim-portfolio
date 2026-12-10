# S4.3 切换至 S4.4 生产环境精确改造与回滚清单

`总结论：本清单对齐 FINAL_S44_SPEC.json 与 Wave 4B 审稿结果，涵盖 7 项 P0 静默 bug 修复、8 项 S4.4 规则改造、2 项 P1 顺手修及零风险一键切换与回滚流程；所有新核心逻辑已独立封装于 sim-portfolio/scripts/s44_candidate/，经 Buwen 核准后可直接按本清单接管现役生产脚本。`

---

## 一、7 项 P0 静默 Bug 与数据断更修复清单（逐文件、逐行号）

| 编号 | 涉及文件与精确行号 | 现役 Bug 表现 | 精确修改动作 |
|---|---|---|---|
| **P0.1** | `sim-portfolio/scripts/fast_20cm_ranglu_today.py` `L203`, `L346`, `L558`, `L629`, `L657`；`sim-portfolio/scripts/zsxq_pit_theme_overlay.py` `L25-L28`, `L98` | `L203` 直接对列表做 `str(s)` 产生垃圾键导致 KPL 题材匹配 `0/10`；`L346` 错查无数据的 `KPL_THEME` 致 `thm_map=0`；`L558` 指定 `asof` 时 `buy_date` 误设同日；`L629` `mock_open` 缺 `opct`；`L657` 缺 `399102`/`000688`；`EV_L47` 停在 `12-07` 且 `EV_DATA` 缺失 | `L203` 改取 `s[0] if isinstance(s,(list,tuple)) else s` 并叠加 `news-dashboard/output/kpl_plates_v2.jsonl`；`L346` 改读真实存在的 `SW2`/`SUB_THEME` 并恢复 `zsxq_pit_theme_events.parquet` 与 `zsxq_industry_ts_pit.parquet` 日更（严禁接停在 `12-03` 的旧缓存）；`L558` `buy_date` 取下一交易日；`L629` 补 `"opct": float(op_r)`；`L657` 改调 `s44_rules_engine.load_four_indices_pit`；`zsxq_pit_theme_overlay.py` `L98` 并入 `kpl_plates_v2.jsonl` |
| **P0.2** | `sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json`；`sim-portfolio/data/v3_deps/policy_bottom_daily_pit_2016_2026.parquet` | `index_klines_5y_cache.json` 缺创业板综 `sz399102` 与科创 50 `sh000688`；`policy_bottom` 停在 `2026-11-27` | 同步 `s44_candidate/s44_index_klines_cache.json` 至主缓存（全 4 套官方基准指数补齐至最新交易日），恢复 `policy_bottom` 日更或统一由 `s44_rules_engine` 供数 |
| **P0.3** | `fast_2to3_today.py` `L473-L526`；`fast_high_dragon_today.py` `L536-L550`, `L752`；`live_3to4_v40_engine.py` `L739-L752`；`fast_3to4_today.py` `L325-L331`；`fast_1to2_today.py` `L871-L878` | `fast_2to3` 完全不读 `zdjk`（漏 `002148`/`301391`）；其余 4 处只看 `it[2]` 且按 `<=10` 自然日截断，漏持续监控末段与提前一晚 `start=T`（如 `603030`） | 5 处全部替换为调用 `s44_rules_engine.load_zdjk_pit(sig_date, buy_date)`，严格校对 `file_date <= sig_date` 且 `start_date <= buy_date <= end_date` |
| **P0.4** | `fast_high_dragon_today.py` `L390`, `L208-L290`；`fast_five_board_today.py` `L133-L150` | `L390` `glob.glob` 未排序导致切片混入旧日期 JSON 漏 ST；`calc_window_threshold`、`calc_double_dev_for_stock` 与 `_calc_95_line` 均漏历史 `10d100%`/`30d200%` 触发重置（IS 打歪 `5/26` 笔） | `L390` 改为 `sorted(glob.glob(...))[-5:]`；高标与五板的 `93%`/`95%` 限价计算统一改接 `s44_rules_engine.compute_abn_spaces_with_reset` |
| **P0.5** | `fast_4to5_today.py` `L637-L656`, `L1044`, `L1426` | `L640` 只读 `KPL_JSONL` 撞上 `18:25` 更新竞态致 `000521` `plate_3b_cnt=0`；`L1044` `holders` 含 6 条 `<2000-01-01` 坏日期；缺 `q_names` ST 过滤 | `L640` 优先读 `news-dashboard/output/kpl_plates_v2.jsonl` 再回退 `KPL_JSONL`；`L1044` 加 `"2000-01-01" <= str(x[0])[:10] <= sig_date`；补 `q_names` ST 拦截与缓存最新收盘日校验 |
| **P0.6** | `fast_26q4_special_today.py` `L160`, `L480-L491`；`fast_1to2_today.py` `L1821`；`fast_high_dragon_today.py` `L1145`, `L1233` | `fast_26q4 --strict` 因已退役 `pry`（停在 `12-03`）必抛 `AssertionError`；`L160` 漏高标 `in_pion_sweet +6` 分；各盘前脚本缺缓存日期硬校验 | 从 `all_aligned` 移除 `pry`；`L160` 按 `cand.get("in_pion_sweet")` 补 `+6` 分；`1to2`/`2to3`/`3to4`/`4to5`/`high_dragon`/`26q4` 全线强制校验 `cache_date == 最新收盘日` |
| **P0.7** | `theme_engine_v1_pit.py` `L52-L54`；`fast_2to3_today.py` `L45`, `L481`, `L633`；`fast_five_board_today.py` `L162-L238` | `HEAT_PIT_PQ`(`11-27`)、`FLASH_DB`(`11-11`)、`FLASH_DELTA_PQ`(`12-03`) 断更致 `M2_SW2_FLASH_UNAVAILABLE` 静默归零；`REG_TOX_PQ` 停在 `11-17`；`fast_five_board_today` 播报缺风控 | 恢复快讯日更；`fast_2to3` 合并 `DB_IR_QA` 与 `DB_IR_QA_ALT` 并统一接 `load_reg_pit`；`fast_five_board_today` 接入 `A1/A2/A3/A4`、`mkt_amt<2.2T`、深市与 `yizi<=2` 拦截 |

> P1 顺手修复（2 项）：① `astock_attention_pit_helper.py` `L36-L37`, `L62-L63`, `L74-L75`, `L86-L87` 的 `except Exception` 改为打印 `stderr` 明确警告，不再静默吞错；② `astock_rules.py` `L74`（`limit_up_price`）与 `L77`（`is_limit_up`）统一改调 `L141` `limit_price`（`Decimal ROUND_HALF_UP`），消除 130 处 1 分钱舍入偏差。


---

## 二、8 项 `FINAL_S44_CLEAN` 规则修改清单（逐策略、逐行号）

1. **`BUGFIX_20CM`（代码与数据修复）**：修复 `fast_20cm_ranglu_today.py` `L203`、`L346`、`L558`、`L629`、`L657` 与 `zsxq_pit_theme_overlay.py`，解决 KPL 映射全空与日历错位。
2. **`U1`（`OFFENSIVE_10` 异动四件套 `A1..A4`）**：`fast_1to2`、`fast_2to3`、`fast_3to4`、`fast_4to5`、`fast_high_dragon`、`fast_20cm_ranglu`、`dual_core_temp_radar` 全部接入 `s44_rules_engine.filter_and_rank_s44`，统一执行 `A1 (zdjk_active==1)`、`A2 (reg_letter_10d>0)`、`A3 (space_10d100<=0%)`、`A4 (space_30d200<=15%)`。
3. **`U2`（`s_20cm_l4_v11` 连冰熔断）**：在 `fast_20cm_ranglu_today.py` 的 `score_l4_v11`（`L1101` 前）接入 `s44_rules_engine.compute_mkt_ice_3d_max`，`mkt_ice_3d_max >= 3` 时直接否决 `L4`（仅拦截 `L4`，不影响 `L2`、`L1` 或 `10cm`）。
4. **`U3a`（`s_3to4` 精简 + 停牌保护）**：修改 `live_3to4_v40_engine.py` `L150`，移除 `f_T17_to_out` 扣 `10` 分（保留 `f_T08_to_gold +3` 分）；停牌处理禁止把停牌日 `0.0` 收盘当 `-100%` 计入。
5. **`U3b`（`s_4to5` 精简）**：修改 `fast_4to5_today.py` 评分函数：`L826-L827` 删除 `left_obc_turn (+3)`、`L839-L840` 删除 `f51_d4_lh_cnt >= 3 (-6)`、`L833-L834` 将 `f_d4_quant_sell` 罚分从 `-5` 减半至 `-2.5`。
6. **`U4a`（`s_20cm` 腿内显式优先序 `P421`）**：修改 `fast_20cm_ranglu_today.py` `L1106-L1117`，取消三腿按 `score_uni` 混排，改按严格优先级 `L4 > L2 > L1` 择优。
7. **`U4b`（`s_20cm L1+L4` 申万二级虹吸拦截）**：在 `fast_20cm_ranglu_today.py` 仅对 `L1` 与 `L4` 接入 `compute_sw2_max_streak` 判定 `sw2_max_stk >= 4 -> VETO`（严禁用于 `L2` 或 `10cm`）。
8. **`U4c`（`s_20cm L2` 删除 `A_bear`）**：修改 `fast_20cm_ranglu_today.py` `L105` 与 `L907`，将 `w_us_bear` 设为 `0.0`（不再因海外隔夜跌幅扣 `L2` 分数）。
9. **`U6`（`s_5ban Tier0 SZ` 护栏）与 `25%` 副仓分流**：在 `dual_core_temp_radar.py` `L1381` 与 `fast_five_board_today.py` 接入 `compute_mkt_amt_t1` 的 `mkt_amt_t1 < 22000亿` 护栏、`2026.07+` 及连亏开关；`100%` 主仓只跑 `FINAL_S44_CLEAN`，`s_abn12 (S3_Pure, ZTRide93)` 与 `s_duli_4b` 通过 `fast_s44_abn12_today.py` 严格部署至 `25%` 主仓空仓期副仓，绝不放进主仓抢占主槽。

---

## 三、一键切换与回滚操作步骤

### 1. 上线前核验（零修改现役文件）
```bash
/opt/homebrew/bin/python3.13 sim-portfolio/scripts/s44_candidate/test_s44_candidate.py
/opt/homebrew/bin/python3.13 sim-portfolio/scripts/s44_candidate/run_s44_morning_pipeline.py --date 2026-12-09
```

### 2. 切换上线步骤（需 Buwen 明确指令后再改现役脚本）
1. 创建现役脚本时间戳备份：
   `mkdir -p sim-portfolio/scripts/_archive/20261209_pre_s44 && cp sim-portfolio/scripts/{fast_20cm_ranglu_today.py,fast_high_dragon_today.py,fast_2to3_today.py,fast_3to4_today.py,live_3to4_v40_engine.py,fast_4to5_today.py,fast_1to2_today.py,fast_five_board_today.py,fast_26q4_special_today.py,zsxq_pit_theme_overlay.py,astock_attention_pit_helper.py,astock_rules.py} sim-portfolio/scripts/_archive/20261209_pre_s44/`
2. 同步 `s44_candidate/s44_index_klines_cache.json` 中的 `sz399102`、`sh000688` 至 `backtests_astock/sandbox_lab/index_klines_5y_cache.json` 并配置日更 cron 保持 `FLASH_DELTA_PQ`/`ZSXQ` 日更。
3. 按本清单第一、二节在现役脚本接入 `s44_candidate/s44_rules_engine.py`（`sys.path` 指向 `s44_candidate`）并执行各 `fast_* --build-cache` 重建当日缓存。
4. 在 `09:25` 早盘总控接入 `sim-portfolio/scripts/s44_candidate/run_s44_morning_pipeline.py --live` 与 `fast_s44_abn12_today.py --live`。

### 3. 一键回滚步骤（若任一盘前检查出现异常）
```bash
cp sim-portfolio/scripts/_archive/20261209_pre_s44/*.py sim-portfolio/scripts/
# 或使用 git 还原单个文件:
git checkout -- sim-portfolio/scripts/
```

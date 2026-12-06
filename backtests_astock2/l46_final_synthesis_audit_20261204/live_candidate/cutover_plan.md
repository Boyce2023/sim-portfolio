# L4.6 (`T10_Lean4_Spread`) 一步切换与回滚方案

> 当前状态：Shadow 候选文件已全部写入 `sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204/live_candidate/`，现役 `v3_long_term_strategy/` 与 `v3_live_state.json` / `portfolio_state.json` 零改动。待 Buwen 拍板后按以下步骤 1 分钟完成切换。

## 一、现役持仓与退出机制衔接

- **现役持仓零变动**：`v3_live_state.json` 中 `slot1 = HOLD 301306.SZ 西测测试`（入场 `64.33` 元 @ `2026/11/30`，复核日 `2026/12/18`）保持原样不动。
- **退出规则完全一致**：`T10_Lean4_Spread` 使用与 `L4.5` 相同的 `E0_EXIT`（`ThickTrail 20%/9%` 跌破 `MA5*0.998` + `ZT-Ride 3d` + 各分支基准持有期），持仓自然退出后下一笔新开仓自动由 `L4.6` 接管。

## 二、切换前必备份的现役 L4.5 文件

备份至 `~/.claude/nexus/backups/2026-12-04/v3_long_term_strategy_l45_pre_l46/`：

```bash
BK="$HOME/.claude/nexus/backups/2026-12-04/v3_long_term_strategy_l45_pre_l46"
PROD="sim-portfolio/backtests_astock/v3_long_term_strategy"
mkdir -p "$BK"
cp "$PROD"/{l45_rules.py,l41_live_engine.py,v3_daily_pipeline.py,live_auction_scan.py,CURRENT_MANIFEST.md,v3_live_state.json} "$BK/"
```

## 三、正式切换需新增与修改的 3 个代码文件

现役 `LaunchAgents`（`com.claude.astock2-v3-daily-eod.plist` 20:30 / 08:35 与 `com.claude.astock2-v3-daily-0925.plist` 09:25）入口脚本路径不变，只需更新以下 3 个文件与真源清单：

1. **新增 `l46_rules.py`**（唯一核心规则真源，保留 `l45_rules.py` 便于随时回滚）：
   ```bash
   cp sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204/live_candidate/l46_rules.py "$PROD/l46_rules.py"
   ```
2. **修改 `v3_daily_pipeline.py`（核心替换 2 处）**：
   - 导入 `import l46_rules as l46`；
   - 第 695 行 `l41.score_l45_date(...)` 改为 `l46.score_l46_date(env, as_of, apply_t1_open_filter=False, notice_cutoff_ts=notice_cutoff_ts)`；
   - 第 80/104/602/799 行 `strategy_version` 统一改为 `"L4.6"`（`model_id` 标 `"T10_Lean4_Spread"`），并附加独立的 `buwen_macro_overlay`（`apply_buwen_macro_overlay`）与 `boc_defense_switch`（`check_boc_defense_switch`）只读提示字段，不改变纯机械排序与分数。
3. **修改 `live_auction_scan.py`（核心兼容 2 处）**：
   - 第 12 行导入改为 `from l46_rules import compute_a1c_0925_ranks, load_full_market_0925_for_a1c, score_a1c_candidates`（保证 `W5B` 解锁票在 09:25 仍严格锁定 `tier=0`）；
   - 第 395 行 `is_l45 = (rep.get("strategy_version") in ("L4.5", "L4.6"))` 并在推送标题前缀兼容显示 `L4.6 (T10_Lean4_Spread)`。
4. **同步更新 `CURRENT_MANIFEST.md`**：将唯一真源与验收状态更新为 `L4.6 (T10_Lean4_Spread)`。

## 四、切换后 30 秒验证命令

```bash
# 1. 核对线上 l46_rules.py 与 Shadow 候选字节一致，并重跑 17 日对齐与当日干跑（检查 ALL_PASS=True 与 max_sc_diff < 1e-5）
diff -q sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204/live_candidate/l46_rules.py "$PROD/l46_rules.py"
/opt/homebrew/bin/python3.13 sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204/live_candidate/verify_l46_shadow_parity.py

# 2. EOD 流水线全链路只读干跑（不改 state、不推飞书）
/opt/homebrew/bin/python3.13 "$PROD/v3_daily_pipeline.py" --eod --dry-run --no-push

# 3. 09:25 竞价扫描只读干跑（不改 state、不推飞书）
/opt/homebrew/bin/python3.13 "$PROD/live_auction_scan.py" --daily --dry-run --no-push --force
```

## 五、一键回滚方案（10 秒恢复 L4.5）

若线上运行出现任何数据或接口异常，立即执行以下命令原样回滚：

```bash
BK="$HOME/.claude/nexus/backups/2026-12-04/v3_long_term_strategy_l45_pre_l46"
PROD="sim-portfolio/backtests_astock/v3_long_term_strategy"
cp "$BK"/{l45_rules.py,l41_live_engine.py,v3_daily_pipeline.py,live_auction_scan.py,CURRENT_MANIFEST.md} "$PROD/"
/opt/homebrew/bin/python3.13 "$PROD/verify_l45_live_parity.py"
```

# RD068 Wave 6A 红队 B 残余 8 项生产漏洞封口验证报告

`总结论：Wave 5 红队 B 检出的全部 8 项生产漏洞已逐项封口，4 项终测全部 exit=0 绿灯通过，verify_l53_live_parity.py 25/25 严格零漂移、Suite D 全 8 项端到端回归通过且峰值内存降至 137.0 MB（worker_max=1699.4 MB < 1750 MB），v3_live_state.json 未触碰。`

## 一、备份与硬边界核验

- 改前已将 `v3_long_term_strategy/*.py` 共 `24` 个生产文件全量备份至 [_archive/20261214_before_w6_redteamb_seal](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/_archive/20261214_before_w6_redteamb_seal)。
- 本轮仅修改上述 6 个 Python 文件，未增删任何策略因子与参数，未触碰 [v3_live_state.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_live_state.json)（`Dec 14 21:59`，`1588` 字节）及 `L5.1` / `F_DM_LASA5`。

## 二、8 项残余漏洞封口明细

1. **P0-1 竞价分片错误崩溃**（[live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py#L170-L185)）：`fetch_fresh_quotes` 遍历 `qt_rich` 时优先透传 `__fetch_errors__` 等元信息键并跳过 `qr["source"]` 读取，消除 `KeyError: 'source'`；联网或分片异常且 `not fresh_ok` 时不再误判休市静默跳过，直接联动触发 `RED_SCAN_FAULT`。
2. **P0-2 `RED_SCAN_FAULT` 文案矛盾与漏清**（[live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py#L459-L465) 及行 `708-741`）：`eod_red_fault` 同步清空 `s4_watch_cands`；`09:25` 触发故障阻断时强制将 `BUY`、`UPGRADE_SWITCH`、`SKIP`、`HOLD_KEEP` 均改写为 `RED_SCAN_FAULT`、置空 `picked`，并在非卖出日重写正文 `parts` 彻底清除「优先顺位买入」「过线前N名竞价」「买新」等买单建议。
3. **P0-3 `L5.3` EOD 排序偏差与 `09:25` 缺失字段静默放行**（[l53_track_guard.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l53_track_guard.py#L117-L263) + [v3_daily_pipeline.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py#L918-L947)）：`apply_l53_guards` 两处排序均补入 `POL` 优先键 `-int(str(x.get("branch") or "") == "POL")`，实测同日 `SG(115分, miss=2)` 与 `POL(105分, miss=0)` 不再误杀 `POL`；`check_0925_nonpol_miss2_veto` 在非 `POL` 缺失 `wave_elo_miss_streak` 或 `mkt_amt_yi <= 0` 时改为 `Fail-Closed` 返回 `red_fault=True`（由 `pick_0925_slot` 阻断顺延）；`T2_CATCHUP` 构造处补齐 `wave_elo_miss_streak`。
4. **P1-4 假 `20/20` 门禁与假 `null_pct=0`**（[l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L2231-L2370) + [l41_live_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l41_live_engine.py#L1044-L1105)）：建立 `_GATE_FEED_DEPS` 对全部 `20` 条门禁逐条校验（含 `G_TOX_90D -> cninfo_notices`），消灭硬编码 `gates=20/20`；移除 `stage="0925"` 的 `MISSING_FEED` 跳过分支；`l41_live_engine.py` 在 `nan_to_num` 前按日统计 Table 1（及 Table 2）原始缺失率并透传 `raw_null_pct` 至 `factor_stats`（全市场 LHB 非空数为 `0` 时亦置 `null_pct=1.0`）。
5. **P1-5 主板 ST `2026-07-06` 起改 `10%` 新规**（[live_auction_scan.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/live_auction_scan.py#L35-L50)）：`_calc_limit_prices` 增加 `trade_date` 参数，仅 `trade_date < "2026-07-06"` 时主板 ST 取 `5%`，`>= "2026-07-06"` 统一按 `Decimal ROUND_HALF_UP` 计算 `10%`。
6. **P1-6 `A1c` 静默丢分片与停牌 `0.00%` 污染**（[l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L521-L625)）：`_fetch_tencent_full_market` 增加重试与 `failed_chunks` 统计，经 `a1c_src_meta` 传回 `critical=True` 并联动 `live_auction_scan.py` 阻断；Tencent 与 QMT 两条路径在 `open_p <= 0` 时均严格置 `open=None` 与 `open_gap_pct=None`。
7. **P2-7 `kpl_zt_theme` 真实时效校验与 `ZSXQ` PIT 透传**（[l41_live_engine.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l41_live_engine.py#L1314-L1323) + [l46_rules.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/l46_rules.py#L1999-L2001) + [v3_daily_pipeline.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py#L954-L956)）：`kpl_zt_theme` 接入文件存在性与 `> 5` 天滞后校验；`attach_zsxq_pit_themes` 透传 `target_date=as_of`。
8. **P2-8 `verify_l53_live_parity.py` 盲区清理与内存压降**（[verify_l53_live_parity.py](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/verify_l53_live_parity.py)）：移除 `2025-09-05` 盲豁免改为显式断言严谨 PIT EOD 集合与 `09:25` `300757` 拦截；`/tmp/l53_parity_off_truth_v1.parquet` 缓存绑定上游脚本 `mtime`；拆分为 4 个独立 `<= 1` 年子进程窗口，将峰值内存压低至 `Peak RSS=137.0 MB` 与 `worker_max=1699.4 MB`（均严格 `< 1750 MB`）；Suite D 补齐全部 8 项漏洞端到端回归单测。

## 三、4 项强制终测实测结果（全部 `exit=0`）

| 验收项目 | 执行命令与范围 | 实测关键输出 | 结论 |
|---|---|---|---|
| 1. 实盘平价与全套回归 | `verify_l53_live_parity.py`（Suite A/B/C/D） | `strict_dates=25/25 PASS`，`cov_fails=0`，`max_sc_diff=0.000007`，`trunc_drift=0.000000`，`Peak RSS=137.0 MB (worker_max=1699.4 MB)`，Suite D 8 项回归全过 | **PASS** |
| 2. 真日终只读演练 (`2026-12-14`) | `v3_daily_pipeline.py --eod --no-push --dry-run --out-json /tmp/w6a_eod_20261214.json` | `[FACTOR_COVERAGE] verified=60/60 \| missing=0 \| gates=20/20 \| status=GREEN`，`rss=1220.4MB`，`slot1=BUY_POL` (`22/37`) | **PASS** |
| 3. `09:25` 竞价只读模拟演练 | `live_auction_scan.py --daily --dry-run --report /tmp/w6a_eod_20261214.json` | `[FACTOR_COVERAGE] verified=60/60 \| missing=0 \| gates=20/20 \| status=GREEN`，`valid_open=5001`，零 `KeyError`/崩溃 | **PASS** |
| 4. 目录核验 + 红队 B 复跑 | `astock2_catalog_ctl.py check` + `w5b_code_overfit_audit.py` | 目录 `32/32` 策略 `100%` 匹配；`RUNTIME_REPROS` 全部 6 项复现漏洞清零（`NO_CRASH` / `false`） | **PASS** |

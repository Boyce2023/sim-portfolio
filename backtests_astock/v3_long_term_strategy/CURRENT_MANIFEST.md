# v3_long_term_strategy 当前生产真源清单（L5.0 · 2026-12-09 生效）

1. **策略版本**：`L5.0`（`L5_CORE_CLEAN`，单仓 100%，`A1c` 09:25 分层，`[-2.0%, +4.5%]` 甜区，`E0` L41 涨停留守 3 日加 20%/9% 厚尾追踪）。
2. **核心 6 规则**：去 `ROT`（仅 `POL`/`US`/`SG`/`PB`）；去 `95.01` 下限锁及 `140` 封顶；`POL` 微盘严踢与 `>180` 亿扣 3 分；`US` 30 日调研加 4 分与 `POL` 60 日大宗加 3 分；星球 U 形（`>25` 加 2 分，沉寂扣 5 分）；`POL` 过线 `n>=2` 门禁。
3. **主线新闻联动**：`mainline_news_helper.py` 只读加载 `daily_theme_top5_journal/latest_news_catalyst.json`，输出 `mainline_news_brief` 并给 Top3 挂主线与避雷提示。
4. **生产入口**：`v3_daily_pipeline.py --eod`（20:30 与 08:35 LaunchAgent，生成 `latest_eod_report.json`）；`live_auction_scan.py --daily`（09:25 LaunchAgent，生成 `latest_0925_scan.txt`）。
5. **评分与状态真源**：`l41_live_engine.py`、`l46_rules.py`、`l48_attention_rules.py`、`v3_live_state.json`。
6. **一致性校验**：`verify_l50_live_parity.py`（验证 2026/11/25 至 2026/12/08 与 `L5_CORE_CLEAN` 回测评分误差 `< 1e-4`）。
7. **历史归档**：`_archive/20261209_l48_before_l50/`（保存切换前全部 `.py` 与 `v3_live_state.json`）。

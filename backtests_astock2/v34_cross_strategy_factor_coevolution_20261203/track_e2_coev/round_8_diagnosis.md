# Round 8 诊断（全打分制市场生态护栏 + 合法持仓人数互哺版校准 · IS）

- 生态护栏(`d9_mkt_zb_rate`/`d9_chinext_vs_ma20`)全写成打分加减项；止损冷却 `cd_stop=3`。
- **纯无持仓版 (Pure_ScoreOnly, thr=88.0)**：EOD IS=1.9737x (n=52, WR=53.85%) | **T+1 09:25 IS=4.964x** (n=61, WR=59.02%, MDD=-42.07%)。
- **含合法持仓人数互哺版 (+V3.3 fund_cnt/top50_pm, thr=86.0)**：EOD IS=2.7128x (WR=45.45%) | T+1 09:25 IS=2.1859x (WR=47.06%)。

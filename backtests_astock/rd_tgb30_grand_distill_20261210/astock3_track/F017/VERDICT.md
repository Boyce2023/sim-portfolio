# 新因子标准审计结论：F017 昨龙虎榜量化砸盘出逃与主力净流出(防守专才LHB拆解)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：防守专才抓大跌票时T-1龙虎榜量化净买与机构净买显著转负，检验T-1量化大幅净卖出(<=-0.25亿)或机构+游资+量化三路合计净流出(<=-0.5亿)作为短线反向扣分/否决信号的有效性
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_quant_net": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_quant_dump": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_smart_out": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 4, "robust_cells": [{"grp": "10cm_3进4", "bucket": "T-1量化净卖<=-0.25亿", "dir": "REV", "sp_21_24_pp": -3.97, "sp_25_26_pp": -0.83, "indep_sp_25_26_pp": -0.59}, {"grp": "10cm_4进5+", "bucket": "T-1量化净买>=+0.3亿(正向对照)", "dir": "POS", "sp_21_24_pp": 0.64, "sp_25_26_pp"`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": false, "passi`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.2948, "dups": []}`

# 新因子标准审计结论：F002 首板前1天深跌洗盘(D0<=-7%)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：MIXED_BY_BOARD
- 资金逻辑：首板前一天盘中或收盘深跌-7%以下洗出恐慌筹码，次日涨停确认主力承接，检验能否作正向加分或反向扣分纳入现役策略打分表
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"d0_ret": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "d0_low": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 13, "robust_cells": [{"grp": "10cm_1进2_断板首阴反包", "bucket": "D0收跌<=-7%", "dir": "POS", "sp_21_24_pp": 1.3, "sp_25_26_pp": 1.38, "indep_sp_25_26_pp": 1.72}, {"grp": "10cm_1进2_断板首阴反包", "bucket": "D0盘中<=-7%", "dir": "POS", "sp_21_24_pp": 0.94, "sp_25_26_pp": 0.86,`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": ["POS_LOW7_+3", "POS_LOW7_+5", "POS_LOW7_+8", "REV_LOW7_-10", "REV_LOW7_VETO"], "flags": ["双向同涨疑似单槽运气噪音(POS与REV均触发提升)", "REV阶梯存在折`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.4932, "dups": []}`

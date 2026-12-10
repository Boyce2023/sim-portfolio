# 新因子标准审计结论：F035 高位20日超涨偏离MA20拉伸透支(小七哥+赵大野)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：杭城小七哥与赵大野均警惕高位拉伸过度：T-1满足20日累计涨幅>=45%且股价偏离20日均线>=25%(极度远离中期均线)时均值回归压力骤增，检验反向扣分/否决效应
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_ma20_stretch": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_ma20_stretch_hi": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 1, "robust_cells": [{"grp": "20cm_1进2", "bucket": "20日涨>=70%且偏离MA20>=35%", "dir": "POS", "sp_21_24_pp": 1.39, "sp_25_26_pp": 1.29, "indep_sp_25_26_pp": 1.41}]}`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": ["REV_-6"], "flags": ["REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.5646, "dups": []}`

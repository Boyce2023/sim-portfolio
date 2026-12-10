# 新因子标准审计结论：F016 昨龙虎榜拉萨散户接盘占比过高(防守专才核心避坑)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：防守专才精准避开大跌股的T-1头号龙虎榜特征是东方财富拉萨散户席位买入占比飙高(中位11.4% vs 看多5.0%)，检验T-1拉萨接盘占比>=12%/15%/20%作为反向扣分或否决因子能否稳定过滤高位接盘大面
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_lasa_pct": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_lasa_hi12": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_lasa_hi18": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 8, "robust_cells": [{"grp": "10cm_1进2", "bucket": "T-1拉萨买入占比>=25%", "dir": "REV", "sp_21_24_pp": -0.44, "sp_25_26_pp": -0.32, "indep_sp_25_26_pp": -0.4}, {"grp": "10cm_3进4", "bucket": "T-1拉萨买入占比>=12%", "dir": "POS", "sp_21_24_pp": 0.8, "sp_25_26_pp": 0.89, "i`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": true, "`
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": ["POS_+3", "REV_-3", "REV_-6", "REV_-9"], "flags": ["双向同涨疑似单槽运气噪音(POS与REV均触发提升)", "POS高原宽度不足2档(孤点风险)"], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": ["POS_+6", "POS_+9", "REV_-3", "REV_-6", "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": false, "max_abs_corr": 0.8386, "dups": [{"strategy": "3to4", "atom_col": "f_T05_no_lh", "corr": -0.8386, "abs_corr": 0.8386, "jaccard": 0.0231, "flag_dup": true}]}`

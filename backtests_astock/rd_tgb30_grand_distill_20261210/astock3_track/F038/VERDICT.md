# 新因子标准审计结论：F038 前期活跃老龙深撤20日高点>=10%反抽接飞刀检验(小土堆+翔宇)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：翔宇研股与小土堆爆金币警惕老周期人气股深撤反抽接飞刀：近20日涨停>=2次但昨日收盘仍较20日高点回撤>=10%(套牢盘沉重)，检验反抽板是二波起爆还是出货诱多
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_deep_dd10_act": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_near_hi_act": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 2, "robust_cells": [{"grp": "20cm_1进2", "bucket": "活跃股(20d涨停>=2)深撤高点<=-10%", "dir": "POS", "sp_21_24_pp": 1.63, "sp_25_26_pp": 1.44, "indep_sp_25_26_pp": 1.64}, {"grp": "20cm_1进2", "bucket": "活跃股(20d涨停>=2)贴20日新高(>=-2%)", "dir": "POS", "sp_21_24_pp": 0.91, "sp`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": ["REV_-8"], "flags": ["REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}`
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": ["REV_-3"], "flags": ["REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": false, "max_abs_corr": 0.6624, "dups": [{"strategy": "1to2", "atom_col": "f_d_ov", "corr": -0.6624, "abs_corr": 0.6624, "jaccard": 0.4923, "flag_dup": true}]}`

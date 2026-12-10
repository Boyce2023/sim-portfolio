# 新因子标准审计结论：F010 双主线/多热题材叠加(翔宇研股)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：POS
- 资金逻辑：昨日涨停同时叠加>=2个当日活跃热题材(各题材>=2只涨停股)，兼顾多条主线发酵共振与跨题材资金承接，溢价高于单题材或无板块孤立涨停股
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"n_hot_themes_t1": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "is_dual_hot_theme": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "in_named_kpl_plate_t1": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0,`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 7, "robust_cells": [{"grp": "10cm_2进3", "bucket": "双/多热题材叠加(n_hot>=2)", "dir": "REV", "sp_21_24_pp": -0.56, "sp_25_26_pp": -0.86, "indep_sp_25_26_pp": -0.89}, {"grp": "10cm_2进3", "bucket": "主板块且双热题材(n_hot>=2且非其他)", "dir": "REV", "sp_21_24_pp": -0.46, "sp_25_2`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": ["REV_-5"], "flags": ["REV阶梯存在折返(轻档2026 OOS下跌>3%而重档反弹)", "REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": `
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.2475, "dups": []}`

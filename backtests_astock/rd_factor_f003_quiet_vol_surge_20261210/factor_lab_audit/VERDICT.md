# 新因子标准审计结论：F003 首板前长期缩量突放量上涨未涨停(张家界试盘阳)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：POS
- 资金逻辑：长期缩量横盘低位股在首板前一天突然出现2倍以上放量上涨但未涨停(先手试盘吸筹)，次日直接涨停启动，检验能否作为正/反向因子纳入现役S4.4各策略打分表
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"d0_vr10": {"all": 99.73, "21_24": 99.59, "25_26": 99.98}, "d0_quiet_surge": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "d0_quiet_surge_low": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 3, "robust_cells": [{"grp": "10cm_2进3", "bucket": "D0强突放量阳(vr>=3x且静默)", "dir": "REV", "sp_21_24_pp": -1.52, "sp_25_26_pp": -2.62, "indep_sp_25_26_pp": -1.34}, {"grp": "20cm_1进2", "bucket": "D0静默突放量阳(vr>=2x,涨>=1.5%)", "dir": "POS", "sp_21_24_pp": 0.68, "sp_25_`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": false, "passi`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.2668, "dups": []}`

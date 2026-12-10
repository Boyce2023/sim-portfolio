# 新因子标准审计结论：F018 昨相对20日均换手爆量透支倍数(单日筹码透支避坑)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：防守专才看空避坑股的T-1相对20日均换手倍数显著偏高，检验T-1换手率达到自身20日均换手4倍以上(爆量透支)时，次日是否易出现筹码断层回落(区别于绝对换手和F008连续两日放量)
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L4)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_turn_ratio20": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_blowoff_4x": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_blowoff_6x": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": [`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 4, "robust_cells": [{"grp": "10cm_1进2", "bucket": "T-1换手/20日均>=4x", "dir": "POS", "sp_21_24_pp": 0.36, "sp_25_26_pp": 0.41, "indep_sp_25_26_pp": 0.4}, {"grp": "10cm_3进4", "bucket": "T-1换手/20日均>=4x", "dir": "POS", "sp_21_24_pp": 0.42, "sp_25_26_pp": 1.82, "ind`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": true, "passing_variants": ["REV_-3", "REV_-6"], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": ["POS_+3"], "flags": ["POS高原宽度不足2档(孤点风险)"], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, `
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.3499, "dups": []}`

# 新因子标准审计结论：F021 昨地天板与巨幅日内振幅透支次日弱开(候猎+米开朗基瑞)

- 日期：2026-12-10 | 时间类别：B_0925竞价(含T日open_ret) | 预期方向：REV
- 资金逻辑：候猎寻龙与米开朗基瑞独门避坑：T-1出现地天板或巨幅低开深水拉涨停(日内振幅>=14%或低开<=-4%且日内拉升>=10%)透支买盘动能，次日尤其弱开(<+2%)极易反杀
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_amp_hi": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_ditian_weak_open": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 2, "robust_cells": [{"grp": "10cm_3进4", "bucket": "T-1巨振幅且今早弱开(<+2%)", "dir": "REV", "sp_21_24_pp": -0.55, "sp_25_26_pp": -3.32, "indep_sp_25_26_pp": -3.1}, {"grp": "10cm_4进5+", "bucket": "T-1巨振幅且今早弱开(<+2%)", "dir": "REV", "sp_21_24_pp": -1.16, "sp_25_26_pp":`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": true, "passin`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": false, "max_abs_corr": 0.646, "dups": [{"strategy": "2to3", "atom_col": "f_P4_1", "corr": 0.646, "abs_corr": 0.646, "jaccard": 0.4582, "flag_dup": true}]}`

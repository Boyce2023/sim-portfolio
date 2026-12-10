# 新因子标准审计结论：F006 T-1尾盘14:30后偷袭封板/烂板晚封

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：前一日14:30后才勉强偷袭封板(含14:00后伴随开板回封)的个股筹码未经充分日内承接检验、主买决心弱，次日晋级易被砸盘兑现，检验其作负向扣分/否决因子的有效性
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_late_seal_1430": {"all": 99.97, "21_24": 99.96, "25_26": 99.98}, "t1_late_seal_1400": {"all": 99.97, "21_24": 99.96, "25_26": 99.98}, "t1_late_reopen": {"all": 99.97, "21_24": 99.96, "25_26": 99.98}, "t1_reopen_ge2_1330": {"all": `
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 8, "robust_cells": [{"grp": "10cm_2进3", "bucket": "T-1晚封且烂板(>=1400且reopen>=1)", "dir": "REV", "sp_21_24_pp": -0.55, "sp_25_26_pp": -1.47, "indep_sp_25_26_pp": -1.96}, {"grp": "10cm_3进4", "bucket": "T-1下午晚封全集(>=1400)", "dir": "REV", "sp_21_24_pp": -1.15, "sp_2`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": ["REV_-3"], "flags": ["REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": false, "max_abs_corr": 1.0, "dups": [{"strategy": "2to3", "atom_col": "f_U4", "corr": -1.0, "abs_corr": 1.0, "jaccard": 1.0, "flag_dup": true}]}`

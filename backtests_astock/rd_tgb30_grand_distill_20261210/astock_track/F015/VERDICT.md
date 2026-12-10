# 新因子标准审计结论：F015 T-1分歧后T0温和弱转强[0%,+3.5%]与一致高开(>6%)分化

- 日期：2026-12-10 | 时间类别：B_0925竞价(T-1分歧+T0开盘可得) | 预期方向：POS
- 资金逻辑：淘股吧18,313条KOL观点审计唯一四季度全正setup(weak_to_strong)及唯一正收益开盘桶(0%~+3%)：个股T-1充分分歧换手/炸板/放量后，次日09:25小幅红开[0%,+3.5%]完成弱转强承接最有效；若直接过热高开>+6%则一致透支接盘应扣分。
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_diverge": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "div_wts_open": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "div_overheat_gt6": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "div_open_bucket": {"all": 100.0, "21_24`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 8, "robust_cells": [{"grp": "10cm_1进2_断板首阴反包", "bucket": "分歧次日中幅高开(3.5%,+6%]", "dir": "REV", "sp_21_24_pp": -0.3, "sp_25_26_pp": -0.57, "indep_sp_25_26_pp": -0.18}, {"grp": "10cm_2进3", "bucket": "分歧次日一致过热高开(>6%)", "dir": "REV", "sp_21_24_pp": -1.26, "sp_25_26`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": true, "passin`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": false, "max_abs_corr": 0.9239, "dups": [{"strategy": "2to3", "atom_col": "f_P5_1", "corr": -0.9239, "abs_corr": 0.9239, "jaccard": 0.0, "flag_dup": true}]}`

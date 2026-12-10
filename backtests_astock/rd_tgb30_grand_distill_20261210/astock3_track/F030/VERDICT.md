# 新因子标准审计结论：F030 早盘封板后盘中炸板回封承压陷阱(作手阿意)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：作手阿意独门避坑：T-1早盘11:30前首封但盘中出现炸板(reopen_cnt>=1)后再回封，说明早盘封单强度不足遭先手砸盘，检验作为反向扣分/否决因子的三期效应
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_am_seal_reopen": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_am_seal_reopen_hi": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 5, "robust_cells": [{"grp": "10cm_1进2", "bucket": "早盘封板盘中炸板回封(全梯队)", "dir": "POS", "sp_21_24_pp": 0.44, "sp_25_26_pp": 0.35, "indep_sp_25_26_pp": 0.31}, {"grp": "10cm_2进3", "bucket": "早盘封板盘中炸板回封(全梯队)", "dir": "POS", "sp_21_24_pp": 0.36, "sp_25_26_pp": 0.53, "`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": true, "passin`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": false, "max_abs_corr": 0.7284, "dups": [{"strategy": "1to2", "atom_col": "f_bon_tp_ht", "corr": 0.7284, "abs_corr": 0.7284, "jaccard": 0.6272, "flag_dup": true}, {"strategy": "3to4", "atom_col": "f_T05_no_lh", "corr": 0.0314, "abs_corr": 0.0314, "jaccard": 0.8214, "flag_dup": tru`

# 新因子标准审计结论：F022 连续两日深水大长腿承接脱力反转(玫瑰抓龙头)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：玫瑰抓龙头独门避坑：连续两日盘中深跌(<=-3.5%)后强行拉起大长腿(收盘较日低>=+5%)代表主力连续护盘消耗过大，次日承接脱力易突发补跌
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_long_leg": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_consec2_long_leg": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 4, "robust_cells": [{"grp": "10cm_1进2", "bucket": "T-1与T-2连续两日深水大长腿", "dir": "REV", "sp_21_24_pp": -0.97, "sp_25_26_pp": -0.86, "indep_sp_25_26_pp": -0.95}, {"grp": "10cm_1进2_断板首阴反包", "bucket": "T-1与T-2连续两日深水大长腿", "dir": "REV", "sp_21_24_pp": -0.4, "sp_25_26_`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": false, "passi`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": false, "max_abs_corr": 0.6443, "dups": [{"strategy": "2to3", "atom_col": "f_P4_1", "corr": 0.6443, "abs_corr": 0.6443, "jaccard": 0.4561, "flag_dup": true}]}`

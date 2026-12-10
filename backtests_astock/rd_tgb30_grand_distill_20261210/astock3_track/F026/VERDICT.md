# 新因子标准审计结论：F026 连板缩量一字无换手筹码断层陷阱(小宝+老李+延边)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：小宝1105、酒馆老李与延边刺客共性避坑：连板>=2且昨日一字封板换手不足自身20日均换手50%(筹码零交换)，开板接力极易遭遇无承接断层A杀
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_yizi_airpocket": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_yizi_2d_streak": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 3, "robust_cells": [{"grp": "10cm_2进3", "bucket": "连续两日一字封板", "dir": "REV", "sp_21_24_pp": -0.89, "sp_25_26_pp": -1.57, "indep_sp_25_26_pp": -1.53}, {"grp": "10cm_3进4", "bucket": "昨>=2板缩量一字(换手<0.5x20d)", "dir": "REV", "sp_21_24_pp": -1.1, "sp_25_26_pp": -1.92`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": false, "passi`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.3237, "dups": []}`

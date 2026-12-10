# 新因子标准审计结论：F025 断板反包首板次日高开>=4%透支陷阱(胖刺猬)

- 日期：2026-12-10 | 时间类别：B_0925竞价(含T日open_ret) | 预期方向：REV
- 资金逻辑：风一样的胖刺猬独门避坑：前期已多次涨停的活跃老龙断板后做反包首板(streak=1且ret_10d>=20%)，次日若非一字大幅高开>=+4%，获利盘密集砸盘极易见顶
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L2_C2)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_rebound_1b": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "rebound_1b_gap4": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 3, "robust_cells": [{"grp": "10cm_1进2", "bucket": "活跃股反包首板+次日高开>=4%", "dir": "REV", "sp_21_24_pp": -0.51, "sp_25_26_pp": -0.79, "indep_sp_25_26_pp": -0.77}, {"grp": "10cm_1进2_断板首阴反包", "bucket": "活跃股反包首板+次日高开>=4%", "dir": "REV", "sp_21_24_pp": -1.7, "sp_25_26_`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": true, "passing_variants": ["REV_-3", "REV_-6", "REV_-9", "REV_VETO"], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd"`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.3111, "dups": []}`

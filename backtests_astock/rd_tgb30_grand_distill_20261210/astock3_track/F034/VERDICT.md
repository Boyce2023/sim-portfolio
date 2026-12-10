# 新因子标准审计结论：F034 高位一字开盘漏单放量T字板转折(米开朗基瑞)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：米开朗基瑞独门避坑：T-1一字涨停开盘(open_ret>=+9.5%)但未能封死一字、盘中漏单放量(is_yizi=0且reopen>=1且换手>=1.5x20日均)形成放量T字板，意味着一致转分歧大资金派发
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L2_C2)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_yizi_leak_vol": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_yizi_leak_hi": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 4, "robust_cells": [{"grp": "10cm_2进3", "bucket": "昨涨停开盘漏单放量T字板", "dir": "POS", "sp_21_24_pp": 0.31, "sp_25_26_pp": 0.58, "indep_sp_25_26_pp": 0.47}, {"grp": "10cm_2进3", "bucket": "高位(>=2板)一字漏单放量T字板", "dir": "POS", "sp_21_24_pp": 0.31, "sp_25_26_pp": 0.58, "i`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": true, "passing_variants": ["POS_+3", "POS_+6", "POS_+9"], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.2808, "dups": []}`

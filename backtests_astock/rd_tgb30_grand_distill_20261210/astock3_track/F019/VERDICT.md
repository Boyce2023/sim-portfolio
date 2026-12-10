# 新因子标准审计结论：F019 昨两融买入占比过热与单日融资净飙升(杠杆拥挤)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：高连板/高热标的在T-1出现融资买入占成交额>=12%且融资净买入占成交额>=2%(散户杠杆蜂拥追高)时，次日分歧踩踏风险显著放大，检验作为正向或反向因子的全市场与单策略效应
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L1)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_rz_share": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_rz_overheat": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_rz_outflow": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 6, "robust_cells": [{"grp": "10cm_1进2_断板首阴反包", "bucket": "T-1融资占比>=12%且净买>=2%", "dir": "POS", "sp_21_24_pp": 0.59, "sp_25_26_pp": 0.79, "indep_sp_25_26_pp": 1.1}, {"grp": "10cm_2进3", "bucket": "T-1融资占比>=12%且净买>=2%", "dir": "POS", "sp_21_24_pp": 1.21, "sp_25_2`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": ["POS_+9"], "flags": ["POS阶梯存在折返(轻档2026 OOS下跌>3%而重档反弹)", "POS高原宽度不足2档(孤点风险)"], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": `
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.2136, "dups": []}`

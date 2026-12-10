# 新因子标准审计结论：F037 无机构公募背书高价微盘连板淘汰(小宝+亿百万)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：小宝1105与亿百万实盘均厌恶无机构审美票：T-1完全无公募持仓(fund_cnt=0)且无龙虎榜机构净买(<=0)，同时股价>=25元或自由流通<=15亿的纯小资金庄股连板易突发流动性崩塌
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(10cm:3to4, 10cm:4to5)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_no_inst_hi_px": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_no_inst_any": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 2, "robust_cells": [{"grp": "10cm_4进5+", "bucket": "零公募零机构+高价(>=25)或微盘(<=15亿)", "dir": "POS", "sp_21_24_pp": 1.76, "sp_25_26_pp": 1.15, "indep_sp_25_26_pp": 1.1}, {"grp": "20cm_2板+", "bucket": "零公募零机构+高价(>=25)或微盘(<=15亿)", "dir": "REV", "sp_21_24_pp": -3.37, "`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": true, "`
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": ["REV_-3"], "flags": ["REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.331, "dups": []}`

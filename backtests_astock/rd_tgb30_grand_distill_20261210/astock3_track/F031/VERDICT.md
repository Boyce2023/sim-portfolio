# 新因子标准审计结论：F031 60日高频涨停活跃基因与午后板豁免(板神+七板吃饭)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：POS
- 资金逻辑：板神看盘与七板吃饭强调资金记忆基因：近60日累计涨停>=4次且包含此前独立波段(zt_cnt_60d>streak)的老妖/高辨识度活跃股，市场记忆深、承接强于普通股
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L4)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_mem_gene4": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_pm_seal_mem": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 3, "robust_cells": [{"grp": "10cm_3进4", "bucket": "60日高频涨停记忆基因(>=4次含前波)", "dir": "REV", "sp_21_24_pp": -0.3, "sp_25_26_pp": -0.3, "indep_sp_25_26_pp": -0.33}, {"grp": "20cm_1进2", "bucket": "午后首板+60日记忆基因(>=3次)", "dir": "POS", "sp_21_24_pp": 0.67, "sp_25_26_pp"`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": true, "passing_variants": ["REV_-3", "REV_-6"], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pas`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.3555, "dups": []}`

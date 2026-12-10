# 新因子标准审计结论：F029 昨高开低走放量真阴线与前日阴线残留负反馈(翔宇研股)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：翔宇研股独门避坑：人气股(近20日涨停>=2)前一日或T-2出现高开>=2%后放量高开低走(intraday_ret<=-3%且换手>=1.5x均换手)留下密集套牢盘，次日接力易遭解套砸盘
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L4, 20cm:L2_C2)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_ho_dump": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t2_ho_dump_before_zt": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": false, "n_robust_cells": 0, "robust_cells": []}`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": true, "passing_variants": ["REV_-3", "REV_-6"], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": true, "passing_variants": ["REV_-6", "REV_-9", "REV_VETO"], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.1992, "dups": []}`

# 新因子标准审计结论：F020 龙头断板杀三四板中位接力避险(96阿明)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：96阿明独门避险：当T-2全市场最高连板龙头(>=4板)在T-1断板收跌时，次日做中位2至4板接力极易被补跌带崩，检验作为反向扣分/否决因子的全市场与单策略效应
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L1)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"mkt_ldr_fail_t1": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "midtier_after_ldr_fail": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": false, "n_robust_cells": 0, "robust_cells": []}`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": ["POS_+9"], "flags": ["POS高原宽度不足2档(孤点风险)"], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.5498, "dups": []}`

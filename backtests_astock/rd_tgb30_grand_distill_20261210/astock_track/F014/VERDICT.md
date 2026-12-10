# 新因子标准审计结论：F014 跌停>=20出清转折与无大跌普反次日高开衰减(南山游龙)

- 日期：2026-12-10 | 时间类别：B_0925竞价(T-1市场宽度+T0开盘跌停可得) | 预期方向：MIXED
- 资金逻辑：南山游龙市场节奏信号：1) T-2或T-1非ST跌停>=20家且T0 09:25开盘跌停<=0.5*T-1跌停(或T-1跌停<0.5*T-2跌停)，老周期恐慌出清拐点，接力胜率与溢价提升；2) T-1未大跌(60日回撤>-6%)却普反(非北交所上涨>=78%)，次日预期分歧，追高开应衰减。
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L1)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"dt20_clearing_turn": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "dt20_turn_open": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "broad_rebound_fade": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "broad_fade_high_open": {"al`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 3, "robust_cells": [{"grp": "10cm_2进3", "bucket": "无大跌普反次日(上证A指回撤>-6%)", "dir": "POS", "sp_21_24_pp": 0.52, "sp_25_26_pp": 0.67, "indep_sp_25_26_pp": 0.61}, {"grp": "20cm_1进2", "bucket": "跌停>=20出清拐点(T-2/T-1>=20且跌停腰斩)", "dir": "POS", "sp_21_24_pp": 0.36, "sp_2`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": ["REV_-3"], "flags": ["REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.447, "dups": []}`

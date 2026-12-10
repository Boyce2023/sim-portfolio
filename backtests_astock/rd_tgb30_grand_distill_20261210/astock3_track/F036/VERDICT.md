# 新因子标准审计结论：F036 全市场一字板家数极端情绪开关(延边刺客)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：POS
- 资金逻辑：延边刺客把全市场一字涨停总家数当作情绪强弱硬锚：T-1全市场一字板>=15家代表强共识主升/高潮，<=2家代表极冷退潮，双向检验全市场一字家数极端区间的策略效应
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(10cm:2to3)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_mkt_yizi_cnt": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_yizi_hot15": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_yizi_cold2": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": [`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 1, "robust_cells": [{"grp": "20cm_2板+", "bucket": "昨全市场一字板<=2家(极冷弱情绪)", "dir": "POS", "sp_21_24_pp": 1.0, "sp_25_26_pp": 1.45, "indep_sp_25_26_pp": 1.13}]}`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": true, "passing_variants": ["REV_-8", "REV_-12"], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4"`
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": false, "passi`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.438, "dups": []}`

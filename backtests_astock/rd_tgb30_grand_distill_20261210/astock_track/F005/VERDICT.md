# 新因子标准审计结论：F005 T-1同题材/同板块个股核按钮(天地板或一字跌停)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：T-1同KPL热点题材(缺KPL则回退PIT申万二级)出现其他非ST个股天地板或一字跌停核按钮时，板块情绪与接力资金风险偏好骤降，检验其作为次日打板负向扣分/否决因子的有效性
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_theme_nuke_any": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_theme_nuke_kpl20": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_theme_nuke_kpl5": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_theme_nuke_tdb": {"a`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 11, "robust_cells": [{"grp": "10cm_1进2_断板首阴反包", "bucket": "T-1纯SW2同板块核按钮", "dir": "REV", "sp_21_24_pp": -1.63, "sp_25_26_pp": -1.89, "indep_sp_25_26_pp": -1.8}, {"grp": "10cm_2进3", "bucket": "T-1同题材(KPL优先+SW2兜底)核按钮", "dir": "REV", "sp_21_24_pp": -0.63, "sp_25`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": ["POS_+25"], "flags": ["POS高原宽度不足2档(孤点风险)"], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65`
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": false, "passi`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.2278, "dups": []}`

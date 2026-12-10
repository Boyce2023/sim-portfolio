# 新因子标准审计结论：F011 题材独苗孤立板与身位被卡小弟(小土堆+南山游龙)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：POS
- 资金逻辑：连板股所属最强题材全天涨停仅1家无发酵(独苗孤立板)或同题材存在更高连板/早30分钟以上放量卡位龙头(身位被卡小弟)均面临补跌或资金分流；反之有板块助攻的唯一最高标溢价占优
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"strongest_theme_zt_cnt": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "isolated_no_followup": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "suppressed_follower": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "is_theme_sole_le`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 4, "robust_cells": [{"grp": "10cm_3进4", "bucket": "独苗孤立连板(>=2板且最强题材<=1涨停)", "dir": "POS", "sp_21_24_pp": 1.16, "sp_25_26_pp": 1.21, "indep_sp_25_26_pp": 1.48}, {"grp": "10cm_4进5+", "bucket": "身位被卡小弟(高标或早30m+大额封板压制)", "dir": "REV", "sp_21_24_pp": -1.03, "sp_25`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": true, "passin`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": false, "max_abs_corr": 0.7517, "dups": [{"strategy": "2to3", "atom_col": "f_P2_4", "corr": -0.7517, "abs_corr": 0.7517, "jaccard": 0.7059, "flag_dup": true}]}`

# 新因子标准审计结论：F009 突破近20日全市场最高连板高度压制(96阿明)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：POS
- 资金逻辑：个股昨日连板高度站上或临近前20交易日([T-21..T-2])全市场非ST主板最高连板天花板，突破空间压制，溢价高于仍受制于前高2板以上的中低位股
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L1)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"prev_20d_mkt_max_streak": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "stk_t1": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "mkt_space_ratio": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "stk_minus_cap": {"all": 100.0, "2`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 5, "robust_cells": [{"grp": "10cm_4进5+", "bucket": "破20日高度上限(streak>=cap)", "dir": "POS", "sp_21_24_pp": 1.05, "sp_25_26_pp": 3.04, "indep_sp_25_26_pp": 3.32}, {"grp": "10cm_4进5+", "bucket": "临近20日上限(streak==cap-1)", "dir": "POS", "sp_21_24_pp": 1.95, "sp_25_`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": ["REV_-3"], "flags": ["REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.3414, "dups": []}`

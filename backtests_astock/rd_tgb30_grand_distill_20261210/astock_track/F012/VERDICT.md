# 新因子标准审计结论：F012 同题材高位核心负反馈开盘是否停止(庄哥说股)

- 日期：2026-12-10 | 时间类别：B_0925竞价(T-1题材核心+T0开盘可得) | 预期方向：MIXED
- 资金逻辑：庄哥说股核心规则：同题材高辨识度核心(20日涨停>=2)在T-1大跌(<=-7%或跌停)后，若T0 09:25仍低开<=-3%(负反馈未止)，板块抛压未清应回避；若T0 09:25平开高开>=0%(负反馈停止修复)，板块可能迎来真正修复。
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"theme_neg_fb_unstopped": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "theme_neg_fb_repaired": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "theme_neg_peer_cnt": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "theme_neg_fb_sta`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 5, "robust_cells": [{"grp": "10cm_2进3", "bucket": "核心负反馈深低开未止(T0<= -5%)", "dir": "REV", "sp_21_24_pp": -1.52, "sp_25_26_pp": -1.4, "indep_sp_25_26_pp": -1.46}, {"grp": "10cm_2进3", "bucket": "核心负反馈弱开中性(-3%<T0<0%)", "dir": "POS", "sp_21_24_pp": 0.76, "sp_25_26_`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": ["POS_+10"], "flags": ["POS高原宽度不足2档(孤点风险)"], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65`
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": ["REV_-3"], "flags": ["REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.2791, "dups": []}`

# 新因子标准审计结论：F007 T-1逆指数/共振指数 x T0 09:25大盘高开背离矩阵

- 日期：2026-12-10 | 时间类别：B_0925竞价(T-1收盘+T0 09:25开盘可得) | 预期方向：REV
- 资金逻辑：1)T-1逆指数大涨(idx<=-0.5%)而T0 09:25大盘高开反弹(>=+0.3%)时逆指数抱团股预期落空；2)T-1顺指数共振大涨(idx>=+0.5%)且T0大盘高开修复却自身低开杀跌(open_ret<-1%)为典型背叛弱股；检验该负向矩阵能否作减分/否决因子
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_idx_ret": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t0_idx_open_ret": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "f007_anti_idx_trapped": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "f007_idx_res_betray": {"all": 1`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 4, "robust_cells": [{"grp": "10cm_1进2_断板首阴反包", "bucket": "T-1逆指数大涨+T0大盘续跌(<= -0.3%)", "dir": "POS", "sp_21_24_pp": 0.36, "sp_25_26_pp": 1.74, "indep_sp_25_26_pp": 0.59}, {"grp": "10cm_2进3", "bucket": "T-1逆指数大涨+T0大盘续跌(<= -0.3%)", "dir": "REV", "sp_21_24_pp": -`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": ["POS_+3", "REV_-3"], "flags": ["双向同涨疑似单槽运气噪音(POS与REV均触发提升)", "POS高原宽度不足2档(孤点风险)", "REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": ["POS_+6"], "flags": ["POS高原宽度不足2档(孤点风险)"`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.225, "dups": []}`

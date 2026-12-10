# 新因子标准审计结论：F008 连续2日爆量承接vs单日首次爆量(小宝1105)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：POS
- 资金逻辑：单日首次突放巨量(D-1>=2.2倍前10日均且D-2<1.5倍)筹码尚未充分换手承接，次日抛压重；连续2日放量承接(D-2与D-1均>=1.8倍且D-1日内与全天收涨)换手充分，溢价更稳
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"vr10_t1": {"all": 99.9, "21_24": 99.85, "25_26": 100.0}, "vr10_t2": {"all": 99.9, "21_24": 99.85, "25_26": 100.0}, "consec_2d_vol_ok": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "first_day_vol_spike_only": {"all": 100.0, "21_24"`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 2, "robust_cells": [{"grp": "20cm_1进2", "bucket": "连续2日爆量承接(D-2/D-1>=1.8x且收阳)", "dir": "POS", "sp_21_24_pp": 0.4, "sp_25_26_pp": 0.37, "indep_sp_25_26_pp": 0.4}, {"grp": "20cm_2板+", "bucket": "温和正常量能(非上述两类)", "dir": "REV", "sp_21_24_pp": -2.0, "sp_25_26_pp": `
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": false, "passi`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.4427, "dups": []}`

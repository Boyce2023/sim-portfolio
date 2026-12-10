# 新因子标准审计结论：F032 重点监控或监管风险期竞价高开否决(胖刺猬+候猎+九凤)

- 日期：2026-12-10 | 时间类别：B_0925竞价(含T日open_ret) | 预期方向：REV
- 资金逻辑：胖刺猬、候猎寻龙与九凤盘龙均高度警惕监管压制期高开：当T-1处于重点监控(zdjk_active)或近10日监管风险公告(reg_risk_10d>=1)且今早高开>=+2%时，先手借高开兑现极易砸盘
- 终局裁决：**FAIL**（未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_reg_flag": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "reg_gap_up2": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}}, "truncation_drift": 0.0, "issues": []}`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 1, "robust_cells": [{"grp": "10cm_4进5+", "bucket": "重点监控/近10日监管风险(全开盘)", "dir": "REV", "sp_21_24_pp": -2.67, "sp_25_26_pp": -0.76, "indep_sp_25_26_pp": -0.36}]}`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": false, "passi`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.1289, "dups": []}`

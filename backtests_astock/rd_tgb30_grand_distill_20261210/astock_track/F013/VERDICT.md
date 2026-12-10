# 新因子标准审计结论：F013 近5日高标与异动次日反馈生态开关(候猎寻龙/庄哥说股)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：候猎寻龙/庄哥说股规则：前5个交易日(截至T-1收盘)市场4板及以上高标或10日100%异动股次日平均收益<=-2.5%或大面率(<= -5%或跌停)>=50%时，高位接力负反馈生态极差，高标接力(3进4/4进5/2进3)应降分或空仓回避。
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L1)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"abn_5d_avg_ret": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "abn_5d_loss5_rate": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "abn_5d_n": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "abn_neg_eco": {"all": 100.0, "21_24": `
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 5, "robust_cells": [{"grp": "10cm_1进2", "bucket": "强负反馈生态(近5日高标均跌<=-2.5%或大面>=50%)", "dir": "POS", "sp_21_24_pp": 0.35, "sp_25_26_pp": 0.71, "indep_sp_25_26_pp": 0.84}, {"grp": "10cm_1进2", "bucket": "强负反馈大面率>=50%", "dir": "POS", "sp_21_24_pp": 0.34, "sp_25_26_`
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": ["REV_-5"], "flags": ["REV高原宽度不足2档(孤点风险)"], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.2739, "dups": []}`

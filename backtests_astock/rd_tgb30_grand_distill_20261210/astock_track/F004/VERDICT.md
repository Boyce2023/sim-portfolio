# 新因子标准审计结论：F004 10d100%异动软突破(0..+3%)vs强力高举冲破(>5%)

- 日期：2026-12-10 | 时间类别：A_盘前固定(T-1收盘可算) | 预期方向：REV
- 资金逻辑：T-1以0%~+3%刚压线触发10日100%异动(差一分钱没控住、力度不强不弱)，次日最易遭资金恐慌抢跑或监管压制；而>5%高举冲破者强资金锁仓且顺势重置窗口；另检验擦边未破(剩余空间0~2%)是否提前分流避险
- 终局裁决：**CANDIDATE_FOR_GATE5**（通过单策略高原与正交门(20cm:L1)，立即进入Gate 5全仓S4.4前视镜+去运气检验）

## 各关自动裁决
- `gate0`: `{"gate": "Gate0_PIT", "pass": true, "data_as_of_date": "2026-12-09", "coverage_pct": {"t1_abn10_over": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_abn10_space": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_abn10_soft": {"all": 100.0, "21_24": 100.0, "25_26": 100.0}, "t1_abn10_strong": {"all": 100.0, "21_`
- `gate1`: `{"gate": "Gate1_FullMarket", "pass": true, "n_robust_cells": 2, "robust_cells": [{"grp": "10cm_4进5+", "bucket": "T-1强力高举破10d100(>5%)", "dir": "POS", "sp_21_24_pp": 3.2, "sp_25_26_pp": 0.62, "indep_sp_25_26_pp": 0.62}, {"grp": "10cm_4进5+", "bucket": "T-1紧邻门槛(空间0..5%)", "dir": "REV", "sp_21_24_pp": -2.21, "sp_25_26_pp": `
- `gate23_10cm`: `{"1to2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 7.67, "2025": 11.28, "2026_oos": 2.92, "5Y": 252.9, "mdd": 23.55}}, "2to3": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 47.21, "2025": 1.54, "2026_oos": 3.66, "5Y": 266.84, "mdd": 30.65}}, "3to4": {"pass": false, `
- `gate23_20cm`: `{"L4": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 20.19, "2025": 3.63, "2026_oos": 2.93, "5Y": 214.68, "mdd": 49.5}}, "L2_C2": {"pass": false, "passing_variants": [], "flags": [], "base": {"21_24": 0.34, "2025": 1.11, "2026_oos": 5.53, "5Y": 2.09, "mdd": 76.22}}, "L1": {"pass": true, "passin`
- `gate4`: `{"gate": "Gate4_Orthogonality", "pass": true, "max_abs_corr": 0.0325, "dups": []}`

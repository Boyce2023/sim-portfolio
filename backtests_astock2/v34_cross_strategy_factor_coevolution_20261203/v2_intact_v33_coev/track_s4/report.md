# 美股映射（S4）Wave 1B-V2 健全底盘协同演化报告 — 裁决：No Go
- 核心裁决：**No Go**（IS=2.201x vs 2.182x | VAL_EX=3.498x vs 3.662x | VAULT=0.992x vs 1.062x | FULL=7.586x vs 8.424x (2026-11-27 ref 7.0575x)）
- 截断零漂移：`passed=True`；单调性：IS=`-0.0223`，OOS=`0.0011`

## 7 项战绩对照（Mode B 30bps 为主）
| 方案 | 笔数/胜率 | 均赚/中位 | IS | VAL(ex924) | VAULT | FULL 30bps(ModeA) | MDD | 日均bps | 均持 | 120bps | ex3 | CSI300超额 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 美股映射_健全V3.3原版(118) | 18 / 66.7% | +15.06% / +8.27% | 2.182x (8t) | 3.662x (7t) | 1.062x (3t) | 8.424x (63.15x) | -27.33% | 14.87 | 20.0d | 7.162x | 1.991x | +764.1% |
| 美股映射_健全互哺V2(69.5) | 17 / 70.6% | +14.88% / +9.52% | 2.201x (8t) | 3.498x (7t) | 0.992x (2t) | 7.586x (37.20x) | -19.82% | 14.14 | 20.0d | 6.508x | 1.903x | +680.3% |
| 消融_仅正加分(69.5) | 18 / 72.2% | +14.37% / +8.27% | 2.171x (8t) | 3.498x (7t) | 1.062x (3t) | 8.008x (49.34x) | -27.33% | 14.52 | 20.0d | 6.809x | 2.009x | +722.6% |

## R1-R9 三段演化台账（VAULT 严格物理封仓）
| Round | Thr | IS Mult (n, WR, MDD) | IS Rho | VAL(ex924) | Note |
|---|---|---|---|---|---|
| R1_Intact_Parity | 68.0 | 2.182x (8t, 62.5%, -25.6%) | -0.0340 | locked | Exact V3.3 S4>=118 + strict(-25 soft) -> 68.0 parity |
| R2_Add_Pos_Tier | 68.0 | 1.567x (9t, 66.7%, -27.2%) | -0.0295 | locked | Add br_cov_accel + sw2_d5 + LHB + hr30b*qcore |
| R3_Add_Soft_Anti_VAL1 | 68.0 | 1.567x (9t, 66.7%, -27.2%) | -0.0223 | 3.498x(7t) | Add soft anti (sw2_d5<0.30, ma60>=0.10, hr30b<1.75, sc60<0) (VAL chk 1) |
| R4_Anti_Only_IS | 68.0 | 2.212x (8t, 62.5%, -27.4%) | -0.0263 | locked | Check pure anti contribution in IS |
| R5_Thr_695_IS | 69.5 | 2.201x (8t, 75.0%, -16.3%) | -0.0223 | locked | Check thr=69.5 selectivity in IS |
| R6_Thr_695_VAL2 | 69.5 | 2.201x (8t, 75.0%, -16.3%) | -0.0223 | 3.498x(7t) | Evaluate thr=69.5 on VAL (VAL chk 2) |
| R7_Mod_Anti_08_IS | 68.0 | 1.567x (9t, 66.7%, -27.2%) | -0.0236 | locked | Check softer 0.8x anti weight in IS |
| R8_Strong_Anti_12_IS | 68.0 | 1.567x (9t, 66.7%, -27.2%) | -0.0213 | locked | Check 1.2x anti weight in IS |
| R9_Lock_PreVault_VAL3 | 69.5 | 2.201x (8t, 75.0%, -16.3%) | -0.0223 | 3.498x(7t) | Freeze R9 (thr=69.5: IS wr=75%, MDD=-16.3%) pre-VAULT (VAL chk 3) |

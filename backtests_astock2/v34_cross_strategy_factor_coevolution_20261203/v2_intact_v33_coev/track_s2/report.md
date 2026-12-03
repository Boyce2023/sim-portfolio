# 轮动（S2）Wave 1B-V2 健全底盘协同演化报告 — 裁决：Go
- 核心裁决：**Go**（IS=1.425x vs 1.286x | VAL_EX=8.439x vs 4.920x | VAULT=14.204x vs 10.030x | FULL=36.590x vs 12.887x）
- 截断零漂移：`passed=True`；单调性：IS=`0.0277`，OOS=`0.0049`

## 7 项战绩对照（Mode B 30bps 为主）
| 方案 | 笔数/胜率 | 均赚/中位 | IS | VAL(ex924) | VAULT | FULL 30bps(ModeA) | MDD | 日均bps | 均持 | 120bps | ex3 | CSI300超额 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 轮动_健全Qcore原版(91) | 77 / 52.0% | +6.13% / +0.82% | 1.286x (37t) | 4.920x (18t) | 10.030x (22t) | 12.887x (77445885.91x) | -58.84% | 17.84 | 10.1d | 6.439x | 1.932x | +1210.5% |
| 轮动_健全互哺V2(68.0) | 75 / 53.3% | +7.65% / +1.96% | 1.425x (37t) | 8.439x (17t) | 14.204x (21t) | 36.590x (27955746.01x) | -56.86% | 25.12 | 10.2d | 18.614x | 5.486x | +3580.7% |
| 消融_仅正加分(68.0) | 77 / 52.0% | +6.06% / +0.82% | 1.239x (37t) | 4.920x (18t) | 7.084x (22t) | 11.798x (98816081.30x) | -57.16% | 17.22 | 10.1d | 5.895x | 1.769x | +1101.6% |
| 参考_V33实盘续尾bug版 | 78 / 44.9% | +3.07% / -2.91% | 0.305x (38t) | 5.619x (18t) | 3.273x (22t) | 1.484x (185826634.44x) | -77.52% | 2.75 | 10.1d | 0.735x | 0.222x | +70.1% |

## R1-R9 三段演化台账（VAULT 严格物理封仓）
| Round | Thr | IS Mult (n, WR, MDD) | IS Rho | VAL(ex924) | Note |
|---|---|---|---|---|---|
| R1_Intact_Qcore_Parity | 68.0 | 1.286x (37t, 59.5%, -57.1%) | -0.0018 | locked | Exact Qcore>=91 -> 68.0 & s2_tie_orig parity |
| R2_Add_PMNF_Dry | 68.0 | 1.636x (37t, 62.2%, -57.1%) | -0.0018 | locked | Add V2 Top50 PM new face * hr10_dry tier lift |
| R3_Add_E3_LHB_VAL1 | 68.0 | 1.239x (37t, 59.5%, -57.2%) | -0.0018 | 4.920x(18t) | Add E3 clean LHB inst-Lhasa>=0.15 tier lift (VAL chk 1) |
| R4_Add_E2_Stealth_Dry | 68.0 | 1.239x (37t, 59.5%, -57.2%) | -0.0018 | locked | Add E2 stealth_wake>=0.65 & hr10_min10>=0.65 tier lift |
| R5_Add_Soft_Anti_Core | 68.0 | 1.425x (37t, 56.8%, -56.9%) | 0.0277 | locked | Activate soft anti (-4.5 LHBneg, -3 Lhasa, -3 climax, -4.5 reg/s5a) |
| R6_Check_Plateau_VAL2 | 69.5 | 1.425x (37t, 56.8%, -56.9%) | 0.0277 | 8.439x(17t) | Check thr=69.5 plateau invariance (VAL chk 2) |
| R7_Anti_Scale_08_IS | 68.0 | 1.425x (37t, 56.8%, -56.9%) | 0.0223 | locked | Test softer 0.8x anti weight in IS |
| R8_Thr_665_IS | 66.5 | 0.816x (38t, 50.0%, -66.2%) | 0.0277 | locked | Test relaxed thr=66.5 in IS |
| R9_Lock_PreVault_VAL3 | 68.0 | 1.425x (37t, 56.8%, -56.9%) | 0.0277 | 8.439x(17t) | Freeze R9 champion (thr=68.0) pre-VAULT (VAL chk 3) |

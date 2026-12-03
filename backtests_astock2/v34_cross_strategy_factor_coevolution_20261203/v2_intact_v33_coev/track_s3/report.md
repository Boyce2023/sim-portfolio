# 主升浪（S3）Wave 1B-V2 健全底盘协同演化报告 — 裁决：Go
- 核心裁决：**Go**（IS=7.213x vs 2.441x | VAL_EX=2.034x vs 0.888x | VAULT=1.693x vs 1.358x | FULL=16.039x vs rebuilt 2.036x (Dec2 ref 5.833x)）
- 截断零漂移：`passed=True`；单调性：IS=`0.0266`，OOS=`-0.0045`

## 7 项战绩对照（Mode B 30bps 为主）
| 方案 | 笔数/胜率 | 均赚/中位 | IS | VAL(ex924) | VAULT | FULL 30bps(ModeA) | MDD | 日均bps | 均持 | 120bps | ex3 | CSI300超额 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 主升浪_健全重跑原版(118) | 50 / 46.0% | +3.34% / -2.33% | 2.441x (20t) | 0.888x (13t) | 1.358x (16t) | 2.036x (222987.50x) | -81.83% | 4.96 | 10.0d | 1.297x | 0.427x | +125.3% |
| 主升浪_健全互哺V2(68.0) | 40 / 52.5% | +10.11% / +2.90% | 7.213x (17t) | 2.034x (10t) | 1.693x (13t) | 16.039x (22982.85x) | -46.59% | 19.37 | 10.1d | 11.185x | 2.574x | +1525.7% |
| 主升浪题材脉冲_重跑原版(118) | 52 / 51.9% | +4.01% / +0.32% | 1.717x (21t) | 0.914x (14t) | 2.567x (18t) | 3.130x (329517.14x) | -82.07% | 7.96 | 10.2d | 1.959x | 0.657x | +234.8% |
| 主升浪题材脉冲_互哺V2(68) | 43 / 51.2% | +9.44% / +3.68% | 4.729x (17t) | 1.398x (11t) | 3.137x (15t) | 16.964x (33045.69x) | -60.09% | 19.76 | 10.1d | 11.514x | 2.849x | +1618.2% |
| 消融_仅正加分(68.0) | 50 / 46.0% | +3.53% / -2.33% | 2.699x (20t) | 0.888x (13t) | 1.336x (16t) | 2.214x (235808.32x) | -79.91% | 5.55 | 10.0d | 1.411x | 0.465x | +143.2% |

## R1-R9 三段演化台账（VAULT 严格物理封仓）
| Round | Thr | IS Mult (n, WR, MDD) | IS Rho | VAL(ex924) | Note |
|---|---|---|---|---|---|
| R1_Intact_Parity | 68.0 | 2.441x (20t, 50.0%, -50.0%) | -0.0096 | locked | Exact S3 orig>=118 -> 68.0 parity |
| R2_Theme_Parity | 68.0 | 1.717x (21t, 42.9%, -59.0%) | -0.0163 | locked | Exact S3_Theme_SecIn20>=118 -> 68.0 parity |
| R3_Orig_Anti_VAL1 | 68.0 | 4.504x (16t, 50.0%, -46.6%) | 0.0266 | 2.034x(10t) | Add soft anti (fmv<25/LHBneg/rt20>=14/k2) on Orig (VAL chk 1) |
| R4_Orig_PosAnti | 68.0 | 7.213x (17t, 52.9%, -45.5%) | 0.0266 | locked | Add positive S4 us_ex20 + E3 LHB/mv55 + V2 inst_st on Orig |
| R5_Theme_PosAnti | 68.0 | 4.729x (17t, 41.2%, -43.5%) | 0.0165 | locked | Test positive + anti on Theme_SecIn20 skeleton |
| R6_Thr_695_VAL2 | 69.5 | 5.535x (17t, 52.9%, -44.1%) | 0.0266 | 1.486x(9t) | Test thr=69.5 on Orig Pos+Anti (VAL chk 2) |
| R7_Anti_08_IS | 68.0 | 7.213x (17t, 52.9%, -45.5%) | 0.0192 | locked | Test softer 0.8x anti weight in IS |
| R8_Theme_Anti08_IS | 68.0 | 4.729x (17t, 41.2%, -43.5%) | 0.0097 | locked | Test softer 0.8x anti on Theme_SecIn20 in IS |
| R9_Lock_PreVault_VAL3 | 68.0 | 7.213x (17t, 52.9%, -45.5%) | 0.0266 | 2.034x(10t) | Freeze R9 champion pre-VAULT (VAL chk 3) |

# 政策（S1）Wave 1B-V2 健全底盘协同演化报告 — 裁决：Go

- 核心裁决：**Go**（IS=3.128x vs 2.614x | VAL_EX=1.697x vs 1.697x | VAULT=1.091x vs 1.091x | FULL=5.917x vs 4.943x）
- 截断零漂移（2024-12-31）：`passed=True`，score diff=`0.0`，ret diff=`0.0`
- 单调性：IS Spearman=`0.0758`，OOS Spearman=`0.1289`
- 2026-04-08 `300139` 晓程科技盲测：`[{'date': '2026-04-08', 'code': '300139', 'score_v33_orig': 123, 'sc_s1_v2_pos': 65.28, 'sc_s1_v2_anti': -9.5, 'sc_s1_v2': 55.78, 'd1_real_turn_5d': 25.285869598388672}]`

## 7 项战绩对照（Mode B 30bps 为主）
| 方案 | 笔数/胜率 | 均赚/中位 | IS | VAL(ex924) | VAULT | FULL 30bps(ModeA) | MDD | 日均bps | 均持 | 120bps | ex3 | CSI300超额 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 政策_健全V3.3原版(125) | 11 / 72.7% | +19.33% / +12.56% | 2.614x (5t) | 1.697x (4t) | 1.091x (2t) | 4.943x (31.45x) | -41.32% | 11.15 | 36.5d | 4.500x | 1.248x | +416.1% |
| 政策_健全互哺V2(68) | 10 / 80.0% | +22.90% / +12.72% | 3.128x (4t) | 1.697x (4t) | 1.091x (2t) | 5.917x (26.70x) | -41.32% | 12.41 | 36.2d | 5.435x | 1.494x | +513.4% |
| 消融_仅正加分(68) | 11 / 72.7% | +19.33% / +12.56% | 2.614x (5t) | 1.697x (4t) | 1.091x (2t) | 4.943x (31.45x) | -41.32% | 11.15 | 36.5d | 4.500x | 1.248x | +416.1% |

## R1-R9 三段演化台账（VAULT 严格物理封仓）
| Round | Thr | IS Mult (n, WR, MDD) | IS Rho | VAL(ex924) | Note |
|---|---|---|---|---|---|
| R1_Intact_Parity | 65.0 | 2.614x (5t, 80.0%, -29.7%) | 0.0052 | locked | Exact V3.3 score_v33_orig>=125 -> 65.0 parity |
| R2_Add_E2_Headroom | 66.0 | 2.614x (5t, 80.0%, -29.7%) | 0.0105 | locked | Add bounded E2 hr10/hr30_bench/stealth_wake/dd120*hr10_dry |
| R3_Add_E3_Scale_VAL1 | 67.0 | 2.614x (5t, 80.0%, -29.7%) | 0.0129 | 1.697x(4t) | Add bounded E3 eff*CLV + real_fmv>=40/65 (VAL chk 1) |
| R4_Add_S3S4_InstLead | 68.0 | 2.614x (5t, 80.0%, -29.7%) | 0.0156 | locked | Add V2 inst_lead_vs_retail + KPL_inst + US60 |
| R5_Add_Soft_Anti | 67.0 | 3.128x (4t, 100.0%, -22.5%) | 0.0717 | locked | Activate soft anti-penalties (real_turn_5d, Lhasa, climax, reg, micro<25) |
| R6_Thr_Sweep_VAL2 | 68.5 | 3.128x (4t, 100.0%, -22.5%) | 0.0717 | 1.697x(4t) | Test centered thr=68.5 preserving policy conviction bar (VAL chk 2) |
| R7_Tune_IS_Soft_W | 68.0 | 3.128x (4t, 100.0%, -22.5%) | 0.0758 | locked | Balance centered cross-strategy boost & full anti weight in IS |
| R8_Boundary_Test_69 | 69.0 | 3.046x (4t, 100.0%, -22.5%) | 0.0758 | locked | Test tighter thr=69.0 in IS plateau |
| R9_Lock_PreVault_VAL3 | 68.0 | 3.128x (4t, 100.0%, -22.5%) | 0.0758 | 1.697x(4t) | Freeze R9 champion (thr=68.0 center of plateau) pre-VAULT (VAL chk 3) |

# S2（轮动）10 轮演化诊断（裁决：GO）
- **入选阶段**：`Stage2B_Cross_Thermo_FullPIT`
- **裁决理由**：保留tie_orig连续锚定并叠加PM持仓、T收盘板块死叙事反攻与T17:30龙虎榜拉萨排雷：IS由1.362x升至1.553x(min15=1.42x)，VAL_EX924最低格由0.787x翻倍至1.482x，VAULT连续切片2.237x(原2.215x)，全周期13.651x升至15.722x，15格最低由4.59x升至10.37x。

## Round 1 至 Round 9（严格锁定 VAULT，仅看 IS 与 VAL_EX924）
| Round | Layer | IS Mult | IS min15 | VAL_EX924 | VAL min15 |
|---|---|---:|---:|---:|---:|
| R1_Native | Base | 1.362x | 1.25x | 3.676x | 0.79x |
| R2_Cross_Init | Cross_LE1500 | 1.224x | 1.22x | 3.536x | 1.20x |
| R3_Cross_VAL_Chk | Cross_LE1500 | 1.224x | 1.15x | 3.536x | 1.20x |
| R4_Cross_Lock | Cross_LE1500 | 1.224x | 1.15x | 3.536x | 1.20x |
| R5_Thm_A_Init | Thm_LE1500 | 0.942x | 0.79x | 3.536x | 1.20x |
| R6_Thm_A_VAL_Chk | Thm_LE1500 | 0.923x | 0.69x | 3.069x | 0.75x |
| R7_Thm_A_Lock | Thm_LE1500 | 0.923x | 0.69x | 3.069x | 0.75x |
| R8_Thm_B_Init | Thm_FullPIT | 1.553x | 1.42x | 3.676x | 1.48x |
| R9_Thm_B_Lock | Thm_FullPIT | 1.553x | 1.42x | 3.676x | 1.48x |

## Round 10 单次 VAULT 开箱消融（连续资金曲线切片）
| Stage | FULL 12-02 | ex-top3 | IS | VAL_EX924 | VAULT | 50 bps | 120 bps | FULL min15 | trunc diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage0_Native | 13.651x (77t) | 2.047x | 1.362x | 3.676x | 2.215x (21t) | 11.702x | 6.825x | 4.59x | 0.0e+00 |
| Stage1_Cross_Only | 13.228x (77t) | 1.983x | 1.224x | 3.536x | 2.483x (21t) | 11.339x | 6.614x | 10.61x | 0.0e+00 |
| Stage2A_Cross_Thermo_LE1500 | 14.048x (77t) | 2.106x | 0.923x | 3.069x | 4.028x (21t) | 12.043x | 7.024x | 9.06x | 0.0e+00 |
| Stage2B_Cross_Thermo_FullPIT | 15.722x (77t) | 2.357x | 1.553x | 3.676x | 2.237x (21t) | 13.477x | 7.861x | 10.37x | 0.0e+00 |

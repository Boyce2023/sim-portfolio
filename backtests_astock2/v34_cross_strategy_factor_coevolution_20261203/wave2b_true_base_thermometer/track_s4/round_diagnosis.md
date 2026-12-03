# S4（美股映射）10 轮演化诊断（裁决：CONDITIONAL_GO_STAGE1_OR_2B）
- **入选阶段**：`Stage2B_Cross_Thermo_FullPIT`
- **裁决理由**：Stage2B全周期7.294x升至9.526x(ex3 1.724->2.251x, IS 1.826->2.588x, min15 6.35->7.13x)，但VAULT仅2笔略低于原版(0.951x vs 1.032x)；Stage1 Cross_Only VAULT持平1.032x且全周期7.394x。单仓合并同时对比保留S4原版与换入Stage1/Stage2B！

## Round 1 至 Round 9（严格锁定 VAULT，仅看 IS 与 VAL_EX924）
| Round | Layer | IS Mult | IS min15 | VAL_EX924 | VAL min15 |
|---|---|---:|---:|---:|---:|
| R1_Native | Base | 1.826x | 1.83x | 1.990x | 1.99x |
| R2_Cross_Init | Cross_LE1500 | 1.851x | 1.85x | 1.990x | 1.99x |
| R3_Cross_VAL_Chk | Cross_LE1500 | 1.851x | 1.85x | 1.990x | 1.94x |
| R4_Cross_Lock | Cross_LE1500 | 1.851x | 1.85x | 1.990x | 1.94x |
| R5_Thm_A_Init | Thm_LE1500 | 1.890x | 1.89x | 1.990x | 1.99x |
| R6_Thm_A_VAL_Chk | Thm_LE1500 | 1.890x | 1.89x | 1.990x | 1.99x |
| R7_Thm_A_Lock | Thm_LE1500 | 1.890x | 1.89x | 1.990x | 1.99x |
| R8_Thm_B_Init | Thm_FullPIT | 2.588x | 2.12x | 1.990x | 1.99x |
| R9_Thm_B_Lock | Thm_FullPIT | 2.588x | 2.12x | 1.990x | 1.99x |

## Round 10 单次 VAULT 开箱消融（连续资金曲线切片）
| Stage | FULL 12-02 | ex-top3 | IS | VAL_EX924 | VAULT | 50 bps | 120 bps | FULL min15 | trunc diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage0_Native | 7.294x (19t) | 1.724x | 1.826x | 1.990x | 1.032x (4t) | 7.022x | 6.148x | 6.35x | 0.0e+00 |
| Stage1_Cross_Only | 7.394x (19t) | 1.748x | 1.851x | 1.990x | 1.032x (4t) | 7.119x | 6.232x | 7.13x | 0.0e+00 |
| Stage2A_Cross_Thermo_LE1500 | 6.957x (16t) | 1.644x | 1.890x | 1.990x | 0.951x (2t) | 6.738x | 6.024x | 6.96x | 0.0e+00 |
| Stage2B_Cross_Thermo_FullPIT | 9.526x (15t) | 2.251x | 2.588x | 1.990x | 0.951x (2t) | 9.245x | 8.323x | 7.13x | 0.0e+00 |

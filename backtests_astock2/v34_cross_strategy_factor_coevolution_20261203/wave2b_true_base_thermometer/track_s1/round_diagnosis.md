# S1（政策）10 轮演化诊断（裁决：NO GO）
- **入选阶段**：`Stage0_Native`
- **裁决理由**：全周期仅11笔稀疏样本，加权在IS维持2.614x但VAL_EX924由1.156x降至0.845x，全周期由4.943x降至3.614x，诚实否决并保留生产原版。

## Round 1 至 Round 9（严格锁定 VAULT，仅看 IS 与 VAL_EX924）
| Round | Layer | IS Mult | IS min15 | VAL_EX924 | VAL min15 |
|---|---|---:|---:|---:|---:|
| R1_Native | Base | 2.614x | 2.61x | 1.156x | 1.16x |
| R2_Cross_Init | Cross_LE1500 | 2.614x | 2.61x | 1.156x | 0.84x |
| R3_Cross_VAL_Chk | Cross_LE1500 | 2.614x | 2.61x | 1.156x | 0.84x |
| R4_Cross_Lock | Cross_LE1500 | 2.614x | 2.61x | 1.156x | 0.84x |
| R5_Thm_A_Init | Thm_LE1500 | 2.614x | 2.61x | 0.845x | 0.84x |
| R6_Thm_A_VAL_Chk | Thm_LE1500 | 2.614x | 2.61x | 0.845x | 0.84x |
| R7_Thm_A_Lock | Thm_LE1500 | 2.614x | 2.61x | 0.845x | 0.84x |
| R8_Thm_B_Init | Thm_FullPIT | 2.614x | 2.61x | 0.845x | 0.84x |
| R9_Thm_B_Lock | Thm_FullPIT | 2.614x | 2.61x | 0.845x | 0.84x |

## Round 10 单次 VAULT 开箱消融（连续资金曲线切片）
| Stage | FULL 12-02 | ex-top3 | IS | VAL_EX924 | VAULT | 50 bps | 120 bps | FULL min15 | trunc diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage0_Native | 4.943x (11t) | 1.250x | 2.614x | 1.156x | 1.091x (2t) | 4.841x | 4.497x | 4.94x | 0.0e+00 |
| Stage1_Cross_Only | 4.943x (11t) | 1.250x | 2.614x | 1.156x | 1.091x (2t) | 4.841x | 4.497x | 3.61x | 0.0e+00 |
| Stage2A_Cross_Thermo_LE1500 | 3.614x (11t) | 0.914x | 2.614x | 0.845x | 1.091x (2t) | 3.539x | 3.288x | 3.61x | 0.0e+00 |
| Stage2B_Cross_Thermo_FullPIT | 3.614x (11t) | 0.914x | 2.614x | 0.845x | 1.091x (2t) | 3.539x | 3.288x | 3.61x | 0.0e+00 |

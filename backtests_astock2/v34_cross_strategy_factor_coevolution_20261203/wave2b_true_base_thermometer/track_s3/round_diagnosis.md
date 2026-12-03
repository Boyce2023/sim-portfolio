# S3（主升浪）10 轮演化诊断（裁决：GO）
- **入选阶段**：`Stage2A_Cross_Thermo_LE1500`
- **裁决理由**：纯<=15:00跨策略与astock体温计（M2死叙事扣分、2->3晋级加分、高位vs低位板高分拆）：IS由1.272x升至3.924x(min15=2.42x)，VAL_EX924由0.945x升至1.542x(min15=1.09x)，VAULT 3.024x(12t)，全周期5.833x跃升至20.652x，ex-top3由1.507x升至5.378x。

## Round 1 至 Round 9（严格锁定 VAULT，仅看 IS 与 VAL_EX924）
| Round | Layer | IS Mult | IS min15 | VAL_EX924 | VAL min15 |
|---|---|---:|---:|---:|---:|
| R1_Native | Base | 1.272x | 1.27x | 0.945x | 0.94x |
| R2_Cross_Init | Cross_LE1500 | 5.396x | 2.20x | 0.836x | 0.60x |
| R3_Cross_VAL_Chk | Cross_LE1500 | 5.226x | 2.20x | 0.756x | 0.54x |
| R4_Cross_Lock | Cross_LE1500 | 4.342x | 2.20x | 0.756x | 0.64x |
| R5_Thm_A_Init | Thm_LE1500 | 3.924x | 2.42x | 1.542x | 1.09x |
| R6_Thm_A_VAL_Chk | Thm_LE1500 | 4.059x | 2.55x | 1.366x | 1.09x |
| R7_Thm_A_Lock | Thm_LE1500 | 3.924x | 2.42x | 1.542x | 1.09x |
| R8_Thm_B_Init | Thm_FullPIT | 3.716x | 2.71x | 1.613x | 1.09x |
| R9_Thm_B_Lock | Thm_FullPIT | 3.716x | 2.71x | 1.613x | 1.08x |

## Round 10 单次 VAULT 开箱消融（连续资金曲线切片）
| Stage | FULL 12-02 | ex-top3 | IS | VAL_EX924 | VAULT | 50 bps | 120 bps | FULL min15 | trunc diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage0_Native | 5.833x (41t) | 1.507x | 1.272x | 0.945x | 4.301x (12t) | 5.374x | 4.033x | 5.83x | 0.0e+00 |
| Stage1_Cross_Only | 11.365x (41t) | 3.136x | 4.342x | 0.756x | 3.069x (12t) | 10.470x | 7.857x | 4.79x | 0.0e+00 |
| Stage2A_Cross_Thermo_LE1500 | 20.652x (41t) | 5.378x | 3.924x | 1.542x | 3.024x (12t) | 19.026x | 14.278x | 3.91x | 0.0e+00 |
| Stage2B_Cross_Thermo_FullPIT | 14.135x (37t) | 3.865x | 3.716x | 1.613x | 2.090x (10t) | 13.127x | 10.131x | 5.59x | 0.0e+00 |

# L5.0 Stage 2 Unbiased Atomic Factor & Nonlinear Peak Discovery Report

> **Strict OOS Compliance**: All quantiles, regime splits, 2-way synergy buckets, and ML models fit ONLY on `TRAIN (2021-01-04..2023-12-31)` and validated on `VAL (2024-01-01..2025-12-31)` (2026 strictly untouched; `2024-09-24..2024-10-10` rescue surge excluded; zero `yfinance`, zero financial ratios, zero `fund_cnt_qoq`). Runtime: 1374.4s.

## 1. Non-Linear Functional Shapes That Hold Across TRAIN & VAL

### FULL_BUYABLE (`INVERTED_U`=2, `U_SHAPE`=4, `MONO_HOLD`=27, `ERA_FLIP`=5)
**Top Inverted-U (Middle Q4..Q7 beats BOTH Q1 & Q10 in TRAIN & VAL):**
| Factor | TR Q1 | TR Mid(4-7) | TR Q10 | VA Q1 | VA Mid(4-7) | VA Q10 | Bell IC (TR/VA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mkt_rk_r1` | -1.00% | -0.65% | -1.33% | -0.60% | +0.50% | -0.84% | +0.0468 / +0.0741 |
| `listed_days` | -1.51% | -0.71% | -0.99% | -1.18% | +0.31% | -0.03% | +0.0198 / +0.0205 |
**Confirmed U-Shape (Q1 & Q10 beat middle in TRAIN & VAL):** `dd120` (Bell VA -0.0148), `lhb_inst_1d` (Bell VA +0.0402), `pol_rescue_10d` (Bell VA +nan), `mkt_up_ratio` (Bell VA +nan)
**Top Monotonic Factors Holding in Both Eras:** `real_turn_20d` (MONO_NEG IC -0.1001/-0.1170), `dist_ma60` (MONO_NEG IC -0.0813/-0.1119), `ret20` (MONO_NEG IC -0.0621/-0.1090), `zt_cnt_20d` (MONO_NEG IC -0.0620/-0.1035), `zt_cnt_60d` (MONO_NEG IC -0.0676/-0.0969), `dist_ma20` (MONO_NEG IC -0.0566/-0.0929), `ret60` (MONO_NEG IC -0.0744/-0.0856), `ret10` (MONO_NEG IC -0.0504/-0.0767)
**Era Sign-Flips (21-23 vs 24-25):** `fund_cnt` (IC +0.0448->+0.0788, Sp -0.42%->+4.18%), `pol_dom_5d` (IC +0.0241->-0.0244, Sp -0.69%->-0.61%), `us_r20` (IC -0.0304->+0.0084, Sp -1.34%->+1.45%), `pol_crack_5d` (IC +nan->+nan, Sp +0.72%->-0.92%), `c3_dd120` (IC +nan->+nan, Sp -2.59%->+4.37%)

### ACTIVE_MOVER (`INVERTED_U`=1, `U_SHAPE`=1, `MONO_HOLD`=32, `ERA_FLIP`=11)
**Top Inverted-U (Middle Q4..Q7 beats BOTH Q1 & Q10 in TRAIN & VAL):**
| Factor | TR Q1 | TR Mid(4-7) | TR Q10 | VA Q1 | VA Mid(4-7) | VA Q10 | Bell IC (TR/VA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `listed_days` | -2.16% | -1.17% | -1.47% | -1.88% | -0.22% | -0.45% | +0.0180 / +0.0059 |
**Confirmed U-Shape (Q1 & Q10 beat middle in TRAIN & VAL):** `margin_net_buy_5d_to_amt` (Bell VA -0.0484)
**Top Monotonic Factors Holding in Both Eras:** `real_turn` (MONO_NEG IC -0.1207/-0.1817), `real_turn_20d` (MONO_NEG IC -0.1230/-0.1525), `fund_full_cnt` (MONO_POS IC +0.0873/+0.1512), `dist_ma60` (MONO_NEG IC -0.1088/-0.1470), `zt_cnt_20d` (MONO_NEG IC -0.0944/-0.1456), `dist_ma20` (MONO_NEG IC -0.0921/-0.1447), `zt_cnt_60d` (MONO_NEG IC -0.0954/-0.1427), `ret20` (MONO_NEG IC -0.1020/-0.1403)
**Era Sign-Flips (21-23 vs 24-25):** `pol_dom_5d` (IC +0.0344->-0.0302, Sp -0.81%->-0.63%), `real_turn_ratio` (IC +0.0171->-0.0197, Sp -0.23%->-1.56%), `fund_yoy_log` (IC +0.0108->-0.0188, Sp -0.15%->-0.41%), `amt_yi` (IC -0.0310->-0.0153, Sp -0.82%->+1.32%), `abps` (IC -0.0310->-0.0153, Sp -0.51%->+0.65%), `mkt_rk_abps` (IC -0.0310->-0.0153, Sp -0.93%->+1.54%), `us_r20` (IC -0.0293->+0.0149, Sp -1.93%->+1.69%), `us_chain_ex20` (IC -0.0093->+0.0127, Sp -1.08%->+1.21%)

## 2. Top 20 Regime Sign-Flips (Consistent in Both TRAIN & VAL)
| # | Factor | Mode | Best Flip Pair | Summary (TRAIN / VAL) | R4 Mover IC (TR/VA) |
|---:|---|---|---|---|---:|
| 1 | `dd20` | IC_FLIP | `R2_BULL_TREND_vs_R4_STRONG_MOVERS` | R2_BULL_TREND:IC(+0.051/+0.051) vs R4_STRONG_MOVERS:IC(-0.032/-0.036) | -0.0319/-0.0361 |
| 2 | `brk_180d` | IC_FLIP | `R1_BOTTOM_BOUNCE_vs_R2_BULL_TREND` | R1_BOTTOM_BOUNCE:IC(-0.057/-0.074) vs R2_BULL_TREND:IC(+0.009/+0.023) | -0.0553/-0.0355 |
| 3 | `dd60` | IC_FLIP | `R2_BULL_TREND_vs_R4_STRONG_MOVERS` | R2_BULL_TREND:IC(+0.022/+0.050) vs R4_STRONG_MOVERS:IC(-0.043/-0.033) | -0.0434/-0.0329 |
| 4 | `dd120` | IC_FLIP | `R2_BULL_TREND_vs_R4_STRONG_MOVERS` | R2_BULL_TREND:IC(+0.002/+0.031) vs R4_STRONG_MOVERS:IC(-0.063/-0.042) | -0.0625/-0.0416 |
| 5 | `amt_vs_ma5` | IC_FLIP | `R3_CHOP_ROTATION_vs_R4_STRONG_MOVERS` | R3_CHOP_ROTATION:IC(-0.007/-0.009) vs R4_STRONG_MOVERS:IC(+0.064/+0.039) | +0.0637/+0.0390 |
| 6 | `pol_rescue_10d` | SPREAD_FLIP | `R1_BOTTOM_BOUNCE_vs_R2_BULL_TREND` | R1_BOTTOM_BOUNCE:Sp(+0.76%/+5.19%) vs R2_BULL_TREND:Sp(-4.83%/-0.59%) | NaN |
| 7 | `t2_bsub_sp2` | IC_FLIP | `R3_CHOP_ROTATION_vs_R4_STRONG_MOVERS` | R3_CHOP_ROTATION:IC(-0.025/-0.025) vs R4_STRONG_MOVERS:IC(+0.001/+0.005) | +0.0007/+0.0046 |
| 8 | `mkt_up_ratio` | SPREAD_FLIP | `R1_BOTTOM_BOUNCE_vs_R4_STRONG_MOVERS` | R1_BOTTOM_BOUNCE:Sp(-2.88%/-2.88%) vs R4_STRONG_MOVERS:Sp(+1.40%/+2.79%) | NaN |
| 9 | `ew_dd20` | SPREAD_FLIP | `R1_BOTTOM_BOUNCE_vs_R3_CHOP_ROTATION` | R1_BOTTOM_BOUNCE:Sp(-0.81%/-4.13%) vs R3_CHOP_ROTATION:Sp(+2.77%/+7.98%) | NaN |
| 10 | `pol_liq_5d` | SPREAD_FLIP | `R1_BOTTOM_BOUNCE_vs_R2_BULL_TREND` | R1_BOTTOM_BOUNCE:Sp(+1.95%/+2.48%) vs R2_BULL_TREND:Sp(-1.85%/-0.80%) | NaN |
| 11 | `ret10` | SPREAD_FLIP | `R1_BOTTOM_BOUNCE_vs_R2_BULL_TREND` | R1_BOTTOM_BOUNCE:Sp(-1.92%/-2.66%) vs R2_BULL_TREND:Sp(+0.63%/+1.20%) | -0.0878/-0.1353 |
| 12 | `lhb_inst_1d` | IC_FLIP | `R1_BOTTOM_BOUNCE_vs_R4_STRONG_MOVERS` | R1_BOTTOM_BOUNCE:IC(-0.002/-0.004) vs R4_STRONG_MOVERS:IC(+0.011/+0.008) | +0.0110/+0.0082 |
| 13 | `dist_ma20` | SPREAD_FLIP | `R1_BOTTOM_BOUNCE_vs_R2_BULL_TREND` | R1_BOTTOM_BOUNCE:Sp(-2.03%/-2.75%) vs R2_BULL_TREND:Sp(+0.43%/+1.03%) | -0.0997/-0.1486 |
| 14 | `ret20` | SPREAD_FLIP | `R1_BOTTOM_BOUNCE_vs_R2_BULL_TREND` | R1_BOTTOM_BOUNCE:Sp(-2.13%/-3.00%) vs R2_BULL_TREND:Sp(+0.21%/+0.50%) | -0.1105/-0.1415 |
| 15 | `ind_rep_30d` | IC_FLIP | `R2_BULL_TREND_vs_R4_STRONG_MOVERS` | R2_BULL_TREND:IC(-0.005/-0.006) vs R4_STRONG_MOVERS:IC(+0.007/+0.006) | +0.0068/+0.0060 |
| 16 | `t2_bsub_ext_zt_sh` | SPREAD_FLIP | `R1_BOTTOM_BOUNCE_vs_R2_BULL_TREND` | R1_BOTTOM_BOUNCE:Sp(-0.25%/-0.83%) vs R2_BULL_TREND:Sp(+2.00%/+4.17%) | +0.0551/+0.0677 |
| 17 | `pos60` | SPREAD_FLIP | `R1_BOTTOM_BOUNCE_vs_R2_BULL_TREND` | R1_BOTTOM_BOUNCE:Sp(-1.61%/-3.56%) vs R2_BULL_TREND:Sp(+0.28%/+0.35%) | -0.0810/-0.0846 |
| 18 | `hr30` | SPREAD_FLIP | `R1_BOTTOM_BOUNCE_vs_R2_BULL_TREND` | R1_BOTTOM_BOUNCE:Sp(+0.66%/+2.74%) vs R2_BULL_TREND:Sp(-0.92%/-3.73%) | -0.1006/-0.1289 |
| 19 | `amt_vs_ma20` | SPREAD_FLIP | `R2_BULL_TREND_vs_R3_CHOP_ROTATION` | R2_BULL_TREND:Sp(+1.09%/+0.42%) vs R3_CHOP_ROTATION:Sp(-0.39%/-0.91%) | +0.0115/-0.0342 |
| 20 | `real_turn_ratio` | SPREAD_FLIP | `R2_BULL_TREND_vs_R3_CHOP_ROTATION` | R2_BULL_TREND:Sp(+0.98%/+0.44%) vs R3_CHOP_ROTATION:Sp(-0.29%/-0.87%) | +0.0243/-0.0175 |

## 3. Top Negative-Standalone + Catalyst Synergies (Both TRAIN & VAL Excess > +1.5%)
| # | Neg/Flat Factor A | Bucket A | A Alone Ex10 (TR/VA) | Catalyst B | Bucket B | B Alone Ex10 (TR/VA) | Cell N (TR/VA) | Cell Ex10 (TR/VA) | Lift (TR/VA) |
|---:|---|---|---:|---|---|---:|---|---:|---:|
| 1 | `dist_ma20` | LOW `<=-0.0172` | +0.31%/+0.28% | `is_zt` | HIGH `==1` | -1.33%/-2.38% | 597/408 | **+2.54%/+4.56%** | +2.22/+4.28% |
| 2 | `ew_r5` | LOW `<=-0.00759` | +0.24%/-0.21% | `mkt_amt_ratio` | HIGH `>1.05` | +0.60%/+1.14% | 51349/24354 | **+2.20%/+2.84%** | +1.60/+1.70% |
| 3 | `dist_ma60` | LOW `<=-0.0201` | +0.44%/+0.87% | `is_zt` | HIGH `==1` | -1.33%/-2.38% | 1311/801 | **+2.06%/+2.31%** | +1.62/+1.43% |
| 4 | `sw2_r5` | LOW `<=-0.0114` | +0.22%/-0.03% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 26045/56363 | **+2.23%/+2.31%** | +1.48/+1.00% |
| 5 | `ret10` | LOW `<=-0.022` | +0.32%/+0.19% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 30017/50782 | **+2.15%/+2.41%** | +1.39/+1.10% |
| 6 | `dist_ma20` | LOW `<=-0.0172` | +0.31%/+0.28% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 30562/49241 | **+1.92%/+2.56%** | +1.16/+1.25% |
| 7 | `dd20` | LOW `<=-0.116` | +0.14%/+0.34% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 29613/55678 | **+1.91%/+2.50%** | +1.16/+1.19% |
| 8 | `ret5` | LOW `<=-0.0189` | +0.33%/+0.18% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 26174/50121 | **+2.01%/+2.14%** | +1.25/+0.83% |
| 9 | `brk_180d` | LOW `<=0.704` | +0.41%/+0.63% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 32432/41303 | **+1.81%/+3.24%** | +1.05/+1.93% |
| 10 | `dist_ma60` | LOW `<=-0.0201` | +0.44%/+0.87% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 34720/49793 | **+1.73%/+2.84%** | +0.97/+1.53% |
| 11 | `ret20` | LOW `<=-0.0252` | +0.24%/+0.74% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 31913/52646 | **+1.70%/+2.88%** | +0.95/+1.57% |
| 12 | `ret10` | LOW `<=-0.022` | +0.32%/+0.19% | `pol_macro_shock` | HIGH `>0.128` | +0.75%/+2.57% | 46764/50791 | **+1.69%/+3.54%** | +0.94/+0.97% |
| 13 | `dist_ma60` | LOW `<=-0.0201` | +0.44%/+0.87% | `pol_macro_shock` | HIGH `>0.128` | +0.75%/+2.57% | 51773/52790 | **+1.67%/+4.23%** | +0.92/+1.66% |
| 14 | `margin_net_buy_5d_to_amt` | LOW `<=-0.00663` | +0.31%/+0.80% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 21204/45793 | **+1.68%/+2.20%** | +0.93/+0.89% |
| 15 | `dd120` | LOW `<=-0.254` | +0.50%/+0.67% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 33123/44776 | **+1.66%/+3.12%** | +0.91/+1.81% |
| 16 | `ew_dd20` | LOW `<=-0.0278` | +0.02%/+0.47% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 34634/96161 | **+1.66%/+3.00%** | +0.91/+1.69% |
| 17 | `pos60` | LOW `<=0.346` | +0.34%/+0.99% | `pol_liq_5d` | HIGH `>1.5` | +0.76%/+1.31% | 36255/44923 | **+1.64%/+2.89%** | +0.88/+1.58% |
| 18 | `dd20` | LOW `<=-0.116` | +0.14%/+0.34% | `pol_macro_shock` | HIGH `>0.128` | +0.75%/+2.57% | 45460/55531 | **+1.63%/+3.82%** | +0.88/+1.25% |
| 19 | `pos60` | LOW `<=0.346` | +0.34%/+0.99% | `pol_macro_shock` | HIGH `>0.128` | +0.75%/+2.57% | 52781/49699 | **+1.62%/+4.48%** | +0.87/+1.91% |
| 20 | `brok_cnt_90d` | HIGH `>3` | +0.33%/+0.27% | `c3_dd120` | LOW `<=-0.12` | +0.78%/+4.01% | 64247/9647 | **+1.63%/+6.04%** | +0.85/+2.03% |
| 21 | `zt_cnt_20d` | HIGH `>1` | -0.65%/-1.00% | `pm1_cnt` | HIGH `>1` | +0.06%/+0.99% | 1176/582 | **+1.90%/+1.68%** | +1.84/+0.69% |
| 22 | `dd120` | LOW `<=-0.254` | +0.50%/+0.67% | `pol_macro_shock` | HIGH `>0.128` | +0.75%/+2.57% | 49117/46598 | **+1.59%/+4.79%** | +0.84/+2.22% |
| 23 | `ret20` | LOW `<=-0.0252` | +0.24%/+0.74% | `pol_macro_shock` | HIGH `>0.128` | +0.75%/+2.57% | 47211/54027 | **+1.58%/+4.23%** | +0.83/+1.66% |
| 24 | `dist_ma20` | LOW `<=-0.0172` | +0.31%/+0.28% | `pol_macro_shock` | HIGH `>0.128` | +0.75%/+2.57% | 47556/50466 | **+1.57%/+3.76%** | +0.82/+1.19% |
| 25 | `ret5` | LOW `<=-0.0189` | +0.33%/+0.18% | `pol_macro_shock` | HIGH `>0.128` | +0.75%/+2.57% | 44098/48850 | **+1.57%/+3.56%** | +0.82/+0.99% |

## 4. Unbiased ML Peaks (Fit on TRAIN 21-23 -> Eval on VAL 24-25)
- **M1_RIDGE_RANK_BELL**: VAL Top1=+0.45% (ex +0.22%, WR 47.8%), Top3=+0.72% (ex +0.49%), Pool=+0.23%, RankIC=+0.09744 (IR +1.015)
  Top10 IC-PFI: `real_turn_20d`(+0.05509), `dist_ma60`(+0.02291), `amp20`(+0.02078), `dist_ma20`(+0.01954), `mkt_rk_r20`(+0.01874), `ret20`(+0.01871), `dd120`(+0.01450), `ret60`(+0.01009), `listed_days`(+0.00942), `float_mv_yi`(+0.00797)
- **M2_GBDT_5D**: VAL Top1=+0.01% (ex +0.13%, WR 44.4%), Top3=+0.26% (ex +0.38%), Pool=-0.12%, RankIC=+0.07322 (IR +0.533)
  Top10 IC-PFI: `real_turn_20d`(+0.03007), `ew_dd20`(+0.02515), `c3_dd120`(+0.02287), `c3_dd60`(+0.01979), `real_turn`(+0.01718), `pol_crack_5d`(+0.01622), `mkt_amt_ratio`(+0.01245), `ew_r5`(+0.00769), `pol_rescue_10d`(+0.00659), `clv`(+0.00361)
- **M3_GBDT_10D**: VAL Top1=+0.98% (ex +0.74%, WR 46.8%), Top3=+1.01% (ex +0.78%), Pool=+0.23%, RankIC=+0.06513 (IR +0.551)
  Top10 IC-PFI: `real_turn_20d`(+0.03556), `real_turn`(+0.02571), `ew_dd20`(+0.02408), `c3_dd60`(+0.01238), `c3_dd120`(+0.01156), `amp20`(+0.01084), `mkt_amt_ratio`(+0.00982), `dd120`(+0.00565), `flash_ir_heat_sw2`(+0.00458), `sw2_dd120`(+0.00450)
- **M4_GBDT_15D**: VAL Top1=+1.76% (ex +1.09%, WR 49.5%), Top3=+1.58% (ex +0.91%), Pool=+0.67%, RankIC=+0.08519 (IR +0.660)
  Top10 IC-PFI: `real_turn_20d`(+0.03972), `pol_rescue_10d`(+0.02004), `real_turn`(+0.01965), `sw2_dd120`(+0.01937), `c3_dd60`(+0.01834), `c3_dd120`(+0.01654), `mkt_amt_ratio`(+0.01382), `ew_dd20`(+0.01113), `ew_r5`(+0.00886), `amt_yi`(+0.00767)

## 5. Late-Coverage ZSXQ Check (`VAL_ZSXQ` 2025-05-15..2025-12-31, Zero 2026)
### FULL_BUYABLE_ZSXQ (N=123344, days=158, mean10d=+1.53%)
- `zsxq_cnt30` IC(5/10/15d)=+0.0177/+0.0280/+0.0367, Bell10d=+0.0044: 0(n=10656): 10d=+1.17%(ex-0.36%) | 1..3(n=30342): 10d=+0.97%(ex-0.56%) | 4..10(n=41384): 10d=+1.45%(ex-0.09%) | 11..25(n=29797): 10d=+1.77%(ex+0.24%) | >25(n=11165): 10d=+3.08%(ex+1.55%)
- `zsxq_gap` IC(5/10/15d)=+0.0056/-0.0017/-0.0103, Bell10d=+0.0054: 0..1d(n=52530): 10d=+1.74%(ex+0.21%) | 2..7d(n=35001): 10d=+1.45%(ex-0.08%) | 8..14d(n=13942): 10d=+1.37%(ex-0.17%) | 15..45d(n=15061): 10d=+1.49%(ex-0.04%) | 46..9000d(n=5125): 10d=+0.72%(ex-0.82%) | 9999(never)(n=1685): 10d=+1.08%(ex-0.45%)
- `zsxq_risk_5d` IC(5/10/15d)=+0.0000/-0.0008/-0.0026, Bell10d=+0.0008: 0(n=119222): 10d=+1.52%(ex-0.01%) | >=1(n=4122): 10d=+1.94%(ex+0.41%)
- `zsxq_90` IC(5/10/15d)=+0.0425/+0.0535/+0.0649, Bell10d=-0.0122: 0(n=2643): 10d=+1.14%(ex-0.39%) | 1..5(n=21457): 10d=+0.88%(ex-0.65%) | 6..20(n=45321): 10d=+1.22%(ex-0.31%) | 21..60(n=41463): 10d=+1.85%(ex+0.32%) | >60(n=12460): 10d=+2.81%(ex+1.28%)
### ACTIVE_MOVER_ZSXQ (N=12617, days=158, mean10d=+1.41%)
- `zsxq_cnt30` IC(5/10/15d)=+0.0121/+0.0236/+0.0420, Bell10d=-0.0388: 0(n=721): 10d=+0.91%(ex-0.50%) | 1..3(n=2295): 10d=+0.93%(ex-0.47%) | 4..10(n=3826): 10d=+0.83%(ex-0.58%) | 11..25(n=3839): 10d=+1.46%(ex+0.05%) | >25(n=1936): 10d=+3.19%(ex+1.79%)
- `zsxq_gap` IC(5/10/15d)=+0.0120/-0.0062/-0.0119, Bell10d=+0.0015: 0..1d(n=8253): 10d=+1.60%(ex+0.19%) | 2..7d(n=2186): 10d=+1.16%(ex-0.25%) | 8..14d(n=801): 10d=+0.77%(ex-0.64%) | 15..45d(n=898): 10d=+1.55%(ex+0.15%) | 46..9000d(n=351): 10d=+0.10%(ex-1.31%) | 9999(never)(n=128): 10d=-0.07%(ex-1.48%)
- `zsxq_risk_5d` IC(5/10/15d)=+0.0012/+0.0066/+0.0053, Bell10d=-0.0069: 0(n=12058): 10d=+1.40%(ex-0.01%) | >=1(n=559): 10d=+1.54%(ex+0.14%)
- `zsxq_90` IC(5/10/15d)=+0.0337/+0.0461/+0.0621, Bell10d=-0.0416: 0(n=203): 10d=+0.99%(ex-0.42%) | 1..5(n=1670): 10d=+0.80%(ex-0.61%) | 6..20(n=4217): 10d=+0.67%(ex-0.73%) | 21..60(n=4641): 10d=+1.46%(ex+0.05%) | >60(n=1886): 10d=+3.52%(ex+2.11%)
# 2016-2020 Backward Out-of-Sample Stress Test Report (Daily-Bar Parity Engine)

> **Strict Experimental Discipline**:
> - **Zero Lookahead & Zero Refitting**: Frozen `2021-2024` rules/weights (`frozen_20241231_ml.pkl`) applied raw to `2016-01-04 .. 2020-12-31`.
> - **Zero Survivorship Bias**: Merged `a_daily.parquet` + `a_delisted_daily.parquet` + exact PIT `isST` & `float_mv_yi` (`a_valuation_isst_pit_2015_2026.parquet`).
> - **Historical Limit Regimes**: CYB (`300xxx`) strictly `10%` before `2020-08-24` and `20%` on/after `2020-08-24`; KCB (`688xxx`) `20%` from `2019-07-29`; unbroken IPO yizi streaks excluded.
> - **Apples-to-Apples Engine**: Identical Daily-Bar Execution Engine across Era 0 (`16-20`), Era 1 (`21-24`), and Era 2 (`25-26`) (`30bps` and `80bps+swap30`).

## 1. Historical Regime Context & Survivorship Audit

| Window | CSI 300 Total | EW All-A Total | T0_TAPE Triggers | Active Universe Delisted Triggers (`16-20` Pool) |
|---|---:|---:|---:|---|
| Era0_16_20 | +39.7% | -1.1% | 26 | 197 hits (79 tickers) |
| Y2016 | -11.3% | -0.4% | 7 | 16 hits (12 tickers) |
| Y2017 | +21.8% | -5.4% | 0 | 9 hits (4 tickers) |
| Y2018 | -25.3% | -30.8% | 9 | 53 hits (22 tickers) |
| Y2019 | +36.1% | +28.9% | 4 | 69 hits (32 tickers) |
| Y2020 | +27.2% | +17.7% | 6 | 50 hits (23 tickers) |
| Era1_21_24 | -24.5% | +23.2% | 15 | 117 hits (45 tickers) |
| Era2_25_26 | -0.9% | +8.7% | 3 | 2 hits (1 tickers) |

## 2. Pre-2021 Feature Coverage Audit (No Backfilling / Neutral `0` Missing)

| Strategy | `16-01..18-04` (Pre-KPL) | `18-04..20-12` (Post-KPL) | `21-26` | Unobservable Pre-2021 Features (Set Neutral `0` / `NaN`) |
|---|---:|---:|---:|---|
| high (V5.1 + V23.1 DualMine) | 11/16 (68.8%) | 12/16 (75.0%) | 16/16 (100.0%) | D0/D1 LHB lhasa/seat bayes, CNINFO tox/reg(<2020-09), KPL(<2018-04), Flash SW2 M2 |
| 4to5 (SJ114) | 10/13 (76.9%) | 11/13 (84.6%) | 13/13 (100.0%) | CNINFO tox/reg(<2020-09), KPL plate_3b(<2018-04) |
| 3to4_NoML (V4.0 Stripped) | 12/16 (75.0%) | 14/16 (87.5%) | 16/16 (100.0%) | open_board_count>=1 (zt_micro_tape), CNINFO tox/reg(<2020-09), KPL(<2018-04) |
| 3to4_WithML (+m4_4way_bl15) | 19/26 (73.1%) | 21/26 (80.8%) | 26/26 (100.0%) | + ML features yz_lhb_net_yi_t1, s34_af_08(first_seal), LHB |
| 2to3_NoML (V12 Base) | 10/16 (62.5%) | 15/16 (93.8%) | 16/16 (100.0%) | KPL plates/Elo(<2018-04), CNINFO tox/reg(<2020-09) |
| 2to3_OrigML (+m2_pair_cold45) | 18/26 (69.2%) | 23/26 (88.5%) | 26/26 (100.0%) | + nt_v3_score_live_t1 (ETF/NT V3 proxy missing pre-2021 -> 0 neutral) |
| 1to2_FrozenProd (V20) | 6/20 (30.0%) | 15/20 (75.0%) | 20/20 (100.0%) | KPL plates(<2018-04 -> strategy cannot fire!), seal_ratio(zt_micro_tape), 5m early burst |
| 20cm_LitePure5F (Post-Surgery) | 0/5 (0.0%) | 4/5 (80.0%) | 5/5 (100.0%) | No 20cm before 2019-07-29; seal_lt10 (zt_micro_tape) missing in 2019-2020 |
| 20cm_OrigML (V231 + stack_c50) | 0/37 (0.0%) | 26/37 (70.3%) | 37/37 (100.0%) | No 20cm <2019-07-29; LHB inst/famous, seal_ratio, flash SW2 M2, notices(<2020-09) |
| fangong_Frozen20cm (T0_TAPE) | 0/10 (0.0%) | 7/10 (70.0%) | 10/10 (100.0%) | No 20cm <2019-07-29 (10cm_Diag = 90% observable); M2 flash SW2 & zt_micro_tape missing |
| 5board_SZ / All10 (Tier-0) | 3/3 (100.0%) | 3/3 (100.0%) | 3/3 (100.0%) | NONE — 100.0% computable from 2015 OHLCV + PIT isST + sh000002/sz399107 |

## 3. 3-Era Apples-to-Apples Strategy Matrix (30bps Single-Slot & Daily-EW)

| Strategy (Track A Daily) | Era 0 (`16-20`) N | Era 0 Slot Mult | Era 0 WR% / PLR | Era 0 Ex3% | Era 0 SelAlpha | Era 0 Excess CSI300 | Era 1 (`21-24`) Slot | Era 2 (`25-26`) Slot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| high | 59 (pool 63, dl 4) | 0.82x | 42.4% / 1.42 | -2.02% | +1.29% | -57.9pp | 2.74x (n=41) | 2.12x (n=20) |
| high_USVeto | 59 (pool 63, dl 4) | 0.82x | 42.4% / 1.42 | -2.02% | +1.29% | -57.9pp | 2.68x (n=40) | 2.42x (n=17) |
| 4to5 | 105 (pool 126, dl 16) | 9.44x | 50.5% / 1.80 | +1.64% | +2.95% | +804.8pp | 0.08x (n=141) | 2.96x (n=62) |
| 3to4_NoML | 129 (pool 159, dl 22) | 1.09x | 34.1% / 1.32 | -0.49% | +1.80% | -31.1pp | 0.16x (n=149) | 0.94x (n=68) |
| 3to4_WithML | 0 (pool 0, dl 0) | 1.00x | 0.0% / 0.00 | N/A | N/A | -39.7pp | 1.00x (n=0) | 1.00x (n=0) |
| 2to3_OrigML | 79 (pool 107, dl 9) | 5.20x | 53.2% / 1.69 | +1.28% | +3.25% | +380.6pp | 27.29x (n=102) | 1.40x (n=32) |
| 2to3_NoML | 48 (pool 63, dl 7) | 3.44x | 56.2% / 1.69 | +1.08% | +3.76% | +204.0pp | 5.14x (n=77) | 1.32x (n=22) |
| 1to2_FrozenProd | 192 (pool 316, dl 25) | 1.15x | 34.4% / 1.70 | -0.10% | +2.15% | -24.5pp | 0.00x (n=335) | 0.22x (n=182) |
| 1to2_QuantDiag | 174 (pool 228, dl 24) | 0.27x | 31.0% / 1.42 | -1.07% | +1.15% | -112.9pp | 0.67x (n=257) | 2.96x (n=111) |
| 20cm_LitePure5F_Strict4 | 1 (pool 1, dl 0) | 0.91x | 0.0% / 0.00 | N/A | -7.30% | -48.2pp | 4.63x (n=44) | 1.98x (n=21) |
| 20cm_LitePure4F_NoSeal | 19 (pool 30, dl 3) | 0.64x | 31.6% / 1.17 | -4.01% | -0.71% | -75.2pp | 90.57x (n=154) | 2.62x (n=70) |
| 20cm_V231_Base | 21 (pool 31, dl 1) | 1.13x | 42.9% / 1.77 | -1.95% | +2.32% | -26.5pp | 5.13x (n=186) | 2.10x (n=80) |
| 20cm_OrigML | 22 (pool 31, dl 2) | 1.31x | 40.9% / 2.27 | -1.76% | +3.02% | -9.0pp | 26.23x (n=183) | 2.53x (n=79) |
| fangong_Frozen20cm | 6 (pool 6, dl 0) | 0.78x | 16.7% / 0.04 | -7.54% | -4.25% | -61.2pp | 3.70x (n=15) | 1.18x (n=3) |
| fangong_10cm_Diag | 25 (pool 26, dl 7) | 0.99x | 52.0% / 1.03 | -1.27% | +0.58% | -40.4pp | 1.96x (n=15) | 1.09x (n=3) |
| 5board_SZ | 114 (pool 171, dl 19) | 6.80x | 55.3% / 1.25 | +2.09% | +0.29% | +540.1pp | 0.01x (n=138) | 7.52x (n=60) |
| 5board_All10 | 143 (pool 279, dl 27) | 9.79x | 55.9% / 1.19 | +2.13% | +0.21% | +839.8pp | 0.00x (n=186) | 7.60x (n=101) |
| 5board_All10_ChainD2 | 162 (pool 279, dl 27) | 1.14x | 48.1% / 1.27 | -0.03% | -1.78% | -26.0pp | 0.00x (n=210) | 0.25x (n=115) |

### Track A vs Track B (`Prod_DailyEngine`) vs `Prod 5m` Parity Check (`2021-11-16..2026-11-16`)

| Strategy | Track A (`Pre21 Features, Daily`) `21-24` / `25-26` | Track B (`Full Prod Signals, Daily`) `21-24` / `25-26` | Prod `5m` Mean Ret (N) |
|---|---|---|---|
| high | 2.31x (n=33) / 2.12x (n=20) | 3.17x (n=16) / 7.50x (n=20) | +7.68% |
| 4to5 | 0.16x (n=112) / 2.96x (n=62) | 2.33x (n=14) / 11.96x (n=20) | +10.40% |
| 3to4_NoML | 0.15x (n=121) / 0.94x (n=68) | 28.20x (n=40) / 17.29x (n=31) | +13.16% |
| 2to3_OrigML | 11.08x (n=79) / 1.40x (n=32) | 32.40x (n=74) / 4.09x (n=23) | +8.08% |
| 1to2_FrozenProd | 0.01x (n=271) / 0.22x (n=182) | 7.78x (n=50) / 30.44x (n=39) | +7.85% |
| 20cm_LitePure5F_Strict4 | 2.53x (n=28) / 1.98x (n=21) | 27.02x (n=91) / 3.62x (n=58) | +3.60% |
| fangong_Frozen20cm | 3.87x (n=14) / 1.18x (n=3) | 4.25x (n=14) / 1.24x (n=3) | +11.55% |

## 4. Raw Unfiltered Board Pool Baseline (Daily-EW, 30bps): Did the Underlying Pond Even Work in `16-20`?

| Raw Pool | `16-20` Days / Trades | `16-20` Daily-EW Comp | `16-20` Mean Trade% | `21-24` Daily-EW Comp | `25-26` Daily-EW Comp |
|---|---:|---:|---:|---:|---:|
| Raw_high | 89d / 89 | 0.29x | -0.09% | 2.77x (n=63) | 2.65x (n=63) |
| Raw_4to5 | 331d / 499 | 1.13x | +1.86% | 0.00x (n=799) | 0.05x (n=430) |
| Raw_3to4 | 501d / 848 | 0.00x | +1.08% | 0.00x (n=1208) | 0.04x (n=605) |
| Raw_2to3 | 1018d / 3927 | 0.03x | +0.95% | 0.00x (n=5684) | 0.08x (n=2985) |
| Raw_1to2 | 1203d / 11677 | 0.00x | -0.31% | 0.00x (n=15561) | 0.02x (n=7613) |
| Raw_20cm | 129d / 485 | 0.27x | -0.68% | 0.06x (n=4728) | 0.50x (n=2989) |
| Raw_5board | 264d / 362 | 226.41x | +2.74% | 0.00x (n=658) | 124.05x (n=271) |
| Raw_fangong20 | 6d / 71 | 0.85x | -3.16% | 2.56x (n=976) | 1.14x (n=981) |
| Raw_fangong10 | 26d / 2685 | 0.87x | -6.60% | 1.85x (n=1378) | 1.10x (n=876) |

## 5. Merged Single-Slot Portfolio Stress Test (`30bps` & `80bps+swap30`)

| Merged Portfolio | Era 0 (`16-20`) `30bps` (N, WR, MDD, CSI300 Ex) | Era 0 `80bps+swap30` | Era 1 (`21-24`) `30bps` | Era 2 (`25-26`) `30bps` |
|---|---|---|---|---|
| M3_PostSurgery_Strict | 3.33x (n=298, WR=44.6%, MDD=62.1%, Ex=+193.2pp) | 0.74x (Ex=-65.3pp) | 0.06x (n=351, MDD=99.2%) | 0.91x (n=167, MDD=93.4%) |
| M3_Lite4FNoSeal | 2.29x (n=304, WR=44.1%, MDD=71.2%, Ex=+89.0pp) | 0.49x (Ex=-90.2pp) | 0.31x (n=361, MDD=97.9%) | 0.49x (n=174, MDD=93.2%) |
| M3_With_Tier0_5Board_SZ | 15.97x (n=297, WR=48.8%, MDD=74.3%, Ex=+1457.5pp) | 3.58x (Ex=+218.1pp) | 0.33x (n=336, MDD=98.4%) | 5.21x (n=173, MDD=84.6%) |
| M3_With_Tier0_5Board_All10 | 36.10x (n=309, WR=50.8%, MDD=77.1%, Ex=+3470.2pp) | 7.61x (Ex=+621.5pp) | 0.08x (n=349, MDD=98.6%) | 15.53x (n=170, MDD=82.7%) |
| M_AllNoML | 1.43x (n=286, WR=43.0%, MDD=76.0%, Ex=+3.2pp) | 0.34x (Ex=-105.9pp) | 0.30x (n=359, MDD=97.9%) | 0.47x (n=173, MDD=95.2%) |
| M_PreSurgery_WithML | 3.91x (n=280, WR=43.9%, MDD=75.5%, Ex=+251.4pp) | 0.95x (Ex=-44.3pp) | 1.37x (n=368, MDD=91.1%) | 1.37x (n=177, MDD=82.8%) |
| M_No20cm_Stopped | 3.33x (n=298, WR=44.6%, MDD=62.1%, Ex=+193.2pp) | 0.74x (Ex=-65.3pp) | 0.03x (n=348, MDD=99.5%) | 0.86x (n=165, MDD=93.4%) |

## 6. Year-by-Year `2016..2020` Breakdown (30bps, Single-Slot + CSI 300 Excess)

| Variant | 2016 | 2017 | 2018 | 2019 | 2020 |
|---|---|---|---|---|---|
| *CSI 300 Benchmark* | -11.3% | +21.8% | -25.3% | +36.1% | +27.2% |
| *EW All-A Benchmark* | -0.4% | -5.4% | -30.8% | +28.9% | +17.7% |
| **M3_PostSurgery_Strict** | 1.19x (n=35, Ex=+30pp) | 0.99x (n=27, Ex=-23pp) | 0.84x (n=72, Ex=+9pp) | 3.88x (n=78, Ex=+252pp) | 0.87x (n=86, Ex=-40pp) |
| **M3_Lite4FNoSeal** | 1.19x (n=35, Ex=+30pp) | 0.99x (n=27, Ex=-23pp) | 0.84x (n=72, Ex=+9pp) | 3.88x (n=78, Ex=+252pp) | 0.60x (n=92, Ex=-68pp) |
| **M3_With_Tier0_5Board_SZ** | 1.59x (n=38, Ex=+71pp) | 1.71x (n=32, Ex=+50pp) | 0.89x (n=68, Ex=+15pp) | 2.62x (n=77, Ex=+126pp) | 2.50x (n=82, Ex=+123pp) |
| **M_AllNoML** | 0.93x (n=32, Ex=+5pp) | 1.33x (n=19, Ex=+11pp) | 0.78x (n=69, Ex=+3pp) | 3.01x (n=75, Ex=+165pp) | 0.49x (n=91, Ex=-78pp) |
| **M_PreSurgery_WithML** | 1.50x (n=29, Ex=+61pp) | 1.08x (n=23, Ex=-14pp) | 1.20x (n=65, Ex=+46pp) | 3.53x (n=72, Ex=+217pp) | 0.57x (n=91, Ex=-70pp) |
| high | 1.44x (n=8) | 1.07x (n=4) | 0.73x (n=11) | 2.18x (n=18) | 0.33x (n=18) |
| 4to5 | 0.92x (n=19) | 1.68x (n=11) | 0.77x (n=17) | 4.24x (n=30) | 1.85x (n=28) |
| 3to4_NoML | 0.94x (n=24) | 0.98x (n=17) | 1.07x (n=26) | 1.99x (n=29) | 0.55x (n=33) |
| 3to4_WithML | 1.00x (n=0) | 1.00x (n=0) | 1.00x (n=0) | 1.00x (n=0) | 1.00x (n=0) |
| 2to3_OrigML | 1.83x (n=8) | 0.67x (n=12) | 2.96x (n=28) | 0.94x (n=15) | 1.51x (n=16) |
| 2to3_NoML | 1.44x (n=5) | 0.93x (n=1) | 2.37x (n=19) | 0.99x (n=10) | 1.09x (n=13) |
| 1to2_FrozenProd | 1.00x (n=0) | 1.00x (n=0) | 0.37x (n=51) | 3.29x (n=62) | 0.95x (n=79) |
| 20cm_LitePure4F_NoSeal | 1.00x (n=0) | 1.00x (n=0) | 1.00x (n=0) | 1.00x (n=0) | 0.64x (n=19) |
| 5board_SZ | 0.94x (n=21) | 1.56x (n=9) | 2.79x (n=20) | 2.44x (n=32) | 0.69x (n=32) |
| 5board_All10 | 1.15x (n=24) | 1.05x (n=12) | 3.69x (n=23) | 1.11x (n=40) | 1.99x (n=44) |
| fangong_10cm_Diag | 0.79x (n=7) | 1.00x (n=0) | 1.13x (n=8) | 1.09x (n=4) | 1.02x (n=6) |

## 7. Hypothesis & ML-Overlay Survival Verdicts (`2016–2020`)

1. **`2to3` ML Overlay (`m2_pair_cold45_d15`)**: `2to3_OrigML` = 5.20x (n=79, WR=53.2%, Ex3=+1.28%) vs `2to3_NoML` = 3.44x (n=48, WR=56.2%, Ex3=+1.08%).
2. **`3to4` ML Strip (`NoML` vs `WithML m4_4way_bl15`)**: `3to4_NoML` = 1.09x (n=129, WR=34.1%) vs `3to4_WithML` = 1.00x (n=0, WR=0.0%).
3. **`20cm` (`2019-07..2020-12`) Surgery Survival**: `LitePure5F_Strict4` = 0.91x (n=1), `LitePure4F_NoSeal` = 0.64x (n=19), `V231_Base` = 1.13x (n=21), `OrigML` = 1.31x (n=22).
4. **Tier-0 `独立五板` (`2016–2020`)**: `5board_SZ` = 6.80x (n=114, WR=55.3%, PLR=1.25, MDD=66.6%), `5board_All10` = 9.79x (n=143, WR=55.9%, MDD=67.5%).

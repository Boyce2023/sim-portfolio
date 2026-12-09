# L5.0 Stage 3: Exit & Slot-Management Stress Test (`X0..X12`)

> **Protocol**: Strict causal execution (`15:00` trigger -> `d+1` open `ao` checking `ht & sellable_open`; `X10/X11` strict `T+1 sell / T+2 buy`; `X12` same-day `09:25` swap sensitivity at `2x` fee). `2024-09-24..2024-10-10` excluded. `2026` kept blind. Zero `yfinance`, zero financial ratios, zero `fund_cnt_qoq`. `X0_E0_BASE` verified `100%` parity vs `l50_referee_ext.py` (`EW=31.49x`, `P5_Med=914.95x`, `2Slot=54.43x`, `3Slot=19.91x`).

---

## 1. Brutally Honest Verdict ("买入后卖出规则是不是太死板应该改变？")

**NO — on genuine institutional alpha streams (`L4.8_BASE` and `L4.8_NO_ROT_POL2`), the current `E0` exit rule (`Branch Clock + ThickTrail 20%/9% + 3d ZT`) is NOT too rigid.** Every early-cut (`X6..X9`), tighter-trail (`X5`), fixed-clock (`X1..X3`), flattened-clock (`X4`), and generalized opportunity-cost slot-swap (`X10..X12`) mechanism **reduces** schedule-invariant portfolio compounding (`2Slot_FULL`, `MC50_Perturb5_Med/P10`, `Actual_1Slot`, and `120bps`) across `L4.8_BASE` (`0.0%–12.0%` Perturb5 beat rate) and `L4.8_NO_ROT_POL2` (`0.0%–38.0%` beat rate).

1. **Trade-level edge vs Portfolio compounding**:
   - Cutting losers early (`X6`, `X7`, `X9`, `X10`, `X11`) destroys `POL` (`+7.12% / 69% WR -> +3.17%..+4.71% / 46%..53% WR`) and `SG` (`+4.85% -> +2.54%..+3.23%`), slashing `L4.8_BASE` `EW_FULL` (`31.49x -> 19.65x..25.47x`) and crashing `2Slot` (`54.43x -> 14.11x..30.05x`) and `P5_Med` (`914.95x -> 43.68x..161.38x`).
   - Flattening branch clocks to `10d` (`X4_UNIFIED_10D_TRAIL`) appears higher on `L4.8_BASE` `EW_FULL` (`45.70x` vs `31.49x`) only via reduced `EW` overlap dilution with `ROT` — it **hurts** `POL` (`+7.12% -> +4.94%`) and `US` (`+6.20% -> +4.98%`), loses on `L4.8_NO_ROT_POL2` (`EW 44.77x vs 48.20x`), and collapses `L4.8_BASE` `2Slot` (`25.95x`) and `P5_Med` (`83.05x`).
2. **Same-day `09:25` swap (`X12`) vs `T+2` lag (`X10`)**: Removing the `T+2` settlement lag with `2x` transaction fee (`X12`) actually performs **worse** than `X10` (`L4.8_BASE` `2Slot 20.85x vs 22.54x`, `P5_Med 31.95x vs 44.30x`; `L4.8_NO_ROT_POL2` `2Slot 14.60x vs 24.59x`). `X10` fails not from `T+2` cash lag, but because cutting `age>=4, cr<0%` trades sacrifices institutional recovery tails. *(Forensic check: restricting `X10` ONLY to `ROT` holdings swaps into non-`ROT` signals preserves `EW_FULL=31.33x` and lifts `1Slot P5_P10` `364.15x -> 521.91x`, though `2Slot` still dips `54.43x -> 50.37x`.)*
3. **Why Stream 3 (`CLEAN_P7_P3_P4`) flipped**: On a low-edge noisy stream (`MeanRet +0.73%`, `WR 48.8%`, `EW_FULL 0.67x`), tighter trails (`X5`: `2Slot 3.03x -> 3.74x`, `P5_Med 1.81x -> 3.02x`, `Beat_X0 94%`) and `sw2` collapse cuts (`X9`: `EW 0.67x -> 1.39x`, `2Slot 3.03x -> 4.00x`, `MDD -54.8% -> -38.3%`) help only by trimming negative-alpha trades. High-alpha entries need `E0`'s breathing room.

---

## 2. Stream 1: `L4.8_BASE` (`n=443` trades, `30bps` primary + `120bps`)

| Exit_ID | EW_FULL | EW_OOS26 | 2Slot_FULL | 2Slot_OOS26 | P5_Med | P5_P10 | Act_1Slot | AvgHold | WR | MeanRet | 2S_120 | 2S_MDD | Calmar | Beat_X0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`X0_E0_BASE`** | 31.49x | 2.30x | **54.43x** | 2.39x | **914.95x** | **364.15x** | **1325.48x** | 10.67d | 59.4% | +4.35% | **27.08x** | -21.70% | **4.48** | — |
| `X1_FIXED_5D` | 9.02x | 1.92x | 7.37x | 1.75x | 15.48x | 9.82x | 20.22x | 5.01d | 55.1% | +1.71% | 2.58x | -27.17% | 1.49 | 0.0% |
| `X2_FIXED_10D` | 44.32x | 2.65x | 20.82x | 1.93x | 64.18x | 34.61x | 71.78x | 9.92d | 57.3% | +3.99% | 10.14x | -29.65% | 2.27 | 0.0% |
| `X3_FIXED_15D` | 33.40x | **3.53x** | 20.51x | **3.40x** | 65.84x | 31.54x | 79.61x | 14.79d | 59.4% | **+4.66%** | 11.80x | -45.14% | 1.49 | 0.0% |
| `X4_UNIFIED_10D_TRAIL` | **45.70x** | 2.69x | 25.95x | 1.93x | 83.05x | 47.69x | 105.62x | 9.88d | 57.3% | +3.89% | 12.58x | -29.65% | 2.49 | 0.0% |
| `X5_TIGHT_TRAIL_15_6` | 25.71x | 2.27x | 43.68x | 2.38x | 487.62x | 263.35x | 675.20x | 10.34d | **59.8%** | +4.07% | 21.17x | -22.00% | 4.09 | 12.0% |
| `X6_EARLY_FAIL_D46_M5` | 25.47x | 2.61x | 14.52x | 1.77x | 120.66x | 72.76x | 147.72x | 8.88d | 51.2% | +2.95% | 6.75x | -30.77% | 1.87 | 0.0% |
| `X7_D5_NEG_TO_CASH` | 20.76x | 2.55x | 30.05x | 1.92x | 161.38x | 101.56x | 215.24x | 8.11d | 46.7% | +3.02% | 13.42x | **-18.25%** | 4.29 | 0.0% |
| `X8_LONG_NONPROMO_D8` | 31.32x | 2.26x | 40.13x | 1.94x | 678.17x | 284.09x | 1049.34x | 10.03d | 56.9% | +4.11% | 19.52x | -21.25% | 4.10 | 0.0% |
| `X9_SISTER_WARN_D3` | 24.83x | 2.90x | 14.11x | 1.95x | 43.68x | 24.96x | 53.90x | 8.78d | 51.9% | +3.09% | 6.47x | -26.79% | 2.12 | 0.0% |
| `X10_UNIV_SLOT_SWAP_NEG_T2` | 22.07x | 2.14x | 22.54x | 1.96x | 44.30x | 29.30x | 55.52x | 8.10d | 44.7% | +2.68% | 9.97x | -22.52% | 3.10 | 0.0% |
| `X11_UNIV_SLOT_SWAP_WEAK_T2` | 19.65x | 2.19x | 14.97x | 1.99x | 70.15x | 43.76x | 103.56x | 7.26d | 50.3% | +2.20% | 6.22x | -22.52% | 2.59 | 0.0% |
| `X12_UNIV_SLOT_SWAP_SAMEDAY_2XFEE` | 19.70x | 2.12x | 20.85x | 1.89x | 31.95x | 21.06x | 33.55x | 8.12d | 44.0% | +2.59% | 6.62x | -24.29% | 2.78 | 0.0% |

*Branch MeanRet/WR on `L4.8_BASE`*: `X0` = `POL +7.12%/69% | US +6.20%/73% | SG +4.85%/55% | PB +8.68%/69% | ROT +1.12%/52%`; `X10` (`202` cuts) = `POL +3.17%/46% | US +4.87%/47% | SG +3.23%/45% | PB +8.78%/62% | ROT +0.58%/40%`.

---

## 3. Stream 2: `L4.8_NO_ROT_POL2` (`n=275` trades, ROT & lone-wolf POL `< 2` dropped)

| Exit_ID | EW_FULL | EW_OOS26 | 2Slot_FULL | 2Slot_OOS26 | P5_Med | P5_P10 | Act_1Slot | AvgHold | WR | MeanRet | 2S_120 | 2S_MDD | Calmar | Beat_X0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`X0_E0_BASE`** | **48.20x** | 2.24x | **36.84x** | 2.26x | **215.45x** | **125.74x** | **325.67x** | 12.13d | 64.0% | +6.38% | **21.93x** | -28.01% | 3.02 | — |
| `X1_FIXED_5D` | 10.16x | 1.92x | 5.95x | 1.70x | 5.71x | 4.29x | 5.74x | 5.01d | 54.9% | +2.36% | 2.71x | **-22.77%** | 1.55 | 0.0% |
| `X2_FIXED_10D` | 42.68x | 2.60x | 31.12x | 1.84x | 45.98x | 34.24x | 45.15x | 9.87d | 59.3% | +5.47% | 17.80x | -31.30% | 2.53 | 0.0% |
| `X3_FIXED_15D` | 36.44x | **3.32x** | 33.51x | **2.94x** | 169.21x | 73.00x | 203.84x | 14.66d | 63.3% | **+6.50%** | 21.01x | -30.07% | 2.71 | 22.0% |
| `X4_UNIFIED_10D_TRAIL` | 44.77x | 2.63x | 31.60x | 1.84x | 61.60x | 35.93x | 71.31x | 9.80d | 59.3% | +5.35% | 18.07x | -31.30% | 2.55 | 0.0% |
| `X5_TIGHT_TRAIL_15_6` | 37.33x | 2.21x | 25.22x | 2.25x | 121.65x | 75.50x | 156.38x | 11.63d | **64.7%** | +5.92% | 14.75x | -33.22% | 2.20 | 14.0% |
| `X6_EARLY_FAIL_D46_M5` | 26.93x | 2.53x | 14.13x | 1.67x | 82.11x | 49.71x | 112.71x | 9.59d | 51.3% | +4.15% | 7.97x | -27.79% | 2.04 | 0.0% |
| `X7_D5_NEG_TO_CASH` | 25.55x | 2.46x | 16.80x | 1.82x | 77.78x | 44.07x | 95.67x | 8.79d | 47.3% | +4.52% | 9.14x | -34.90% | 1.76 | 0.0% |
| `X8_LONG_NONPROMO_D8` | 47.51x | 2.20x | 33.36x | 1.84x | 208.50x | 121.83x | 323.65x | 11.03d | 60.0% | +6.01% | 19.32x | -25.42% | **3.20** | 38.0% |
| `X9_SISTER_WARN_D3` | 32.30x | 2.81x | 12.39x | 1.84x | 22.55x | 14.93x | 21.94x | 9.47d | 54.5% | +4.60% | 6.86x | -26.79% | 1.99 | 0.0% |
| `X10_UNIV_SLOT_SWAP_NEG_T2` | 35.74x | 2.09x | 24.59x | 1.86x | 22.34x | 10.94x | 25.42x | 9.44d | 49.5% | +4.23% | 13.38x | -26.13% | 2.77 | 0.0% |
| `X11_UNIV_SLOT_SWAP_WEAK_T2` | 31.49x | 2.13x | 14.71x | 1.76x | 45.78x | 24.14x | 62.00x | 8.65d | 53.1% | +3.63% | 7.78x | -28.28% | 2.05 | 0.0% |
| `X12_UNIV_SLOT_SWAP_SAMEDAY_2XFEE` | 33.00x | 2.08x | 14.60x | 1.79x | 37.15x | 22.11x | 41.60x | 9.48d | 48.7% | +4.13% | 6.30x | -40.08% | 1.44 | 0.0% |

---

## 4. Stream 3: `CLEAN_P7_P3_P4` (Zero-`L4.8`, `n=674` trades, TRAIN-standardized union)

| Exit_ID | EW_FULL | EW_OOS26 | 2Slot_FULL | 2Slot_OOS26 | P5_Med | P5_P10 | Act_1Slot | AvgHold | WR | MeanRet | 2S_120 | 2S_MDD | Calmar | Beat_X0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `X0_E0_BASE` | 0.67x | 0.51x | 3.03x | 0.92x | 1.81x | 1.03x | 2.58x | 11.20d | 48.8% | +0.73% | 1.21x | -54.83% | 0.38 | — |
| `X1_FIXED_5D` | 1.31x | **0.95x** | 1.87x | **1.62x** | 0.94x | 0.57x | 0.76x | 4.99d | 48.1% | +0.26% | 0.38x | -53.99% | 0.21 | 18.0% |
| `X2_FIXED_10D` | 0.83x | 0.69x | 1.50x | 0.98x | 2.70x | **1.59x** | 2.09x | 9.95d | 48.7% | +0.71% | 0.56x | -50.94% | 0.14 | 70.0% |
| `X3_FIXED_15D` | 0.67x | 0.58x | 0.98x | 0.85x | 1.46x | 0.91x | 1.71x | 14.87d | 47.6% | +0.66% | 0.47x | -51.94% | -0.01 | 36.0% |
| `X4_UNIFIED_10D_TRAIL` | 0.92x | 0.70x | 1.48x | 1.08x | 1.99x | 1.14x | 1.52x | 9.92d | 48.8% | +0.70% | 0.55x | -52.57% | 0.13 | 48.0% |
| `X5_TIGHT_TRAIL_15_6` | 0.73x | 0.50x | 3.74x | 1.03x | **3.02x** | 1.58x | **3.74x** | 11.03d | **49.4%** | **+0.75%** | **1.49x** | -49.76% | 0.50 | **94.0%** |
| `X6_EARLY_FAIL_D46_M5` | 0.69x | 0.52x | 0.97x | 0.53x | 0.46x | 0.30x | 0.40x | 9.31d | 43.3% | +0.22% | 0.35x | -61.59% | -0.01 | 2.0% |
| `X7_D5_NEG_TO_CASH` | 0.84x | 0.65x | 2.12x | 0.89x | 1.61x | 0.91x | 1.64x | 8.20d | 38.1% | +0.38% | 0.67x | -44.89% | 0.30 | 42.0% |
| `X8_LONG_NONPROMO_D8` | 0.79x | 0.66x | 3.28x | 0.91x | 2.42x | 1.15x | 2.25x | 10.42d | 47.0% | +0.73% | 1.26x | -45.41% | 0.49 | 54.0% |
| `X9_SISTER_WARN_D3` | **1.39x** | 0.88x | **4.00x** | 1.31x | 1.75x | 1.17x | 1.55x | 9.18d | 45.0% | +0.73% | 1.37x | **-38.26%** | **0.69** | 42.0% |
| `X10_UNIV_SLOT_SWAP_NEG_T2` | 0.68x | 0.59x | 1.22x | 0.93x | 1.94x | 1.34x | 1.95x | 7.64d | 35.5% | +0.36% | 0.39x | -42.49% | 0.08 | 52.0% |
| `X11_UNIV_SLOT_SWAP_WEAK_T2` | 0.75x | 0.64x | 1.81x | 1.07x | 0.46x | 0.29x | 0.46x | 6.42d | 45.1% | +0.18% | 0.50x | -41.97% | 0.25 | 4.0% |
| `X12_UNIV_SLOT_SWAP_SAMEDAY_2XFEE` | 0.62x | 0.58x | 1.28x | 0.78x | 1.51x | 0.71x | 1.61x | 7.81d | 35.9% | +0.28% | 0.19x | -58.34% | 0.07 | 32.0% |

---

## 5. Files Delivered

- `sim-portfolio/backtests_astock2/l50_ground_up_20261209/stage3_exits.py`
- `sim-portfolio/backtests_astock2/l50_ground_up_20261209/stage3_exits_results.csv`
- `sim-portfolio/backtests_astock2/l50_ground_up_20261209/stage3_exits_report.md`

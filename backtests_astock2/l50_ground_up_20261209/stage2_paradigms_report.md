# L5.0 Stage 2: Schedule-Invariant Referee Extension & 7 Conflicting Paradigms Report (2026-12-09)

> **Strict Blind OOS Protocol**: All priors (`P3` interior decile centers, `P5` z-score mean/std) and entry thresholds (`Thr`) were calibrated strictly on `TRAIN (2021-2023)` & `VAL (2024-2025)` (`date <= 2025-12-31`), then frozen for **one single blind pass** across `2021-2026` (`l50_master_panel_2021_2026.parquet`) and `l50_sanity_20261208.parquet`. Zero `L4.8` formulas, zero `95.01` floors, zero `yfinance`, zero financial valuation metrics, zero `fund_cnt_qoq`, and `<= 8` factors per paradigm.

---

## 1. What `l50_referee_ext.py` Exposed About `L4.8_BASE`

In `l50_referee.py`, `L4.8_BASE` (`S5_BT5U_HNVETO`) showed `MC50_SingleSlot` start-offset median `1325.48x` (`P10 = 1155.58x`, with offsets `0..36` coalescing to the exact same `1325.48x` chain). Adding `MC50_Perturb5` (`p=0.05` random entry-drop across 50 seeded runs `42..91`) and `TwoSlot` / `ThreeSlot` parallel equal-weight portfolios (`1/K` capital per slot, cash earns 0%) breaks that coalescence trap:

- `L4.8_BASE` `Actual_1Slot = 1325.48x` (`MDD = -24.78%`), **but** `Perturb5_Med = 914.95x`, `Perturb5_P10 = 364.15x`, `Perturb5_P90 = 1368.29x` -> **`Perturb5_Ratio (P10 / Actual) = 0.275`** (a 72.5% drop in the bottom decile from a 5% trade-skip perturbation).
- On equal-weight multi-slot scaling (`30bps`): `EW_FULL = 31.49x` (`EW_VAL = 2.92x`, `EW_OOS26 = 2.30x`), `TwoSlot_FULL = 54.43x` (`TwoSlot_VAL = 3.14x`, `TwoSlot_OOS26 = 2.39x`, `MDD = -21.70%`, `Calmar = 4.48`), `ThreeSlot_FULL = 19.91x` (`ThreeSlot_OOS26 = 2.03x`).
- **Verdict**: `L4.8_BASE` remains far ahead of every isolated 8-factor paradigm on aggregate compounding (`31.49x EW`, `54.43x 2Slot`), yet its `1325.48x` 1-slot headline sits near `P90` (`1368.29x`) and shows severe path-dependence (`Perturb5_Ratio = 0.275`).

---

## 2. Full Blind Comparison Table (`30bps` primary, plus `120bps`)

| Model | Hold | Thr | nDays | EW_TR | EW_VAL | EW_OOS26 | EW_FULL | EW_120 | P5_Med | P5_P10 | P5_Ratio | Act_1Slot | Beat_L48 | 2Slot_FULL | 2Slot_VAL | 2Slot_OOS26 | 2Slot_MDD | 2Slot_Calmar | 3Slot_FULL | 3Slot_OOS26 | Top1_Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `L4.8_BASE` | 10d | 95.00 | 443 | 4.68x | 2.92x | 2.30x | 31.49x | 12.00x | 914.95x | 364.15x | 0.275 | 1325.48x | 0.0% | 54.43x | 3.14x | 2.39x | -21.7% | 4.48 | 19.91x | 2.03x | +4.047% |
| `P1_LIQUID_LEADER` | 10d | 73.67 | 279 | 1.22x | 1.98x | 0.76x | 1.83x | 0.76x | 0.89x | 0.54x | 0.684 | 0.79x | 0.0% | 1.65x | 2.23x | 1.02x | -49.0% | 0.18 | 1.99x | 1.10x | +1.821% |
| `P2_TOPDOWN_FUNNEL` | 10d | 72.61 | 263 | 0.33x | 0.71x | 1.10x | 0.26x | 0.12x | 0.17x | 0.15x | 0.882 | 0.17x | 0.0% | 0.41x | 0.69x | 1.14x | -73.7% | -0.19 | 0.69x | 1.23x | -0.262% |
| `P3_INVERTED_U_BELL` | 10d | 83.00 | 424 | 0.63x | 1.31x | 1.42x | 1.18x | 0.39x | 2.72x | 1.76x | 0.505 | 3.49x | 0.0% | 1.34x | 1.18x | 1.38x | -43.3% | 0.12 | 1.14x | 1.17x | +0.229% |
| `P4_CONTRARIAN_SPRING` | 15d | 67.59 | 244 | 1.38x | 1.40x | 0.51x | 0.98x | 0.53x | 0.96x | 0.66x | 0.658 | 1.00x | 0.0% | 0.90x | 0.92x | 0.62x | -61.0% | -0.03 | 1.36x | 0.70x | +1.356% |
| `P5_PURE_TAPE_STRUCTURE` | 10d | 66.92 | 456 | 0.20x | 1.06x | 0.39x | 0.08x | 0.03x | 0.42x | 0.16x | 0.189 | 0.83x | 0.0% | 0.33x | 0.96x | 0.67x | -73.1% | -0.23 | 0.28x | 0.82x | -1.166% |
| `P6_CATALYST_CROSSMKT` | 15d | 62.04 | 387 | 0.51x | 0.93x | 1.30x | 0.62x | 0.29x | 0.68x | 0.50x | 0.700 | 0.71x | 0.0% | 1.17x | 1.80x | 0.86x | -54.6% | 0.05 | 0.95x | 0.85x | -0.166% |
| `P7_COLD_TO_HOT_INFLECTION` | 10d | 50.79 | 243 | 1.06x | 1.17x | 0.99x | 1.23x | 0.52x | 3.23x | 1.94x | 0.519 | 3.74x | 0.0% | 2.29x | 1.58x | 0.97x | -29.9% | 0.51 | 1.49x | 1.00x | +0.536% |

*(Note: `VAL_P5_Med` / `OOS26_P5_Med` highlights: `P1` `1.85x / 0.82x`, `P3` `2.93x / 1.86x`, `P7` `2.21x / 0.82x`, `P2` `0.66x / 1.08x`, `P6` `0.80x / 0.70x`, `P4` `0.68x / 0.61x`, `P5` `0.92x / 0.76x`.)*

---

## 3. Ruthlessly Honest Paradigm-by-Paradigm Diagnosis

### Which Paradigms Work & Where Each Shines
1. **`P7_COLD_TO_HOT_INFLECTION` (Strongest Standalone Stability & Diversification)**:
   - Positive across `TRAIN (1.06x)` and `VAL (1.17x)`, flat in `OOS26 (0.99x)`, **#1 among new paradigms on `Perturb5_Med` (`3.23x`, `P10 = 1.94x`)**, **#1 on `2Slot_FULL` (`2.29x`, `MDD = -29.89%`, `Calmar = 0.51`)**, and `2Slot_FULL_120 = 1.25x` (survives 120bps!).
   - Critically, `P7` has the **lowest correlation to every other strategy** (`0.155` vs `L4.8_BASE`, `0.095–0.179` vs all models in `VAL+OOS26`, `11.9%–19.1%` Jaccard overlap). Buying quiet, chip-concentrated (`hn_clean <= 0`) stocks on their day-1 volume/institutional ignition genuinely captures an orthogonal alpha pocket.
2. **`P3_INVERTED_U_BELL` (Strongest Blind `OOS26` & Regime-Resilient Nonlinearity)**:
   - Using zero linear monotonic stacking and strictly `TRAIN`-calibrated interior decile centers (`amp20: 0.35, real_turn: 0.55, real_turn_20d: 0.35, abps: 0.25, ret20: 0.35, pos60: 0.25, float_mv_yi: 0.55, fund_cnt: 0.55`), `P3` achieved **`EW_OOS26 = 1.42x`** (#1 of all 7 in 2026!), `OOS26_P5_Med = 1.86x` (`P10 = 1.16x`), `2Slot_OOS26 = 1.38x`, and `Perturb5_Med = 2.72x` (`P10 = 1.76x`).
   - It struggled only in the `2021-2023` bear market (`EW_TRAIN = 0.63x`) without macro regime gating, then beat `1.30x+` in both `VAL` and `OOS26`.
3. **`P1_LIQUID_LEADER` (Top `Top1_Mean` +1.821% & `VAL` Bull Engine, Weak in Chop)**:
   - Directly reversing `L4.8 POL`'s low-turnover/oversold bias, `P1` posted the **highest `EW_FULL` (`1.83x`)**, **highest `Top1_Mean_Pct` (`+1.821%`)**, **highest `Top1_Minus_Pool_Pct` (`+0.625%`)**, and **crushed `VAL (2024-2025)` (`EW_VAL = 1.98x`, `2Slot_VAL = 2.23x`, `3Slot_VAL = 1.85x`)**.
   - However, `P1` gave back gains in `OOS26` (`EW = 0.76x`, though `2Slot_OOS26 = 1.02x`, `3Slot_OOS26 = 1.10x`) and `EW_FULL_120 = 0.76x`, showing that chasing `abps >= 10` without turnover control or chop gating suffers sharp single-slot variance (`Actual_1Slot_MDD = -68.45%`).

### Which Paradigms Failed or Are Strictly Regime-Dependent
4. **`P4_CONTRARIAN_SPRING` (Right Thesis, Too Loose Systemic Trigger)**:
   - Worked in `TRAIN (1.38x)` and `VAL (1.40x)` and produced extraordinary institutional sanity picks on major crash/reversal dates (`2025-04-11 东山精密/立讯精密`; `2026-11-25 天孚通信`; `2026-12-08 摩尔线程/天孚通信/兴森科技`).
   - Why did `OOS26` drop to `0.51x` despite `+1.356%` `Top1_Mean`? The gate `(c3_dd120 <= -0.05 | ew_dd20 <= -0.07) & (pol_macro_shock >= 0.20 | mkt_up_ratio >= 0.65 | pol_rescue_10d >= 1)` fired **244 times** across 6 years (including `55` times in `2026` alone during routine summer pullbacks like `2026-06-15 腾景科技 -25.7%` and `2026-07-14 中国巨石 -35.1%`), instead of restricting to true capitulation springs (`<= 25` waves).
5. **`P6_CATALYST_CROSSMKT` (2024-2026 Bull-Chain Conditional, Fails 2021-2023)**:
   - Lost in `TRAIN (0.51x)` when US tech/AI chains were in bear/chop, then recovered to `2Slot_VAL = 1.80x` and `EW_OOS26 = 1.30x` (`2Slot_FULL = 1.17x`). It cannot run standalone without a market/US regime switch.
6. **`P2_TOPDOWN_FUNNEL` (Falsified as Fixed-Clock Naive Top-5 Sector Chasing)**:
   - Without regime adaptation or `real_turn_20d` cooling (`<= 8%` or `SW1 -> SW2` multi-pillar gating as in `V51_S2_NOFIN`), blindly buying Top-5 20d/5d `sw2` winners on a 10d clock got `EW_FULL = 0.26x` (`Top1_Mean = -0.262%`, `TRAIN = 0.33x`, `VAL = 0.71x`, improving only to `OOS26 = 1.10x`, `3Slot_OOS26 = 1.23x`). Note on `2026-01-27` its picks (`兆易创新, 中金黄金, 源杰科技`) were sensible, showing the sector funnel helps stock quality on trend days, but chasing 5d/20d sector strength in chop/bear markets destroys capital.
7. **`P5_PURE_TAPE_STRUCTURE` (Falsified — Worst Performer)**:
   - Pure price-volume breakout + shrinkage pullback (`P5b` post-`+35%` pullbacks with `amt_vs_ma20 <= 1.05` and no smart-money/regime filter) collapsed to **`EW_FULL = 0.08x`** (`TRAIN = 0.20x`, `VAL = 1.06x`, `OOS26 = 0.39x`, `Top1_Mean = -1.166%`, `MDD = -94.22%`). This cleanly confirms that pure tape momentum/pullback structures without institutional ownership, turnover/crowding control, and market regime context have negative expectancy in A-shares.

---

## 4. Correlation & Complementarity Discoveries (`stage2_paradigms_corr.csv`)

- **Orthogonal Core (`P7_COLD_TO_HOT_INFLECTION`)**: Daily `EW_Top1` return correlation with all 7 other strategies sits in **`0.126..0.178` (FULL)** and **`0.095..0.179` (VAL+OOS26)**, with Jaccard day overlap **`11.9%..19.1%`**.
- **Polar Regime Split (`P4` vs `P1`/`P2`)**: `P4_CONTRARIAN_SPRING` vs `P2_TOPDOWN_FUNNEL` has **`6.7%` Jaccard day overlap** and **`0.146` FULL correlation**; `P4` vs `P1_LIQUID_LEADER` has **`10.8%` Jaccard overlap** and **`0.191` FULL correlation**. `P4` fires in market drawdowns/inflections (`2025-04-11`, `2026-11-25`, `2026-12-08`), precisely when `P1` and `P2` sit in cash (`0` gated rows on `2026-11-25`).
- **Mid-Correlation Cluster (`P3` & `P6` & `P4`)**: `P3_INVERTED_U_BELL` has moderate `0.208–0.416` FULL correlation and completely different stock selection (`2026-12-08` picked mid-cap semiconductor/military names `捷捷微电, 火炬电子, 图南股份`, while `P4` picked mega-cap AI/semi leaders `摩尔线程, 天孚通信, 兴森科技`).

---

## 5. Sanity Audit Snapshot (`2026-12-08` & `2026-11-25` & Key Landmarks)

| Date | `L4.8_BASE` #1 | `P1` #1 | `P2` #1 | `P3` #1 | `P4` #1 | `P5` #1 | `P6` #1 | `P7` #1 |
|---|---|---|---|---|---|---|---|---|
| `2026-12-08` | *(N/A >12-02)* | *(0>=thr; raw top: 拓维信息 54.1)* | *(0>=thr; raw top: 常山北明 59.3)* | **捷捷微电** (`半导体`, 4.63亿, +6.48%, 83.99) | **摩尔线程** (`半导体`, 69.50亿, +8.21%, 80.20; #2 天孚通信 80.15) | *(0>=thr; raw top: 小熊电器 55.1)* | *(0>=thr; raw top: 联讯仪器 60.8)* | *(0>=thr; raw top: 古越龙山 39.8)* |
| `2026-11-25` | 惠城环保 (`环境治理`, 4.40亿, 120.52) | *(Cash)* | *(Cash)* | *(Cash)* | **天孚通信** (`通信设备`, 117.16亿, +7.65%, 86.15) | 冰山冷热 (`通用设备`, 33.00亿, +9.54%, 69.91) | *(Cash)* | *(Cash)* |
| `2026-11-26` | 中际旭创 (197.1亿, 126.17) | *(Cash)* | *(Cash)* | *(Cash)* | **生益科技** (63.3亿, 87.51) | 九阳股份 (51.8亿, 74.61) | **工业富联** (53.2亿, 70.58) | *(Cash)* |
| `2026-11-18` | 澜起科技 (47.0亿, 127.16) | *(Cash)* | *(Cash)* | *(Cash)* | **工业富联** (65.0亿, 91.70) | *(Cash)* | **天孚通信** (54.0亿, 77.45) | *(Cash)* |
| `2026-09-18` | 中国核电 (5.8亿, 102.69) | **新易盛** (185.1亿, 74.75) | *(Cash)* | 亚翔集成 (7.0亿, 83.93) | **阳光电源** (50.6亿, 77.77) | 九州一轨 (9.6亿, 69.35) | **京东方A** (123.6亿, 68.53) | *(Cash)* |
| `2025-04-11` | 蓝思科技 (27.2亿, 111.79) | *(Cash)* | *(Cash)* | 力量钻石 (3.5亿, 83.41) | **东山精密** (33.6亿, 79.47; #2 立讯精密) | *(Cash)* | *(Cash)* | *(Cash)* |
| `2024-09-26` | 财富趋势 (10.6亿, 122.16) | **东方财富** (143.6亿, 80.07) | *(Cash)* | 启明星辰 (3.0亿, 85.23) | *(Cash)* | 三六五网 (8.3亿, 75.47) | 兆威机电 (3.0亿, 68.23) | 口子窖 (6.8亿, 68.23; #2 兆易创新) |

---

## 6. Stage 3 Synthesis Implications (Ground-Up Takeaways)

1. **No single 8-factor paradigm matches `L4.8_BASE` alone** — `L4.8` achieves `31.49x` EW and `54.43x` `2Slot` by combining multiple orthogonal mechanisms across regimes.
2. **Three high-potential orthogonal building blocks emerged cleanly from zero**:
   - **`P7_COLD_TO_HOT_INFLECTION`** (`Perturb5_Med 3.23x, 2Slot 2.29x, Calmar 0.51`, `corr=0.10..0.18` with everything) -> quiet, chip-concentrated stocks experiencing day-1 volume/institutional ignition.
   - **`P3_INVERTED_U_BELL`** (`OOS26 EW 1.42x, Perturb5_Med 2.72x`) -> non-monotonic sweet-zone scoring prevents D1 dead zombies and D10 blowoff chasing.
   - **`P1_LIQUID_LEADER`** (`EW_VAL 1.98x, 2Slot_VAL 2.23x, Top1_Mean +1.821%`) + **`P4` true capitulation springs** (`2025-04-11`, `2026-11-25`, `2026-12-08` big-cap tech reversals) -> need regime gating (`reg_dual` / tighter `c3_dd120` capitulation threshold) so they do not bleed in chop.
3. **Clear falsifications to discard permanently**: pure tape without institutional/crowding filters (`P5 = 0.08x`) and blind Top-5 sector rotation chasing (`P2 = 0.26x`).

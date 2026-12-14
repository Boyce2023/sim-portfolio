# RD064 Pure Table-Swap Controlled Experiment on L5.2

## Executive Conclusion (Zero Formula / Weight / Threshold Changes)

1. **Direct Answer to Buwen ("只换底层表格、其他不变")**: **A blind 1-to-1 pure table swap does NOT preserve `L5.2` full-history performance (`FULL_30`: `121.99x` -> `3.61x`..`30.89x`), BUT replacing ONLY `SW2` with `82 L2` computed on `T1+T2` core members (`SWAP_A2_SW2_TO_82L2_CORE`) materially BEATS `L5.2` in 2026 OOS (`EW_26_30`: `3.84x` vs `2.30x` `+67%`, `26H2`: `0.87x` vs `0.73x`, `26_1S`: `5.11x` vs `4.85x`, `Ex300`: `+424.3%` vs `+398.2%`)!**
2. **Why `SUB_THEME -> 82 L2` (`SWAP_B` / `SWAP_C`) Drops**: `L5.2`'s `60` `SUB_THEME` buckets are tight event/catalyst clusters (`sp2`, `t4`, `def_rk`), whereas `82 L2` tracks have `51-64` stocks median (`1-340` range), diluting `t2_dual_t4` / `sp2` / `def_rk` (`SWAP_B2_SUB_TO_82L2_L1`: `FULL=30.89x`, `26=1.36x`; `SWAP_C1/C2`: `3.61x..6.11x`).
3. **Why `SWAP_A2_CORE` Beats `L5.2` in 2026 Yet Drops in 2021-2024 IS (`1.92x`)**: In `stock_wave_elo_pit_5y.parquet`, `T1+T2` share was only `14.8%` (`2021`), `21.8%` (`2022`), `20.3%` (`2023`), `20.0%` (`2024`), rising to `25.5%` (`2025`) and **`37.1%` (`2026`)**, while `miss_streak >= 2` stale old stocks rose from `0.2%` (`2021`) to **`15.0%` (`2026`)**. Keeping `T1+T2` core-only purifies 2026 theme heat (`3.84x`), while starving IS 2021-2024 track denominators; meanwhile `L5.2` `SW2` formulas (`intra_sw2_rk_r20`, `sw2_pct_r20`, `ctx43` climax) were calibrated on `131` Shenwan industries.
4. **Control Audit Fidelity**:
   - `L52_FROZEN_PARITY`: exact baseline match (`nD=254, FULL_30=121.99x, EW80=80.28x, 2S30=69.54x, Act1S=552.88x, 26_1S=4.85x`).
   - `L52_RECOMP_ORIG_DIRECT` (re-scoring `L4.8 -> L5.2` from `mainline_reflexivity_pit` + `ZSXQ`): `nD=254, FULL_30=118.79x, 26=2.30x, Act1S=552.88x, 26_1S=4.85x`.
   - `L52_RECOMP_ORIG_PURETAPE_FL` (recomputing Table-2 daily matrices with `fl_proj`, without `ZSXQ`): `nD=242, FULL_30=54.59x, 26=1.85x, Act1S=152.81x`.
   - `2024-12-31` physical truncation drift check: **`0.0`** across 20 82-track daily matrices (`T_2024=969`).

> Experiment rule: **Zero formula, weight, threshold (`95.0`), or exit rule changes**. Only the underlying `stock -> sector/sub-theme` lookup table is swapped from old `SW2` / `SUB_THEME` to strictly PIT `82-Track Master` (`all_a_mainline_pit_5y.parquet`, `as_of_date < sig_date`).

## Full D15 Comparison Table

| Exp | nDays | IS(30) | VAL(30) | 26OOS(30) | 26H2(30) | FULL(30) | FULL(80) | FULL(120) | Ex3 | WR% | Med% | MDD% | Ex300% | 2S(30) | Act1S(30) | 26_1S(30) | MC50_Med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L52_FROZEN_PARITY` | 254 | 12.19x | 4.35x | 2.30x | 0.73x | 121.99x | 80.28x | 57.46x | 1204296.62x | 67.3% | +6.00% | -43.37% | +12121.6% | 69.54x | 552.88x | 4.85x | 361.66x |
| `L52_RECOMP_ORIG_DIRECT` | 254 | 11.78x | 4.39x | 2.30x | 0.73x | 118.79x | 78.24x | 56.04x | 1197305.24x | 67.7% | +6.00% | -43.37% | +11801.1% | 72.41x | 552.88x | 4.85x | 361.66x |
| `L52_RECOMP_ORIG_PURETAPE_FL` | 242 | 9.28x | 3.18x | 1.85x | 0.83x | 54.59x | 35.95x | 25.75x | 109051.86x | 65.3% | +5.22% | -35.82% | +5381.3% | 34.67x | 152.81x | 3.55x | 126.95x |
| `SWAP_A_SW2_TO_82L2` | 246 | 2.47x | 1.63x | 2.27x | 0.71x | 9.14x | 5.96x | 4.23x | 4958.07x | 64.2% | +5.04% | -45.09% | +836.3% | 11.86x | 5.88x | 2.77x | 6.50x |
| `SWAP_A2_SW2_TO_82L2_CORE` | 273 | 1.92x | 1.83x | 3.84x | 0.87x | 13.54x | 8.73x | 6.15x | 18558.58x | 61.2% | +4.77% | -42.89% | +1276.3% | 16.55x | 33.10x | 5.11x | 28.10x |
| `SWAP_B_SUB_TO_82L2` | 245 | 6.48x | 3.35x | 1.36x | 0.64x | 29.45x | 19.29x | 13.75x | 69030.93x | 64.5% | +5.26% | -50.18% | +2867.5% | 30.34x | 61.63x | 2.64x | 64.28x |
| `SWAP_B2_SUB_TO_82L2_L1` | 245 | 6.80x | 3.35x | 1.36x | 0.64x | 30.89x | 20.23x | 14.42x | 77143.98x | 64.9% | +5.26% | -50.18% | +3011.4% | 32.15x | 68.87x | 2.64x | 71.83x |
| `SWAP_B_PURE_NOZSXQ` | 244 | 6.80x | 2.71x | 1.32x | 0.64x | 24.25x | 15.92x | 11.38x | 61700.62x | 64.8% | +5.16% | -50.18% | +2347.8% | 29.52x | 51.36x | 2.64x | 53.84x |
| `SWAP_C1_BOTH_82L2_82L2` | 204 | 1.90x | 1.19x | 1.59x | 0.58x | 3.61x | 2.49x | 1.85x | 3732.13x | 66.2% | +5.82% | -54.09% | +284.1% | 8.40x | 13.98x | 2.55x | 13.95x |
| `SWAP_C2_BOTH_32L1_82L2` | 223 | 3.15x | 1.26x | 1.54x | 0.58x | 6.11x | 4.07x | 2.94x | 1767.24x | 60.5% | +4.33% | -53.63% | +533.8% | 7.47x | 13.85x | 1.40x | 12.09x |
| `SWAP_C_PURE_NOZSXQ` | 225 | 3.15x | 1.39x | 1.61x | 0.61x | 7.05x | 4.70x | 3.40x | 2305.92x | 61.3% | +4.33% | -51.29% | +627.6% | 9.14x | 16.75x | 1.40x | 14.88x |
| `SWAP_D1_82L2_EX_T4_MISS2` | 213 | 2.06x | 1.25x | 2.56x | 0.82x | 6.59x | 4.48x | 3.29x | 2820.12x | 65.7% | +5.28% | -45.02% | +581.6% | 5.74x | 2.96x | 4.54x | 3.19x |
| `SWAP_D2_82L2_T12_ONLY` | 213 | 2.52x | 1.17x | 2.21x | 0.72x | 6.53x | 4.49x | 3.32x | 1953.10x | 62.4% | +4.72% | -43.03% | +576.0% | 4.48x | 5.98x | 3.14x | 6.01x |

## Key 2026 EW Top-1 Trade Diffs vs L5.2 Baseline

### `L52_RECOMP_ORIG_PURETAPE_FL` (9 diffs in 2026: 3 better / 6 worse, avg delta -8.65pp)
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-01-06 [REPLACED]: `688615 合合信息` (+27.58%) -> `002738 中矿资源` (-1.47%) | delta=-29.05pp
- 2026-05-07 [ADDED]: `CASH CASH` (+0.00%) -> `605589 圣泉集团` (+19.17%) | delta=+19.17pp
- 2026-01-13 [REPLACED]: `000426 兴业银锡` (+39.95%) -> `000960 锡业股份` (+23.13%) | delta=-16.82pp
- 2026-06-10 [DROPPED]: `688777 中控技术` (+12.97%) -> `CASH CASH` (+0.00%) | delta=-12.97pp
- 2026-07-22 [REPLACED]: `301550 斯菱智驱` (+16.68%) -> `300395 菲利华` (+5.88%) | delta=-10.80pp
- 2026-07-02 [ADDED]: `CASH CASH` (+0.00%) -> `000776 广发证券` (-8.77%) | delta=-8.77pp
- 2026-06-25 [DROPPED]: `301611 珂玛科技` (-7.03%) -> `CASH CASH` (+0.00%) | delta=+7.03pp

### `SWAP_A_SW2_TO_82L2` (23 diffs in 2026: 9 better / 14 worse, avg delta -1.98pp)
- 2026-05-20 [REPLACED]: `688627 精智达` (-12.19%) -> `300408 三环集团` (+39.55%) | delta=+51.74pp
- 2026-01-09 [DROPPED]: `688568 中科星图` (+32.17%) -> `CASH CASH` (+0.00%) | delta=-32.17pp
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-05-11 [ADDED]: `CASH CASH` (+0.00%) -> `601126 四方股份` (+28.08%) | delta=+28.08pp
- 2026-06-10 [REPLACED]: `688777 中控技术` (+12.97%) -> `300666 江丰电子` (+39.23%) | delta=+26.26pp
- 2026-01-12 [REPLACED]: `603993 洛阳钼业` (+1.68%) -> `000960 锡业股份` (+27.32%) | delta=+25.64pp
- 2026-10-29 [REPLACED]: `300604 长川科技` (-0.78%) -> `300408 三环集团` (-25.30%) | delta=-24.52pp
- 2026-11-03 [REPLACED]: `688630 芯碁微装` (+7.82%) -> `688002 睿创微纳` (-14.32%) | delta=-22.14pp

### `SWAP_A2_SW2_TO_82L2_CORE` (26 diffs in 2026: 14 better / 12 worse, avg delta +2.19pp)
- 2026-05-20 [REPLACED]: `688627 精智达` (-12.19%) -> `300408 三环集团` (+39.55%) | delta=+51.74pp
- 2026-01-09 [DROPPED]: `688568 中科星图` (+32.17%) -> `CASH CASH` (+0.00%) | delta=-32.17pp
- 2026-11-02 [REPLACED]: `301606 绿联科技` (+18.93%) -> `300450 先导智能` (-12.45%) | delta=-31.38pp
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-05-11 [ADDED]: `CASH CASH` (+0.00%) -> `601126 四方股份` (+28.08%) | delta=+28.08pp
- 2026-06-10 [REPLACED]: `688777 中控技术` (+12.97%) -> `300666 江丰电子` (+39.23%) | delta=+26.26pp
- 2026-07-01 [REPLACED]: `300456 赛微电子` (-32.56%) -> `688002 睿创微纳` (-6.40%) | delta=+26.16pp
- 2026-01-12 [REPLACED]: `603993 洛阳钼业` (+1.68%) -> `000960 锡业股份` (+27.32%) | delta=+25.64pp

### `SWAP_B_SUB_TO_82L2` (11 diffs in 2026: 3 better / 8 worse, avg delta -10.86pp)
- 2026-01-09 [REPLACED]: `688568 中科星图` (+32.17%) -> `688385 复旦微电` (-6.02%) | delta=-38.19pp
- 2026-07-01 [DROPPED]: `300456 赛微电子` (-32.56%) -> `CASH CASH` (+0.00%) | delta=+32.56pp
- 2026-07-10 [ADDED]: `CASH CASH` (+0.00%) -> `688249 晶合集成` (-31.72%) | delta=-31.72pp
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-01-13 [REPLACED]: `000426 兴业银锡` (+39.95%) -> `000960 锡业股份` (+23.13%) | delta=-16.82pp
- 2026-06-16 [DROPPED]: `688141 杰华特` (+16.73%) -> `CASH CASH` (+0.00%) | delta=-16.73pp
- 2026-06-10 [DROPPED]: `688777 中控技术` (+12.97%) -> `CASH CASH` (+0.00%) | delta=-12.97pp
- 2026-01-12 [REPLACED]: `603993 洛阳钼业` (+1.68%) -> `688385 复旦微电` (-9.10%) | delta=-10.78pp

### `SWAP_B2_SUB_TO_82L2_L1` (11 diffs in 2026: 3 better / 8 worse, avg delta -10.86pp)
- 2026-01-09 [REPLACED]: `688568 中科星图` (+32.17%) -> `688385 复旦微电` (-6.02%) | delta=-38.19pp
- 2026-07-01 [DROPPED]: `300456 赛微电子` (-32.56%) -> `CASH CASH` (+0.00%) | delta=+32.56pp
- 2026-07-10 [ADDED]: `CASH CASH` (+0.00%) -> `688249 晶合集成` (-31.72%) | delta=-31.72pp
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-01-13 [REPLACED]: `000426 兴业银锡` (+39.95%) -> `000960 锡业股份` (+23.13%) | delta=-16.82pp
- 2026-06-16 [DROPPED]: `688141 杰华特` (+16.73%) -> `CASH CASH` (+0.00%) | delta=-16.73pp
- 2026-06-10 [DROPPED]: `688777 中控技术` (+12.97%) -> `CASH CASH` (+0.00%) | delta=-12.97pp
- 2026-01-12 [REPLACED]: `603993 洛阳钼业` (+1.68%) -> `688385 复旦微电` (-9.10%) | delta=-10.78pp

### `SWAP_B_PURE_NOZSXQ` (12 diffs in 2026: 4 better / 8 worse, avg delta -9.64pp)
- 2026-01-09 [REPLACED]: `688568 中科星图` (+32.17%) -> `688385 复旦微电` (-6.02%) | delta=-38.19pp
- 2026-07-01 [DROPPED]: `300456 赛微电子` (-32.56%) -> `CASH CASH` (+0.00%) | delta=+32.56pp
- 2026-07-10 [ADDED]: `CASH CASH` (+0.00%) -> `688249 晶合集成` (-31.72%) | delta=-31.72pp
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-01-13 [REPLACED]: `000426 兴业银锡` (+39.95%) -> `000960 锡业股份` (+23.13%) | delta=-16.82pp
- 2026-06-16 [DROPPED]: `688141 杰华特` (+16.73%) -> `CASH CASH` (+0.00%) | delta=-16.73pp
- 2026-06-10 [DROPPED]: `688777 中控技术` (+12.97%) -> `CASH CASH` (+0.00%) | delta=-12.97pp
- 2026-01-12 [REPLACED]: `603993 洛阳钼业` (+1.68%) -> `688385 复旦微电` (-9.10%) | delta=-10.78pp

### `SWAP_C1_BOTH_82L2_82L2` (25 diffs in 2026: 10 better / 15 worse, avg delta -3.56pp)
- 2026-05-20 [REPLACED]: `688627 精智达` (-12.19%) -> `300408 三环集团` (+39.55%) | delta=+51.74pp
- 2026-07-01 [DROPPED]: `300456 赛微电子` (-32.56%) -> `CASH CASH` (+0.00%) | delta=+32.56pp
- 2026-01-09 [DROPPED]: `688568 中科星图` (+32.17%) -> `CASH CASH` (+0.00%) | delta=-32.17pp
- 2026-07-10 [ADDED]: `CASH CASH` (+0.00%) -> `688249 晶合集成` (-31.72%) | delta=-31.72pp
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-05-11 [ADDED]: `CASH CASH` (+0.00%) -> `601126 四方股份` (+28.08%) | delta=+28.08pp
- 2026-06-10 [REPLACED]: `688777 中控技术` (+12.97%) -> `300666 江丰电子` (+39.23%) | delta=+26.26pp
- 2026-01-12 [REPLACED]: `603993 洛阳钼业` (+1.68%) -> `000960 锡业股份` (+27.32%) | delta=+25.64pp

### `SWAP_C2_BOTH_32L1_82L2` (29 diffs in 2026: 9 better / 20 worse, avg delta -5.38pp)
- 2026-05-20 [REPLACED]: `688627 精智达` (-12.19%) -> `300408 三环集团` (+39.55%) | delta=+51.74pp
- 2026-10-21 [DROPPED]: `300953 震裕科技` (+35.12%) -> `CASH CASH` (+0.00%) | delta=-35.12pp
- 2026-07-01 [DROPPED]: `300456 赛微电子` (-32.56%) -> `CASH CASH` (+0.00%) | delta=+32.56pp
- 2026-01-09 [DROPPED]: `688568 中科星图` (+32.17%) -> `CASH CASH` (+0.00%) | delta=-32.17pp
- 2026-07-10 [ADDED]: `CASH CASH` (+0.00%) -> `688249 晶合集成` (-31.72%) | delta=-31.72pp
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-06-18 [ADDED]: `CASH CASH` (+0.00%) -> `688403 汇成股份` (+28.33%) | delta=+28.33pp
- 2026-10-29 [REPLACED]: `300604 长川科技` (-0.78%) -> `300408 三环集团` (-25.30%) | delta=-24.52pp

### `SWAP_C_PURE_NOZSXQ` (29 diffs in 2026: 9 better / 20 worse, avg delta -4.93pp)
- 2026-05-20 [REPLACED]: `688627 精智达` (-12.19%) -> `300408 三环集团` (+39.55%) | delta=+51.74pp
- 2026-10-21 [DROPPED]: `300953 震裕科技` (+35.12%) -> `CASH CASH` (+0.00%) | delta=-35.12pp
- 2026-07-01 [DROPPED]: `300456 赛微电子` (-32.56%) -> `CASH CASH` (+0.00%) | delta=+32.56pp
- 2026-01-09 [DROPPED]: `688568 中科星图` (+32.17%) -> `CASH CASH` (+0.00%) | delta=-32.17pp
- 2026-07-10 [ADDED]: `CASH CASH` (+0.00%) -> `688249 晶合集成` (-31.72%) | delta=-31.72pp
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-06-18 [ADDED]: `CASH CASH` (+0.00%) -> `688403 汇成股份` (+28.33%) | delta=+28.33pp
- 2026-10-29 [REPLACED]: `300604 长川科技` (-0.78%) -> `300408 三环集团` (-25.30%) | delta=-24.52pp

### `SWAP_D1_82L2_EX_T4_MISS2` (27 diffs in 2026: 13 better / 14 worse, avg delta -1.11pp)
- 2026-05-20 [REPLACED]: `688627 精智达` (-12.19%) -> `300408 三环集团` (+39.55%) | delta=+51.74pp
- 2026-07-01 [DROPPED]: `300456 赛微电子` (-32.56%) -> `CASH CASH` (+0.00%) | delta=+32.56pp
- 2026-01-09 [DROPPED]: `688568 中科星图` (+32.17%) -> `CASH CASH` (+0.00%) | delta=-32.17pp
- 2026-11-02 [REPLACED]: `301606 绿联科技` (+18.93%) -> `300450 先导智能` (-12.45%) | delta=-31.38pp
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-05-11 [ADDED]: `CASH CASH` (+0.00%) -> `601126 四方股份` (+28.08%) | delta=+28.08pp
- 2026-06-10 [REPLACED]: `688777 中控技术` (+12.97%) -> `300666 江丰电子` (+39.23%) | delta=+26.26pp
- 2026-01-12 [REPLACED]: `603993 洛阳钼业` (+1.68%) -> `000960 锡业股份` (+27.32%) | delta=+25.64pp

### `SWAP_D2_82L2_T12_ONLY` (28 diffs in 2026: 14 better / 14 worse, avg delta -3.08pp)
- 2026-01-09 [DROPPED]: `688568 中科星图` (+32.17%) -> `CASH CASH` (+0.00%) | delta=-32.17pp
- 2026-07-10 [ADDED]: `CASH CASH` (+0.00%) -> `688249 晶合集成` (-31.72%) | delta=-31.72pp
- 2026-11-02 [REPLACED]: `301606 绿联科技` (+18.93%) -> `300450 先导智能` (-12.45%) | delta=-31.38pp
- 2026-04-30 [REPLACED]: `300620 光库科技` (+13.22%) -> `688275 万润新能` (-16.20%) | delta=-29.42pp
- 2026-05-11 [ADDED]: `CASH CASH` (+0.00%) -> `601126 四方股份` (+28.08%) | delta=+28.08pp
- 2026-06-10 [REPLACED]: `688777 中控技术` (+12.97%) -> `300666 江丰电子` (+39.23%) | delta=+26.26pp
- 2026-07-01 [REPLACED]: `300456 赛微电子` (-32.56%) -> `688002 睿创微纳` (-6.40%) | delta=+26.16pp
- 2026-01-12 [REPLACED]: `603993 洛阳钼业` (+1.68%) -> `000960 锡业股份` (+27.32%) | delta=+25.64pp

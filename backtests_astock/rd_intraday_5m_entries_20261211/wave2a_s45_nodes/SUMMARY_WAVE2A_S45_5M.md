# Wave 2A: S4.5 Full-5Y Intraday 5m Buy-Node Audit (`09:35` / `10:40` / `13:45` + Gate 5 Multi-Watch)

- **Overall Verdict: `FAIL`** (Zero deployable 5m intraday weak-to-strong / reflow entry rules across S4.5 low-open and out-of-window legs under strict causal `bar[t+1].open` execution, unbuyable ZT skipping, and `80bps`/`120bps` friction.)
- **Core Mechanism**: In strong relay archetypes (`s_3to4`, `s_4to5`, `s_1to2`) that open weak (`open_ret < 3%`), genuine breakouts accelerate straight to limit-up inside a single 5m bar (`MISS_ZT` miss rate `22.4%..44.9%` on `s_3to4` N1/N2/N3), leaving the actually fillable `bar[t+1].open < zt_px` trades heavily adversely selected toward failed spikes (`WR 31.5%..45.8%`, `avg80% -1.57%..-4.30%`, `ALL_dew_80x 0.0259x..0.7086x`). Even `N3_TailStrong` (`0%` miss rate) loses (`WR 36.8%`, `avg80% -1.90%`, `0.6516x`).

---

## 1. Gate 0: Data Hygiene & 5m Bar Coverage Audit (Zero Silent Survivorship Bias)

- **Warehouse Hygiene (`all_strategies_5m_complete_pit.parquet`)**: `2,806,992` rows (`58,479` stock-days, `2021-01-04..2026-12-10`, all `48` bars/day; `hhmm_int = [935..1130, 1305..1500]`). Cross-checking `bar[0].open` vs `SFC.open` caught **`107` corrupted shifted stock-days** across the full file (`2021: 61, 2022: 44, 2023: 2`, `0` in `2024-2026`), of which **`78` overlapped candidate codes** (`abs(bar0_open - sfc.open)/sfc.open > 2%`) and were hard-rejected.
- **20cm `p20` Survivorship Catch (`L6_20cm_L4`)**: In `26 OOS`, unbiased `MAIN_5M` fills (`n=206`) scored `WR=30.6%`, `avg=-2.60%`, whereas `intraday_5m_20cm_full.parquet`-only fills (`n=132`) scored `WR=54.5%`, `avg=+1.50%`. Never mix `p20` subset bars into unscreened 5Y claims.

| Leg ID | Description | `N_tot` | `MAIN_5M` Hit | `ALL_5M` Hit | `21-23 IS` | `24-25 VAL` | `26 OOS` | Gate 0 Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `L1_s3to4_low_sc90` | `s_3to4 sc45>=90 & open<3%` (`-10%..+3%` + TF) | 212 | 212 (100.0%) | 100.0% | 81 (100%) | 70 (100%) | 61 (100%) | **`GATE0_PASS`** |
| `L1b_s3to4_low_sc84_89` | `s_3to4 sc45 in [84,90) & open<3%` | 116 | 115 (99.1%) | 99.1% | 47 (100%) | 51 (100%) | 18 (94.4%) | **`GATE0_PASS`** |
| `L1c_s3to4_miss1030` | `s_3to4 sc45>=90` `[3%,9.2%]` missed 10:30 `+6.5%` | 68 | 68 (100.0%) | 100.0% | 27 (100%) | 25 (100%) | 16 (100%) | **`GATE0_PASS`** |
| `L2a_shigh_op2neg_sc80` | `s_high base>=80 & op2 in [-6.5%,0%)` | 29 | 21 (72.4%) | 100.0% (`+sub2`) | 14 (71.4%) | 10 (60.0%) | 5 (100%) | **`PASS_WITH_SUB2`** |
| `L2b_shigh_op2neg_untrig` | `s_high op2<0` orig `1.015` untrig | 7 | 2 (28.6%) | 100.0% (`+sub2`) | 5 (40.0%) | 2 (0.0%) | 0 | **`PASS_WITH_SUB2`** |
| `L2c_shigh_outband` | `s_high base>=80 & op2<-6.5% or >4.5%` | 3 | 0 (0.0%) | 100.0% (`+sub2`) | 3 (0.0%) | 0 | 0 | **`PASS_WITH_SUB2`** |
| `L3_s4to5_out_sc114` | `s_4to5 sc45>=114` outside `[2%,7.5%]` | 72 | 39 (54.2%) | 54.2% | 30 (70.0%) | 28 (35.7%) | 14 (57.1%) | **`GATE0_PARTIAL_FAIL`** |
| `L4_s2to3_out_sc80` | `s_2to3 sc>=80` outside `[-6.5%,2.5%]` | 98 | 3 (3.1%) | 3.1% | 43 (0.0%) | 40 (0.0%) | 15 (20.0%) | **`GATE0_FAIL` (hist 0%)** |
| `L5a_s1to2_lowopen_all` | `s_1to2 purifier_ok & sp>=45 & open<2.2%` | 3,455 | 765 (22.1%) | 22.1% | 1,305 (53.9%) | 1,444 (0.2%) | 706 (8.2%) | **`GATE0_PARTIAL_FAIL`** |
| `L5b_s1to2_lowopen_sc270` | `s_1to2 sc>=270 & open<2.2%` | 237 | 56 (23.6%) | 23.6% | 83 (59.0%) | 87 (2.3%) | 67 (7.5%) | **`GATE0_PARTIAL_FAIL`** |
| `L6_20cm_L4_hiopen_sc70` | `20cm L4 v11_sc>=70 & open>-3%` | 4,120 | 1,043 (25.3%) | 27.6% (`+p20`) | 1,622 (59.2%) | 1,747 (0.0%) | 751 (10.9%) | **`GATE0_PARTIAL_FAIL`** |
| `L7a_20cm_L1_hiopen_sc70` | `20cm L1 old_sc>=70 & open>-3%` | 84 | 6 (7.1%) | 17.9% (`+p20`) | 1 (0.0%) | 32 (0.0%) | 51 (11.8%) | **`GATE0_PARTIAL_FAIL`** |

---

## 2. Per-Leg 8-Node Performance (Gate 0 Clean Legs, `X1_T1Close` Primary)

### 2A. `L1_s3to4_low_sc90` (`s_3to4 sc45>=90 & open<3%`, `A1..A4` clean: `208/208 = 100%` 5m)
All 8 intraday nodes lose money across the full 5-year sample (`0.0259x..0.7086x` at `80bps`), across `21-23 IS`, `24-25 VAL`, `21-24`, and `26 OOS` (except `N3_PM_VolTurn` `n=6` in `26 OOS` barely `1.0439x` after losing in `IS 0.80x` and `VAL 0.71x`; `N2_BreakAMHigh` / `N3_TailStrong` barely `1.02x/1.06x` in `25` only):

| Node Rule | Fills | MissZT% | WR% | Avg80% | BL<-7% | `DEW 80x` | `DEW 120x` | `noTop5C` | `1Slot 80x` | `MDD80%` | `HS300 NetEx` | `stripTop1` | `21-23 IS` | `24-25 VAL` | `26 OOS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `N1_RedVWAP` | 88 | 10.2% | 34.1% | -3.86% | 40.9% | 0.0259 | 0.0184 | 0.0248 | 0.0479 | -95.28% | -0.7229 | 0.0402 | 0.1529 | 0.2777 | 0.6095 |
| `N1_Push3_VWAP` | 54 | 26.0% | 31.5% | -4.30% | 44.4% | 0.0628 | 0.0507 | 0.0339 | 0.0776 | -92.68% | -0.6932 | 0.0670 | 0.1839 | 0.4177 | 0.8175 |
| `N1_Halfway6` | 38 | 22.4% | 39.5% | -3.36% | 34.2% | 0.2225 | 0.1908 | 0.1315 | 0.2884 | -71.19% | -0.4824 | 0.2554 | 0.6040 | 0.5396 | 0.6826 |
| `N2_BreakAMHigh` | 10 | 23.1% | 60.0% | -2.93% | 30.0% | 0.7086 | 0.6806 | 0.5811 | 0.7086 | -35.00% | -0.0622 | 0.6398 | 0.9283 | 0.8483 | 0.8999 |
| `N2_VWAP_Reclaim` | 27 | 44.9% | 44.4% | -1.92% | 25.9% | 0.5409 | 0.4850 | 0.3249 | 0.5260 | -55.26% | -0.2448 | 0.4612 | 0.7821 | 0.7458 | 0.9273 |
| `N3_PM_BreakHigh` | 25 | 10.7% | 40.0% | -4.11% | 40.0% | 0.2901 | 0.2633 | 0.1837 | 0.2619 | -78.01% | -0.5090 | 0.2289 | 0.6318 | 0.5690 | 0.8072 |
| `N3_PM_VolTurn` | 24 | 44.2% | 45.8% | -1.57% | 41.7% | 0.5893 | 0.5370 | 0.3615 | 0.5191 | -58.53% | -0.2517 | 0.4538 | 0.7967 | 0.7086 | 1.0439 |
| `N3_TailStrong` | 19 | 0.0% | 36.8% | -1.90% | 31.6% | 0.6516 | 0.6034 | 0.4346 | 0.6516 | -43.90% | -0.1192 | 0.5844 | 0.8633 | 0.9691 | 0.7788 |

- Sub-bands inside `L1_s3to4_low_sc90` (`X1`): `open < 0%` (`n=114`, `WR=36.0%`, `avg=-3.62%`), `open in [0%, 3%)` (`n=171`, `WR=39.2%`, `avg=-3.19%`), `sc45 >= 98` (`n=116`, `WR=42.2%`, `avg=-2.20%`), `sc45 >= 102` (`n=81`, `WR=45.7%`, `avg=-1.59%`).
- `L1b_s3to4_low_sc84_89` (`113` 5m stocks): every `X1` node also loses (`0.0696x..0.6980x`); only tiny `N3_PM_BreakHigh + X2` (`n=13`) reached `1.18x` via `21-23` only (`VAL 0.996x`, `26OOS 0.935x`).

### 2B. Other Gate-0-Clean & Partial-Gate-0 Legs
- **`L1c_s3to4_miss1030`** (`66/66 = 100%` 5m, `A1..A4` clean): Already opened `[+3%, +9.2%]` and missed `+6.5%` by `10:30`. Huge ZT miss rate (`62.5%..88.9%`), leaving tiny standalone niches:
  - `N1_Halfway6 + X1_T1Close`: `n=13`, `miss=65.8%`, `WR=61.5%`, `avg80%=+3.31%`, `DEW 80x=1.3568x` (`120bps 1.2925x`), `21-23 IS=0.9259x`, `24-25 VAL=1.0638x`, `26 OOS=1.3775x` (`21-24=0.9970x`, `25=0.9879x`). Effectively softens `s_3to4` `+6.5%` trigger to `+6.0% + VWAP`.
  - `N2_VWAP_Reclaim + X3_Asym_T1OpenCut_T2C`: `n=7`, `miss=80.6%`, `WR=57.1%`, `avg80%=+2.39%`, `DEW 80x=1.1407x`, `IS=1.0030x`, `VAL=1.1303x`, `26 OOS=1.0062x` (`21-24=0.9082x`, `25=1.2482x`).
- **`L2a_shigh_op2neg_SUB2_100`** (`27/27 = 100%` w/ `sub2`, `op2 in [-6.5%, 0%)`): Only tiny `n=4` cells (`N1_Push3_VWAP + X2`: `1.2995x`, `IS=1.09x, VAL=1.19x, 26OOS n=0`; `N2_BreakAMHigh + X1`: `1.1262x`, `IS=1.09x, VAL n=0, 26OOS n=1 1.0363x`). **`L2b_shigh_untrig` (`6` stocks) and `L2c_shigh_outband` (`1` stock) produced `0` fills across all 8 rules.**
- **`L3_s4to5_out_sc114`** (`54.2%` Gate 0): Small sample (`n=2..15`); `X1` loses across `N1/N2/N3` (`0.3863x..0.9178x`, except `N3_TailStrong` `n=2` `1.1346x`), `N3_PM_BreakHigh + X2` (`n=6`, `1.5337x`) relies on `IS/VAL` and loses in `26 OOS` (`n=1`, `0.9623x`).
- **`L5a/L5b_s1to2_lowopen`** (`22.1%` / `23.6%`, `24-25 VAL=0.2%`): Every single node loses catastrophically in `21-23 IS` (`L5a`: `0.0020x..0.3071x`, `WR 8.3%..26.5%`, `n=46..298`; `L5b sc>=270`: `0.4020x..0.9608x`).
- **`L6_20cm_L4_hiopen_sc70`** (`25.3% MAIN`, `24-25 VAL=0%`): `21-23 IS` collapses on all 8 nodes (`0.0005x..0.2852x` across `n=61..405`); apparent `26 OOS` gain on `N1` (`+p20`) is `p20` subset selection bias (`MAIN_5M` `26 OOS` `WR=30.6%`, `avg=-2.60%`). **`L7a/L7b L1` (`7.1%/14.9% MAIN`)**: `L7a` (`sc>=70`) loses on every node (`0.86x..0.99x`).

---

## 3. Paired Exit Mirror Deltas (Fixed Entry Comparison)

| Leg | Paired N | `X1_T1Close` | `X2 - X1` (ALL) | `X3 - X1` (ALL) | `X2 - X1` (`T0=ZT`) | `X2 - X1` (`T0!=ZT`) |
|---|---:|---:|---:|---:|---:|---:|
| `L1_s3to4_low_sc90` | 285 | -3.36% | **-0.60pp** (pos 29.5%) | -0.49pp (pos 49.5%) | +1.26pp (`n=105`) | **-1.69pp** (`n=180`) |
| `L1b_s3to4_low_sc84_89` | 150 | -4.74% | +1.67pp (pos 32.0%) | -0.21pp (pos 48.7%) | +6.61pp (`n=45`) | -0.44pp (`n=105`) |
| `L1c_s3to4_miss1030` | 49 | +1.50% | **-1.23pp** (pos 24.5%) | -1.61pp (pos 36.7%) | -0.72pp (`n=28`) | -1.92pp (`n=21`) |
| `L2a_shigh_op2neg_SUB2_100` | 29 | +1.15% | **-0.84pp** (pos 24.1%) | -1.09pp (pos 41.4%) | +13.56pp (`n=4`) | **-3.15pp** (`n=25`) |
| `L6_20cm_L4_PARTIAL_P20` | 2,029 | -1.37% | **-0.93pp** (pos 34.1%) | -1.08pp (pos 44.4%) | -0.15pp (`n=236`) | -1.04pp (`n=1,793`) |

- **Takeaway**: When an intraday chase **fails to seal ZT at `T0` close** (`T0 != ZT`, 63%-88% of fills), `X2`'s morning cut (`n1_open < +0.5%` at `T+1` open) consistently **underperforms holding to `T+1` close (`X1`) by `-0.44pp` to `-3.15pp`**, realizing panic gap-downs before intraday rebounds.

---

## 4. Gate 5: Multi-Stock Concurrent First-Hit-Wins Simulation vs S4.5 Narrow (`List1_5 + CB_thresh5_preW1`)

| Scenario | Empty-Day Only | `M2 N` (`in`) | `M2 80x` | `M2 120x` | `M2 MDD%` | `M2 stCasc` | `M2 stTop1` | `M3 N` (`in`) | `M3 80x` | `M3 120x` | `M3 MDD%` | `M3 stCasc` | `26OOS 80x` | `26OOS 120x` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `00_List1_Narrow_BASE` | — | 191 (0) | **25,294.93x** | **11,691.78x** | -33.60% | 25,294.93x | 25,294.93x | 135 (0) | **121,352.46x** | **70,333.20x** | -21.42% | 121,352.46x | **474.67x** | **347.76x** |
| `G5_Niche_SHigh_Op2Neg` | Yes | 191 (0) | 25,294.93x | 11,691.78x | -33.60% | 25,294.93x | 25,294.93x | 135 (1) | 108,775.29x | 63,043.75x | -21.42% | 108,775.29x | 474.67x | 347.76x |
| `G5_Niche_Miss1030_PostUntrig` | No | 191 (0) | 25,294.93x | 11,691.78x | -33.60% | 25,294.93x | 25,294.93x | 135 (0) | 121,352.46x | 70,333.20x | -21.42% | 121,352.46x | 474.67x | 347.76x |
| `G5_Niche_Miss1030_Halfway6` | No | 193 (2) | 23,615.58x | 10,827.70x | -33.60% | 23,615.58x | 21,320.17x | 135 (0) | 121,352.46x | 70,333.20x | -21.42% | 121,352.46x | 474.67x | 347.76x |
| `G5_S34Low_Node2_3_Multi` | Yes | 203 (14) | 5,952.23x | 2,621.02x | -39.25% | 7,608.25x | 5,021.94x | 138 (5) | 47,411.59x | 27,147.64x | -28.00% | 53,064.45x | 215.08x | 155.68x |
| `G5_S34Low_Node1_Weak2Strong` | Yes | 207 (19) | 3,941.44x | 1,707.76x | -40.04% | 5,317.82x | 3,325.42x | 140 (6) | 63,697.31x | 36,179.22x | -26.55% | 71,291.91x | 283.67x | 203.67x |
| `G5_AllGate0Pass_Node2_3_Watch` | Yes | 200 (10) | 7,224.28x | 3,219.95x | -39.25% | 9,234.20x | 6,095.17x | 138 (5) | 47,943.50x | 27,452.21x | -28.00% | 53,659.78x | 217.49x | 157.42x |
| `G5_AllGate0Pass_Full8Nodes` | Yes | 211 (25) | 2,076.33x | 885.21x | -48.77% | 2,801.39x | 1,751.81x | 140 (8) | 41,653.07x | 23,658.39x | -26.55% | 46,619.35x | 230.63x | 165.59x |

- **Trade Diffs on Closest Niches**: `G5_Niche_SHigh_Op2Neg` buys `2025-07-21 600822 上海物贸 (-7.53%)` and locks out `2025-07-22 300723 一品红 (+3.17%)`, cutting `M3` `-10.4%`. `G5_Niche_Miss1030_Halfway6` adds `2022-07-26 002077 大港股份 (-15.71%)` + `2024-11-15 603366 日出东方 (+10.77%)`, cutting `M2` `-6.6%`. Every empty-day `s_3to4` low-open watch basket destroys `47%..92%` of compounding NAV and deepens `MDD` by `5..15pp`.

---

## 5. Deliverables
- `sim-portfolio/backtests_astock/rd_intraday_5m_entries_20261211/wave2a_s45_nodes/_w2a5m_common.py`
- `sim-portfolio/backtests_astock/rd_intraday_5m_entries_20261211/wave2a_s45_nodes/_w2a5m_abn.py`
- `sim-portfolio/backtests_astock/rd_intraday_5m_entries_20261211/wave2a_s45_nodes/step1_gate0_and_pools.py` -> `gate0_coverage_audit.csv`, `pools_cache.pkl`
- `sim-portfolio/backtests_astock/rd_intraday_5m_entries_20261211/wave2a_s45_nodes/step2_per_leg_node_audit.py` -> `step2_per_leg_node_metrics.csv`, `step2_results.pkl`
- `sim-portfolio/backtests_astock/rd_intraday_5m_entries_20261211/wave2a_s45_nodes/step3_gate5_multiwatch_and_report.py` -> `gate5_multiwatch_results.csv`, `wave2a_s45_5m_metrics.json`
- `sim-portfolio/backtests_astock/rd_intraday_5m_entries_20261211/wave2a_s45_nodes/SUMMARY_WAVE2A_S45_5M.md`

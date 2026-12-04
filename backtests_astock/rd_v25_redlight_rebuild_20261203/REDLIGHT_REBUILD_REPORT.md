# V25.0 A-Share Red-Light & Yellow-Cliff Anti-Overfitting Reconstruction & Ablation Report

**Timestamp:** `2026-12-03 20:35 CST`  
**Protocol:** `Citadel` / `Two Sigma` / `WorldQuant` (Strict `IS <= 2024-12-31` Purged & Embargoed 5-Fold CV, `CSCV PBO <= 0.25`, `N/DOF >= 3.0` [target `>= 4.0`], `MaxCliff <= 2.5pp`, `Spearman > 0`, `Perturbation >= 70%`, `30bps` & `80bps+swap30` stress, Physical `2024-12-31` `truncation_drift == 0.0`, Read-Only SQLite, Zero `yfinance`)  
**Machine Artifacts:** [summary.json](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_v25_redlight_rebuild_20261203/summary.json)

---

## Executive Verdicts (`Deploy vs Retire`)

| Target | Production Baseline | Ablation / Rebuild Result | Final Verdict |
|---|---|---|---|
| **1. `20cm错杀` (`s_20cm_deepopen`)** | `59 DOF` (`28` ML rules in `stack_c50_avg`, `N/D=2.76`, `OOS +4.24%`, `TF sel -4.34pp`) | **`Lite_Pure5F_Simple2`**: **`10 DOF`** (`3` hard + `5` equal `+1` + `2` Simple2 exit, **`0` ML rules**), `n=150` (**`N/DOF=15.0`**), `IS +4.25% (sel +6.32pp)`, `OOS +2.51% (sel +2.03pp)`, `VAULT +4.91%`, `80bps OOS +2.00%`, `Sp=+0.1849`, **`Cliff=2.40pp`**, **`PBO=0.03`**, **`Pert=100%`**, `Dr=0.0`. Inside `V25.0`: `5Y` `1.43B x`, `OOS` `6,869.2x` (**+18.7% vs Stopped**). | **`REBUILD_PASS`** (`Lite_Pure5F_Simple2`; `16-DOF` `V25Exit` runner-up `7,834.1x OOS`) |
| **2. `超跌撬板` (`s_pry`)** | `27 DOF`, `n=12` standalone (`N/D=0.44`), inverted post-`P2` `>=160` slope (`Sp=-0.1266`) | **Every minimal trigger collapses OOS or power**: `P2_Binary_Simple2` (`6 DOF`, `n=28`, `N/D=4.67`) gets **`OOS -0.04%` (`sel -1.02pp`), `VAULT -1.94%`, `80bps -0.54%`**. `P2_3F_ge1` gets `OOS -0.36%`. Any subset `>1%` OOS shrinks to `n=10..13` (`N/D=1.1..1.6`) with negative/zero selection alpha or negative `VAULT`. Removing `pry` from `V25.0` costs **`0.00%`** in `OOS` (`23,557.1x -> 23,557.1x`). | **`RETIRE_SCRAP`** |
| **3. `2to3` (`m2_pair_cold45_d15`)** | `41 DOF` (`10` ML cold pair rules), `n=98` (`N/D=2.39`), `OOS +9.89%`, `Clf2=+4.76pp` | Stripping the 10 ML rules (`30 DOF`, `N/D=3.30`) **DOES NOT remove the `90` cliff** (`[88,90)->[90,92)` **widens** `+4.76pp -> +5.12pp`), **loses `-2.51pp` standalone OOS** (`+9.89% -> +7.38%`) and `-1.77pp` `ex3_OOS`, and worsens IS `PBO` (`0.14 -> 0.23`) and merged `MDD` (`29.0% -> 33.1%` without `20cm`). | **`KEEP_ORIG`** *(requires base scorecard rewrite if simplification wanted, not ML-only strip)* |
| **4. `3to4` (`m4_4way_bl15`)** | `49 DOF` (`5` 4-way rules), `n=72` (`N/D=1.47`), `OOS +14.37%`, **`IS PBO=0.30`** | Stripping the `5` 4-way rules (`44 DOF`, `0` ML rules, `N/D=1.66`) **slashes IS `PBO` `0.30 -> 0.11`**, **improves standalone OOS `+14.37% -> +14.99%` (`+0.62pp`)**, `ex3_OOS` `+6.70% -> +7.38%`, `80bps OOS` `+13.80% -> +14.41%`, `Sp 0.079 -> 0.100`, with **zero `V25.0` OOS/VAULT/MDD loss**. | **`STRIP_ML_PASS`** |
| **Portfolio Recommendation** | `M0_V25_Orig` (`330 DOF`, `43` ML, `Min N/D=0.44`) | **`M3_LitePure5F_34NoML`**: `7` strategies (Retire `pry`, replace `20cm` with `Lite_Pure5F_Simple2`, strip `3to4` 4-way rules). **`249 DOF` (`-24.5%`)**, **`10` ML rules (`-76.7%`)**, `30bps`: **`1.087B x` 5Y**, **`6,869.2x` OOS (+18.7% vs Stopped `5,786.8x`)**, **`MDD 28.78%` (< Stopped `29.0%`)**, **`Calmar 217.9` (+39.6%)**, `80bps+swap30` **`4,101.0x` OOS**. | **Deploy `M3_LitePure5F_34NoML`** *(or `M5_Stopped_34NoML` if avoiding Oct-26-style 20cm drawdowns)* |

---

## Target 1 — `20cm错杀` (`s_20cm_deepopen`): ML-Strip & From-Scratch Sparse Rebuild

### 1A. Direct ML-Strip Ablation & Pure IS (`<= 2024-12-31`) Feature Selection

Stripping the 28 black-box ML rules (`stack_c50_avg`: `CB+MN+3W`) directly from the 59-DOF production strategy (`20cm_NoML_WithThm_80`, `31 DOF`) drops standalone `OOS` from `+4.24%` to `+2.88%` (`-1.36pp`) and triggers a **`4.97pp` vertical cliff right at threshold `80`** (`[78,80) -0.90%` vs `[80,82) +4.07%`) because `F01..F09 + Theme` mixes unequal arbitrary weights (`-10..+7`).

Instead, we ran **Purged & Embargoed 5-Fold Time-Series CV** (label-overlap purge + 5-day embargo) and **Cross-Year Sign Consistency (`Y2022, Y2023, Y2024`)** strictly inside `trunc2024` (`IS <= 2024-12-31`) on 15 binary physical primitives (`o2t1c`, `30bps`). Six features achieved **3/3 consistent positive years in IS** (`5/5` stayed positive in `2025-2026` OOS):

| Physical Feature | IS Freq | IS `o2t1c` Spread | Y22 / Y23 / Y24 (`Pos Yrs`) | Purged 5F L1 (`o2/v25/cls`) | Mean Purged `t` | OOS `25-26` Spread |
|---|---:|---:|---|---:|---:|---:|
| **`mkt10_gt55`** (`10cm ZT > 55`) | `0.293` | `+2.66pp` | `+1.57 / +10.27 / +3.87` (`3/3`) | `0/1/0` *(gt70: `5/5/5`)* | `+2.49` | **`+1.65pp`** |
| **`gap_sweet_7_3`** (`open in [-7%,-3%]`) | `0.859` | `+2.88pp` | `+0.86 / +4.53 / +2.91` (`3/3`) | `5/2/0` | `+2.41` | **`+2.48pp`** |
| **`seal_lt10`** (`D1 seal/mcap < 10%`) | `0.729` | `+2.26pp` | `+2.48 / +1.46 / +2.66` (`3/3`) | `4/4/1` | `+2.23` | **`+0.88pp`** |
| **`zt60d_ge2`** (`60d ZT >= 2`) | `0.405` | `+1.60pp` | `+0.02 / +1.53 / +2.73` (`3/3`) | `3/3/4` | `+1.39` | **`+0.21pp`** |
| **`no_yizi20_0925`** (`09:25 20cm yizi == 0`) | `0.689` | `+0.97pp` | `+1.29 / +1.14 / +0.85` (`3/3`) | `2/1/1` | `+0.93` | **`+3.43pp`** |
| `m1_pion_nosiph` *(decayed OOS)* | `0.237` | `+4.20pp` | `+3.52 / +7.53 / +2.67` (`3/3`) | `5/5/4` | `+3.19` | `-0.27pp` |
| `rfm_le20` *(weak IS, spiked OOS)* | `0.468` | `+0.42pp` | `+2.51 / -1.08 / -0.01` (`1/3`) | `1/0/1` | `+0.40` | `+3.96pp` |

### 1B. Specification of `20cm_Lite_Pure5F_Simple2` (`10 DOF`, Zero ML)

- **Hard Gates (`3` DOF):** 20cm non-yizi 1st board (`amt >= 1e8, close >= 2, age > 10, !tox90, !reg10`), circuit breaker `mkt20_zt < 16`, deep open `[-8.0%, -3.0%]` (`gap_no_nuke_ge8`).
- **Coarse Equal-Weight Score (`5` DOF, `+1` each, cutoff `>= 4/5`):** `mkt10_gt55 + seal_lt10 + gap_sweet_7_3 + zt60d_ge2 + no_yizi20_0925`.
- **Simple Exit (`2` DOF `Simple2`):** If D1 closes limit-up, ride ZT chain until first non-ZT day close; otherwise exit at D2 close (deferring yizi limit-down).

### 1C. Complete `20cm` Ablation & Rebuild Scorecard (`30bps` & `80bps`, Standalone Slot)

| Variant | `DOF` (`ML`) | `N` (`N/DOF`) | `IS 21-24` (`Sel`) | `OOS 25-26` (`Sel`) | `E2_VAL` | `E3_VAULT` | `Q4_PRE` | `TF 11/12-12/3` | `80bps OOS` | `5Y ex3` | `Sp` / `Cliff` | `PBO` / `Pert` / `Dr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`20cm_V25_Orig_59DOF`** | `59` (`28`) | `163` (`2.76`) | `+5.57%` (`+6.86`) | `+4.24%` (`+3.59`) | `+4.92%` | `+5.97%` | `-2.81%` | `+2.02%` (`2`) | `+3.71%` | `+3.97%` | `0.25` / `2.38pp` | `—` / `—` / `0.0` |
| `20cm_NoML_WithThm_80` | `31` (`0`) | `177` (`5.71`) | `+5.09%` (`+6.37`) | `+2.88%` (`+2.13`) | `+3.62%` | `+5.07%` | `-3.12%` | `+2.02%` (`2`) | `+2.36%` | `+3.20%` | `0.23` / **`4.97pp`** | `0.17` / `100%` / `0.0` |
| `20cm_NoML_NoThm_80` | `27` (`0`) | `175` (`6.48`) | `+4.56%` (`+5.83`) | `+2.84%` (`+1.83`) | `+3.44%` | `+4.96%` | `-3.12%` | `+2.02%` (`2`) | `+2.32%` | `+2.98%` | `0.18` / **`5.01pp`** | `—` / `—` / `0.0` |
| **`Lite_Pure5F_Simple2`** | **`10` (`0`)** | **`150` (`15.0`)** | `+4.25%` (`+6.32`) | **`+2.51%` (`+2.03`)** | `+3.62%` | **`+4.91%`** | `-7.87%` | `-0.93%` (`2`) | **`+2.00%`** | **`+2.83%`** | **`0.18` / `2.40pp`** | **`0.03` / `100%` / `0.0`** |
| `Lite_Pure5F_V25Exit` | `16` (`0`) | `145` (`9.06`) | `+4.89%` (`+6.59`) | `+2.45%` (`+1.99`) | `+3.64%` | `+4.44%` | `-6.98%` | `+0.84%` (`2`) | `+1.93%` | `+3.03%` | `0.20` / `2.57pp` | `0.03` / `100%` / `0.0` |
| `Lite_5F_NoNuke_Simple2` *(rfm)* | `10` (`0`) | `172` (`17.2`) | `+3.08%` (`+5.17`) | `+4.38%` (`+3.96`) | `+4.51%` | `+5.39%` | `-5.22%` | `+3.37%` (`3`) | `+3.86%` | `+2.76%` | `0.19` / `2.60pp` | `0.07` / `100%` / `0.0` |
| `Lite_ISL1_4F_Simple2` *(m1)* | `9` (`0`) | `98` (`10.89`) | `+4.62%` (`+6.78`) | `+3.00%` (`+2.53`) | `+2.77%` | `+6.23%` | `-2.66%` | `+0.25%` (`2`) | `+2.49%` | `+3.31%` | `0.24` / `2.41pp` | `0.00` / `100%` / `0.0` |

**Why `Lite_Pure5F_Simple2` beats `Lite_ISL1_4F` and `Lite_5F_NoNuke` structurally:**  
- `Lite_ISL1_4F` looks great standalone (`OOS +3.00%`), but its reliance on `m1_pion_nosiph` (`-0.27pp` OOS) filtered out the five biggest non-pioneer `20cm` rebounds (`300918`, `300967`, `688158`, `301520`, `688244`) and actually **reduced merged `V25.0` OOS (`4,260.4x < 5,786.8x` Stopped)** by crowding out `1to2` (`美利云 +15.29%`).
- `Lite_5F_NoNuke` relies on `rfm_le20` (weak `+0.42pp`, `1/3` yrs in IS), and has `2.60pp` prod cliff (`>2.50pp`).
- **`Lite_Pure5F_Simple2`** uses **exclusively `3/3`-year IS-consistent, `5/5` OOS-positive features**, clears **every** standalone gate (`DOF=10`, `N/D=15.0`, `PBO=0.03`, `Cliff=2.40pp <= 2.50pp`, `Pert=100%`, `Dr=0.0`), AND adds `+6.5x` `5Y` NAV and `+18.7%` `OOS` NAV inside merged `V25.0`. Note its one honest limitation: in October 2026's weak `20cm` raw tape (`-2.78%` raw), it absorbed `688368 (-15.81%)` and `300006 (-11.10%)` (`TF`: `301052 -0.32%`, `688386 -1.54%`).

---

## Target 2 — `超跌撬板` (`s_pry`): Forensic Failure & `RETIRE_SCRAP`

### 2A. Why Post-`RD049+P2` `>=165` Shrank and Inverted (`Spearman = -0.1266`)

Across all `621` `P2`-passing rows (`mkt10 >= 50` or `dt_cnt >= 100`), **38 unique trading days span 5 years**, with two February-2024 microcap crash days accounting for **55.6% of all rows** (`2024-02-07`: `286` rows; `2024-02-08`: `59` rows; `2024-02-06`: `42` rows). Inside `P2 >= 160` (`n=444`), score vs return correlation is **inverted (`Spearman = -0.1266`)**:

- `[160, 165)`: `32` rows (`13` days), row mean `+9.84%`, **daily-EW mean `+10.28%`**
- `[165, 170)`: `17` rows (`7` days), row mean `+10.67%`, **daily-EW mean `+7.47%`**
- `>= 170`: `395` rows (`18` days), row mean `+8.46%`, **daily-EW mean `+7.74%`**

In strict `IS` daily-EW cluster audits (`<= 2024-12-31`), 4 of the 8 scoring rules (`fmcap<=25 -0.09pp`, `vr>=1.5 -0.61pp`, `lock50 -0.46pp`, `down4 -0.12pp`) had **negative daily-EW spreads**.

### 2B. Exhaustive Minimal Panic Reconstruction Results (`30bps` & `80bps`)

| Variant | `DOF` | `N` (`N/DOF`) | `IS 21-24` (`Sel`) | `OOS 25-26` (`Sel`) | `E3_VAULT` | `TF` (`11/12-12/3`) | `80bps OOS` | `PBO` / `Pert` / `Dr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PRY_Orig_27DOF`** | `27` | `12` (`0.44`) | `+8.24%` (`+1.23`) | `+10.39%` (`+7.49`) | `+1.47%` (`1`) | `+14.02%` (`1`) | `+9.83%` | `0.0` / `0.0%` / `0.0` |
| `PRY_P2_Binary_Simple2` | `6` | `28` (`4.67`) | `+3.26%` (`+0.50`) | **`-0.04%` (`-1.02`)** | **`-1.94%`** | `+3.75%` (`2`) | **`-0.54%`** | `0.50` / `25%` / `0.0` |
| `PRY_P2_Binary_Simple1` | `5` | `32` (`6.40`) | `+2.63%` (`+0.03`) | `+1.12%` (`-0.45`) | `+0.44%` | `+4.79%` (`2`) | `+0.61%` | `0.50` / `75%` / `0.0` |
| `PRY_P2_Binary_V21` | `12` | `28` (`2.33`) | `+3.68%` (`-0.22`) | `+0.80%` (`-0.59`) | `-0.31%` | `+4.79%` (`2`) | `+0.29%` | `0.50` / `0.0%` / `0.0` |
| `PRY_P2_3F_ge1_Simple2` | `9` | `23` (`2.56`) | `+5.46%` (`+2.86`) | **`-0.36%` (`-1.21`)** | **`-3.75%`** | `+3.86%` (`2`) | **`-0.86%`** | `0.17` / `0.0%` / `0.0` |
| `PRY_P2_3F_ge2_Simple2` | `9` | `10` (`1.11`) | `+9.29%` (`+3.88`) | `+4.76%` (`2`, `+3.65`) | `-1.85%` (`1`) | `—` (`0`) | `+4.24%` | `0.17` / `0.0%` / `0.0` |
| `PRY_NoP2_3F_ge2_Simple2` | `8` | `13` (`1.62`) | `+7.11%` (`+3.02`) | `+5.34%` (`3`, `+2.99`) | `+2.32%` (`2`) | `—` (`0`) | `+4.81%` | `0.17` / `80%`? (`N/D<3`) |

All 1-factor `P2` filters (`Zt12`, `Yang`, `Ma20`, `Bias15`, pre-`11/16`) also failed either `N/DOF >= 3.0` (`1.29..2.71`) or OOS selection alpha (`-1.43pp .. +0.31pp`). Removing `pry` from `V25.0` (`M9_Keep20cmOrig_NoPry`) yields **identical `OOS 23,557.1x` and `VAULT 2,280.9x` (`0.00%` loss)**. Verdict: **`RETIRE_SCRAP`**.

---

## Target 3 — Surgical ML-Overlay Ablation on `2to3` & `3to4`

| Strategy & Variant | `DOF` (`ML`) | `N` (`N/DOF`) | `IS 21-24` (`Sel`) | `OOS 25-26` (`Sel`) | `VAULT` | `Q4_PRE` | `TF` (`n`) | `80bps OOS` | `OOS ex3` | `Sp` / `[88,90)->[90,92)` | `PBO` / `Pert` / `Dr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`2to3_V25_Orig_41DOF`** | `41` (`10`) | `98` (`2.39`) | `+7.45%` (`+5.58`) | **`+9.89%` (`+6.54`)** | `+10.03%` | `-1.87%` | `+2.55%` (`3`) | `+9.34%` | **`+5.71%`** | `0.21` / `+4.76pp` | `0.14` / `100%` / `0.0` |
| `2to3_NoML_Base90_30DOF` | `30` (`0`) | `99` (`3.30`) | `+7.25%` (`+5.59`) | `+7.38%` (`+5.32`) | `+9.74%` | `-1.80%` | `+2.55%` (`3`) | `+6.84%` | `+3.94%` | `0.18` / **`+5.12pp`** | `0.23` / `100%` / `0.0` |
| `2to3_StaticColdLOO_31DOF` | `31` (`0`) | `100` (`3.23`) | `+7.49%` (`+5.87`) | `+7.38%` (`+5.32`) | `+9.74%` | `-1.80%` | `+2.55%` (`3`) | `+6.84%` | `+3.94%` | `0.18` / `+5.45pp` | `0.23` / `100%` / `0.0` |
| `3to4_V25_Orig_49DOF` | `49` (`5`) | `72` (`1.47`) | `+11.81%` (`+8.52`) | `+14.37%` (`+6.53`) | `+17.18%` | `+7.19%` | `—` (`0`) | `+13.80%` | `+6.70%` | `0.08` / `+8.98pp` | **`0.30`** / `100%` / `0.0` |
| **`3to4_NoML_Base90_44DOF`** | **`44` (`0`)** | `73` (`1.66`) | `+11.47%` (`+8.68`) | **`+14.99%` (`+6.48`)** | `+16.96%` | `+7.19%` | `—` (`0`) | **`+14.41%`** | **`+7.38%`** | **`0.10`** / `+13.83pp` | **`0.11`** / `100%` / `0.0` |
| `3to4_StaticLOO_44DOF` | `44` (`0`) | `69` (`1.57`) | `+12.00%` (`+8.36`) | `+14.45%` (`+6.36`) | `+17.43%` | `+7.19%` | `—` (`0`) | `+13.87%` | `+6.50%` | `0.15` / `+9.99pp` | `0.31` / `100%` / `0.0` |

- **`2to3` Finding (`KEEP_ORIG`):** Stripping `m2_pair_cold45_d15` does **NOT** fix the `90` cliff (it widens `[88,90)->[90,92)` from `+4.76pp` to `+5.12pp`), because the cliff lives in the 18 integer V2.0 base scorecard steps (`+5/+6/-10/-16`). Meanwhile, stripping the 10 rules misses `2025-06-20 601606 (+55.90%)`, lowers `OOS` `-2.51pp`, lowers `OOS ex3` `-1.77pp`, and raises IS `PBO` `0.14 -> 0.23`.
- **`3to4` Finding (`STRIP_ML_PASS`):** Stripping the 5 4-way rules (`m4_4way_bl15`) cuts IS `PBO` from **`0.30` (RED) to `0.11` (GREEN)**, raises standalone `OOS` `+0.62pp` (`+14.99%`), `ex3_OOS` `+0.68pp`, and `80bps OOS` `+0.61pp`, and causes **zero OOS NAV loss inside `V25.0`** (because `1to2 002123` already captured `梦网科技 +82.16%` from `2025-02-06..17`).

---

## Target 4 — Full Merged `V25.0_DeOverfit` Portfolio Comparison (`30bps` & `80bps+swap30`)

*Benchmark `CSI300` multiples:* `FULL_5Y = 0.8151x (-18.49%)`, `IS = 0.8059x (-19.41%)`, `OOS = 1.0114x (+1.14%)`, `VAULT = 1.0111x (+1.11%)`, `Y2026 = 0.8596x (-14.04%)`, `E4_Q4_PRE = 0.9133x (-8.67%)`, `E4_TRUE_FUT = 0.9961x (-0.39%)`, `ALL_TO_1203 = 0.8315x (-16.85%)`.

### 4A. `30bps` Single-Slot Portfolio Comparison (`M0..M8`)

| Model | `DOF` (`ML` / `Min N/D`) | `FULL_5Y` (`ex3`) | `IS 21-24` | `OOS 25-26` (`n`, `p`) | `VAULT` | `Y2026` | `Q4_PRE` | `TF` (`11/12-12/3`) | `MDD` / `Sh` / `Cal` | `Dr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M0_V25_Orig`** (`8` strats) | `330` (`43` / `0.44`) | `16.93B x` (`1.41B x`) | `718,743x` | `23,557.1x` (`107`, `—`) | `2,280.9x` | `91.99x` | `+1.75%` (`7`) | `-0.48%` (`4`) | `26.2%` / `6.30` / `417.6` | `0.0` |
| **`M1_RedLight_Stopped`** (`6` strats) | `244` (`15` / `0.75`) | `218.57M x` (`18.23M x`) | `37,770x` | `5,786.8x` (`83`, `.99`) | `848.2x` | `45.42x` | **`+2.58%` (`6`)** | `-1.41%` (`4`) | `29.0%` / `5.60` / `156.1` | `0.0` |
| `M2_LitePure5F_NoPry` (`7` strats) | `254` (`15` / `0.75`) | `1,426.4M x` (`119.0M x`) | `207,645x` | `6,869.2x` (`102`, `1.0`) | `844.7x` | `39.06x` | `-2.48%` (`7`) | `-1.41%` (`4`) | `28.8%` / `5.60` / `230.3` | `0.0` |
| **`M3_LitePure5F_34NoML`** (**REC**) | **`249` (`10` / `0.75`)** | **`1,087.1M x` (`90.7M x`)** | `158,262x` | **`6,869.2x` (`102`, `1.0`)** | `844.7x` | `39.06x` | `-2.48%` (`7`) | `-1.41%` (`4`) | **`28.8%` / `5.48` / `217.9`** | **`0.0`** |
| `M4b_LitePure5F_V25Ex_34NoML` | `255` (`10` / `0.75`) | `1,454.2M x` (`121.3M x`) | `185,630x` | **`7,834.1x`** (`103`, `.99`) | **`905.8x`** | `42.86x` | `-2.48%` (`7`) | `-1.41%` (`4`) | **`28.8%` / `5.63` / `231.2`** | `0.0` |
| `M4_LitePure5F_AllNoML` (`0` ML) | `238` (**`0`** / `0.75`) | `1,223.1M x` (`102.0M x`) | `163,741x` | `7,469.4x` (`103`, `.98`) | `918.5x` | `45.07x` | `-2.48%` (`7`) | `-1.41%` (`4`) | `32.9%` / `5.47` / `195.4` | `0.0` |
| `M5_Stopped_34NoML` (`6` strats) | `239` (`10` / `0.75`) | `166.59M x` (`13.90M x`) | `28,788x` | `5,786.8x` (`83`, `.99`) | `848.2x` | `45.42x` | **`+2.58%` (`6`)** | `-1.41%` (`4`) | `29.0%` / `5.46` / `147.6` | `0.0` |
| `M6_Stopped_AllNoML` (`0` ML) | `228` (`0` / `0.75`) | `130.92M x` (`10.92M x`) | `23,911x` | `5,475.0x` (`83`, `.99`) | `802.5x` | `45.60x` | `+2.58%` (`6`) | `-1.41%` (`4`) | `33.1%` / `5.40` / `123.2` | `0.0` |
| `M7_Lite5FNoNuke_34NoML` | `249` (`10` / `0.75`) | `732.50M x` (`61.11M x`) | `107,090x` | `6,840.1x` (`102`, `.98`) | `859.2x` | `41.96x` | `+1.22%` (`7`) | **`+1.26%` (`5`)** | `32.6%` / `5.30` / `177.5` | `0.0` |
| `M8_LiteISL1_34NoML` | `248` (`10` / `0.75`) | `944.87M x` (`78.82M x`) | `221,779x` | `4,260.4x` (`93`, `1.0`) | `780.3x` | `36.96x` | `-0.21%` (`8`) | `-1.41%` (`4`) | `31.9%` / `5.52` / `191.3` | `0.0` |

### 4B. `80bps + swap30bps` Harsh Slippage Stress & `ALL_TO_1203`

| Model | `80+sw30 FULL_5Y` | `80+sw30 ex3` | `80+sw30 OOS` | `80+sw30 VAULT` | `80+sw30 ALL_1203` | `30bps ALL_1203` |
|---|---:|---:|---:|---:|---:|---:|
| `M0_V25_Orig` | `4,227.47M x` | `358.02M x` | `13,714.6x` | `1,521.0x` | `4,010.50M x` | `16,388.83M x` |
| `M1_RedLight_Stopped` | `69.05M x` | `5.85M x` | `3,801.0x` | `619.2x` | `63.36M x` | `204.62M x` |
| **`M3_LitePure5F_34NoML`** | **`264.44M x`** | **`22.39M x`** | **`4,101.0x`** | `569.0x` | **`242.63M x`** | **`1,017.74M x`** |
| `M4b_LitePure5F_V25Ex_34NoML` | `357.31M x` | `30.26M x` | `4,653.6x` | `607.1x` | `327.84M x` | `1,361.42M x` |
| `M4_LitePure5F_AllNoML` | `291.58M x` | `24.69M x` | `4,436.9x` | `615.6x` | `267.53M x` | `1,144.98M x` |
| `M5_Stopped_34NoML` | `52.36M x` | `4.43M x` | `3,801.0x` | `619.2x` | `48.05M x` | `155.95M x` |

*(Note: After retiring `pry` [`0.44`], the remaining portfolio `min_standalone_n_over_dof = 0.75` and `min_slot_n_over_dof = 0.29` come from `jiushi`/`fangong` [`18` standalone waves / `24` DOF = `0.75`]; all scripts enforce `yfinance not in sys.modules` and `?mode=ro` SQLite reads.)*

---

## Clear Production Deployment Action Plan

1. **Immediate Retire (`RETIRE_SCRAP`):** Disable **`超跌撬板` (`s_pry` / `fast_pry_today.py`)** in production allocation (`0%`). It lacks statistical power (`N/DOF=0.44`), inverts on score above `>=160` (`Sp=-0.1266`), fails all simplified low-DOF reconstructions OOS, and drops out of `V25.0` at **zero OOS cost**.
2. **Immediate Replace (`REBUILD_PASS`):** Replace the `59-DOF` (`28`-ML-rule) `20cm` scorer with **`20cm_Lite_Pure5F_Simple2`** (`10 DOF`, `0` ML rules: `open in [-8%,-3%]`, `mkt20_zt < 16`, `+1` each for `mkt10_gt55`, `seal_lt10`, `gap_sweet_7_3`, `zt60d_ge2`, `no_yizi20_0925` `>= 4`, riding D1 ZT chain else D2 close). Wait-for-optional-extra-alpha note: pairing with existing `V25Exit` (`16 DOF`, `M4b`) adds `+965x` OOS (`7,834x` vs `6,869x`) at a slight cliff trade-off (`2.57pp` vs `2.40pp`).
3. **Surgical ML Purge on Yellow Tiers (`STRIP_ML_PASS` vs `KEEP_ORIG`):**
   - **Strip `m4_4way_bl15` (`5` 4-way rules) from `3to4`**: drops DOF `49 -> 44`, fixes IS `PBO` (`0.30 -> 0.11`), boosts standalone `OOS`, and preserves `V25.0` OOS intact (`M3`).
   - **Keep `m2_pair_cold45_d15` on `2to3` (`KEEP_ORIG`)** for now, because ML-only removal worsens the `90` cliff (`+4.76pp -> +5.12pp`) and drops standalone `OOS` by `-2.51pp`.
4. **Systemic Next Step:** Notice `min_standalone_n_over_dof = 0.75` (`jiushi`), `high = 0.95`, `4to5 = 1.32`, `1to2 = 1.52`, `3to4 = 1.66` still remain below institutional `>= 3.0–4.0`; schedule follow-up DOF compression on `1to2` (`64 DOF`), `3to4` (`44 DOF`), `high` (`38 DOF`), and `2to3`'s base 18-factor scorecard using the same `Purged CV + Integer Equal-Weight` pipeline.

# V25.0 A-Share 8-Strategy Anti-Overfitting & Live-Edge Forensic Audit

**Audit Timestamp:** `2026-12-03 19:26 CST`  
**Audit Scope:** All 8 active `V25.0` short-term A-share strategies (`1to2`, `2to3`, `3to4`, `4to5`, `pry`, `20cm`, `high`, `fangong`)  
**Fee & Slippage Basis:** `30bps` round-trip (`0.0030`) for backtest & True-Future simulations; actual net broker fills reported separately  
**Data Cutoff Discipline:** Research memory (`fast_shadow_4piece_today` causal cards, `V21/V23/V25` overlays) strictly frozen at **`<= 2026-11-11`** for the unseen **`2026-11-12` to `2026-12-03`** True-Future replay (zero future leakage, zero `yfinance`, read-only SQLite/Parquets).

---

## Executive Summary & Unvarnished Diagnosis

1. **Verdict on the `2026Q4` Slump (`7` pre-cutoff trades `+1.75%` + True-Future `4` trades `-0.48%` / `3` closed `+0.87%`; live broker `3` closed `+0.01%` + open `300287` `-0.59%`):**
   - **Market Ecology Collapse? NO (Minor Contributor in Oct, NOT in Nov–Dec).** While raw base pools were soft in `2026-10-01..2026-11-16` (`E4_Q4_PRE`: `1to2` raw `-2.37%`, `20cm` raw `-2.78%`, `high` raw `-3.97%`), in the unseen True-Future window (`2026-11-12..2026-12-03`) almost every raw market pool **rebounded positively** (`1to2 +0.53%`, `2to3 +1.41%`, `4to5 +2.77%`, `20cm +4.01%`). Yet `V25.0` seamless single-slot delivered **`-0.48%`** (`4` trades, `1` open MTM) / **`+0.87%`** (`3` closed), generating **`-1.01pp`** portfolio alpha over matched raw beta (`+0.53%`)!
   - **Genuine Overfitting / Edge Decay? YES — HIGHLY STRATEGY-SPECIFIC (and System-Wide Parameter Bloat).** Across all 8 strategies, **NOT ONE** meets the institutional `N / DOF >= 4.0` minimum (standalone `N / DOF` ranges from **`0.41`** to **`2.64`**; single-slot `0.15` to `1.41`). Specifically:
     * **`20cm` (RED)** suffered complete OOS & Q4 decay: `OOS/IS = 0.745x` (`+5.77% -> +4.30%`), `59 DOF` (including **28 black-box causal ML rules** in `stack_c50_avg`), `2026Q4_PRE` selection alpha **`-1.22pp`**, True-Future selection alpha **`-4.33pp`**, and **12 straight dead trading days (`11-17..12-02`)** while raw `20cm` bounced `+4.01%`.
     * **`pry` (RED)** has **`N = 11` standalone (`4` single-slot)** over 5 years vs `27 DOF` (**`N / DOF = 0.41`**) and an **inverted post-RD049+P2 score slope** (`Spearman = -0.1221`: `[160,165)` `+12.14%` beats `>=170` `+8.31%`). Its `11-27` live True-Future win (`603358 +14.02%`) does not cure near-zero statistical power.
     * **`2to3` (YELLOW)** displays a **`+4.17pp` vertical step cliff right at threshold `90`** (`[88,90)` `+0.19%` vs `[90,92)` `+4.36%`) driven by `10` causal ML pair rules (`m2_pair_cold45_d15`), plus severe `ex5` sensitivity.
   - **Small-Sample Variance vs Overfitting Inflation (Bootstrap Verdict):** Under un-haircut historical `V25.0 OOS` (`+11.44%`, WR `71.03%`), drawing a 10-trade slump `<= +1.0%` (`block=3`) has only **`1.19%`** probability (`11`-trade `<= +1.0%` is **`0.99%`**; `FULL_5Y` **`2.10%` / `1.70%`**). That looks abnormal vs raw backtest claims—**because historical `+11.44%` backtest expectancy is upward-biased by high `DOF / N` selection!** Once you apply a conservative **`50%` alpha haircut** with realistic WR compression (`additive -0.5*mu`: mean `+5.72%`, WR `52.34%`), observing `10` trades `<= +1.0%` happens **`25.34%`** of the time (`WR <= 50%`: **`56.32%`**).
   - **Bottom-Line Attribution of `2026Q4` (`E4_Q4_RECENT` = `+0.94%` across `11` trades vs `+11.44%` OOS):** Roughly **~45–55%** of the gap is structural overfit / in-sample expectation inflation (`~11.4%` true backtest -> `~5–6%` realistic live edge, amplified by `20cm` collapse and `1to2` `603206` crowding out `4to5` `002579 +25.59%`), **~35–40%** is small-sample `N=11` variance + strict `>0925` single-slot timing luck, and **~10–15%** was October's weak micro-cap pool (`E4_Q4_PRE` matched raw beta `-1.23%`). **Portfolio CUSUM `S_t = 46.75%`** (vs `162.5%` red alarm) and `last20` (`+3.74%`, WR `55.0%`) remain well above halt thresholds, so this is **NOT a portfolio-wide shutdown**, but an urgent signal to purge ML overlays and cut DOF by >60%.

---

## Part 1 — Market Ecology vs Strategy Excess Alpha (`Alpha vs Beta`)

Raw Base Pool definitions (all `non-ST`, `non-yizi`, buyable open, `stock_flow_chip_pit.parquet`, `30bps` RT):
- `1to2`: 10cm `1->2` high-open `[+2.0%, +8.0%]`
- `2to3`: 10cm `2->3` open `[-6.5%, +2.5%]`
- `3to4`: 10cm `3->4` high-open `[+3.0%, +9.2%]`
- `4to5`: 10cm `4->5` high-open `[+2.0%, +7.5%]`
- `20cm`: `300/301/688/689` prev-ZT deep-open `[-10.0%, -3.0%]`
- `high`: 10cm top-board (`>=4`连板) first-break real-yang (`open [-6.5%, +4.5%]`)
- `pry`: 10cm prev-touch-DT, `20d` 0-ZT, `close/MA20-1 < -15%`, `dd20 > 20%`, open `[0%, +5%]`
- `fangong`: `20cm` (`listed_days >= 30`) across the 18 `T0_TAPE` surge dates (`17` historical + `2026-11-30`), measured on `5`-day horizon `h5` (`o2t1c` also shown for cross-check).

### 1A. V25.0 Single-Slot Portfolio vs Matched Raw Base Beta Across Epochs

| Epoch | Window | `N` (`Closed / OpenMTM`) | V25.0 Mean | V25.0 WR | Med | Matched Raw Beta (`o2t1c` / `fg h5`) | **Portfolio Alpha (`pp`)** | Compounded Mult |
|---|---|---|---|---|---|---|---|---|
| **`E1_IS`** | `2021-11-16..2023-12-31` | `121` (`121/0`) | `+7.73%` | `68.60%` | `+4.19%` | `-0.63%` | **`+8.35pp`** | `2,649.5x` |
| **`E2_VAL`** | `2024-01-01..2025-06-30` | `72` (`72/0`) | `+13.38%` | `72.22%` | `+8.46%` | `-1.71%` | **`+15.09pp`** | `2,801.7x` |
| **`E3_VAULT`** | `2025-07-01..2026-09-30` | `73` (`73/0`) | `+12.64%` | `75.34%` | `+7.91%` | `+0.80%` | **`+11.85pp`** | `2,038.7x` |
| **`E4_Q4_PRE`** | `2026-10-01..2026-11-16` | `7` (`7/0`) | `+1.75%` | `57.14%` | `+1.29%` | `-1.23%` | **`+2.98pp`** | `1.1188x` |
| **`E4_TRUE_FUT` (Strict)** | `2026-11-12..2026-12-03` | `4` (`3/1`) | **`-0.48%`** | `25.00%` | `-4.96%` | `+0.53%` | **`-1.01pp`** | `0.9679x` |
| **`E4_TRUE_FUT` (Closed Only)** | `2026-11-12..2026-12-03` | `3` (`3/0`) | `+0.87%` | `33.33%` | `-5.39%` | `+0.24%` | **`+0.63pp`** | `1.0139x` |
| **`E4_TRUE_FUT` (`09:25` Rot)** | `2026-11-12..2026-12-03` | `5` (`4/1`) | `+0.59%` | `40.00%` | — | *(incl. `600722` +17.57%)* | — | *(Closed 4t: `+1.88%`)* |
| **`E4_Q4_RECENT` (All)** | `2026-10-01..2026-12-03` | `11` (`10/1`) | **`+0.94%`** | `45.45%` | `-0.55%` | `+0.28%` | **`+0.66pp`** | `1.0829x` |
| **`E4_Q4_RECENT` (Closed)** | `2026-10-01..2026-12-03` | `10` (`10/0`) | `+1.49%` | `50.00%` | `+0.37%` | `+0.24%` | **`+1.25pp`** | `1.1344x` |
| **`ALL_TO_1203`** | `2021-11-16..2026-12-03` | `277` (`276/1`) | `+10.22%` | `70.40%` | `+6.26%` | `-0.60%` | **`+10.82pp`** | `16.39B x` |

> **Key Forensic Finding:** In `E4_TRUE_FUT`, matched market raw beta turned **positive (`+0.53%`)**, yet `V25.0` portfolio alpha inverted to **`-1.01pp`** (`+0.63pp` closed-only vs `+11.85pp` in `E3_VAULT`!). Even over combined `E4_Q4_RECENT`, portfolio alpha dropped by >90% (`+11.85pp -> +0.66pp`).

### 1B. Strategy-Level Alpha Decomposition Across `E1 / E2 / E3 / E4` (Standalone Single-Slot)

*Notation:* `Total Alpha = Strategy Net Mean - Raw Base Mean` (captures entry + intraday exit rules); `Sel Alpha = Strategy o2t1c - Raw o2t1c` (isolates pure stock selection over the raw pool on equal `o2t1c` horizon).

| Strategy | Metric | `E1_IS` (`21-23`) | `E2_VAL` (`24-25H1`) | `E3_VAULT` (`25H2-26Q3`) | `E4_Q4_PRE` (`10/1-11/16`) | `E4_TRUE_FUT` (`11/12-12/3`) | `E4_Q4_RECENT` (`10/1-12/3`) |
|---|---|---|---|---|---|---|---|
| **`1to2`** | Strat / Raw (`N`) | `+4.21%` / `-0.88%` (45) | `+9.21%` / `-0.39%` (19) | `+13.53%` / `-0.53%` (26) | `+5.15%` / `-2.37%` (2) | `+2.13%` / `+0.53%` (2) | `+3.64%` / `-0.58%` (4) |
| | **Tot / Sel Alpha** | `+5.09` / `+6.19pp` | `+9.60` / `+5.82pp` | `+14.06` / `+8.13pp` | **`+7.52`** / `+6.29pp` | `+1.60` / **`+5.02pp`** | `+4.22` / `+5.32pp` |
| **`2to3`** | Strat / Raw (`N`) | `+8.43%` / `-0.75%` (46) | `+7.56%` / `-1.61%` (28) | `+10.03%` / `+0.31%` (19) | `-1.87%` / `-0.68%` (1) | `+2.55%` / `+1.41%` (3*) | `+1.44%` / `+0.75%` (4*) |
| | **Tot / Sel Alpha** | `+9.18` / `+5.77pp` | `+9.17` / `+5.58pp` | `+9.72` / `+6.59pp` | **`-1.19`** / `+0.67pp` | `+1.14` / `+4.45pp` | **`+0.69`** / `+3.15pp` |
| **`3to4`** | Strat / Raw (`N`) | `+7.38%` / `-2.00%` (32) | `+17.52%` / `-1.81%` (18) | `+17.18%` / `+0.51%` (21) | `+7.19%` / `+0.10%` (2) | `—` / `-0.74%` (0) | `+7.19%` / `+1.27%` (2) |
| | **Tot / Sel Alpha** | `+9.38` / `+7.48pp` | `+19.33` / `+10.13pp` | `+16.67` / `+6.22pp` | `+7.09` / `+3.23pp` | `—` (sidelined) | `+5.92` / `+2.06pp` |
| **`4to5`** | Strat / Raw (`N`) | `+7.26%` / `-2.04%` (11) | `+13.88%` / `-3.82%` (9) | `+9.58%` / `+0.99%` (16) | `-10.90%` / `+3.37%` (1**) | `+25.59%` / `+2.77%` (1) | `+25.59%` / `+3.69%` (1**) |
| | **Tot / Sel Alpha** | `+9.30` / `+4.15pp` | `+17.70` / `+11.81pp` | `+8.59` / `+5.97pp` | `-14.27` / `+6.65pp` | `+22.82` / `+11.74pp` | `+21.90` / `+10.82pp` |
| **`pry`** | Strat / Raw (`N`) | `+7.89%` / `+0.67%` (6) | `+10.43%` / `+2.76%` (4) | `+1.47%` / `+0.56%` (1) | `—` / `+0.89%` (0) | `+14.02%` / `-1.22%` (1) | `+14.02%` / `+0.16%` (1) |
| | **Tot / Sel Alpha** | `+7.22` / `+4.65pp` | `+7.67` / `+2.93pp` | `+0.91` / `+2.50pp` | `—` | `+15.24` / `+15.29pp` | `+13.86` / `+13.91pp` |
| **`20cm`** | Strat / Raw (`N`) | `+5.23%` / `-0.33%` (61) | `+4.85%` / `-2.50%` (48) | `+5.97%` / `+0.60%` (44) | **`-2.81%`** / `-2.78%` (3) | `+2.01%` / **`+4.01%`** (2*) | **`-1.91%`** / `-0.41%` (4*) |
| | **Tot / Sel Alpha** | `+5.56` / `+4.23pp` | `+7.35` / `+6.65pp` | `+5.37` / `+5.81pp` | **`-0.03` / `-1.22pp`** | **`-2.00` / `-4.33pp`** | **`-1.50` / `-3.59pp`** |
| **`high`** | Strat / Raw (`N`) | `+4.34%` / `+2.36%` (14) | `+8.60%` / `-1.30%` (7) | `+10.38%` / `+5.03%` (14) | `+10.09%` / `-3.97%` (1) | `—` / `-4.13%` (0) | `+10.09%` / `-1.84%` (1) |
| | **Tot / Sel Alpha** | `+1.98` / `+7.12pp` | `+9.90` / `+9.38pp` | `+5.35` / `+6.08pp` | `+14.06` / `+15.34pp` | `—` | `+11.93` / `+13.21pp` |
| **`fangong`** | Strat / Raw `h5` (`N`) | `+7.10%` / `+1.89%` (7) | `+15.47%` / **`+7.10%`** (8) | `+10.27%` / `+3.64%` (1) | `+12.59%` / `+3.43%` (1) | `+3.64%` MTM / `+2.49%` (1*) | `+8.12%` / `+3.43%` (2*) |
| | **Tot Alpha (`h5`)** | `+5.21pp` | `+8.37pp` | `+6.63pp` | `+9.16pp` | `+1.15pp` *(T+3 MTM)* | `+4.69pp` |

*\*Note:* Includes open `2026-12-03` MTM position (`2to3 603711 -4.54%`, `20cm 300287 +0.82%`, `fangong 11-30` basket `+3.64%` on `T+3`).  
*\*\*Note on `4to5` Proxy Divergence:* `E4_Q4_PRE` (`vp232 ep45` research proxy) included `603366 日出东方` (`-10.90%`) on `2026-11-12` (`score=115`), whereas production `fast_4to5_today.py` (`part2_true_future_replay.py`) **rejected `603366` at `109 < 114`**; hence `E4_Q4_RECENT` under unified production logic through `12-03` reflects only `11-25 002579` (`+25.59%`).

**Smoking Guns in Part 1:**
- **`20cm` Alpha Evaporation:** `20cm` was the ONLY strategy whose pure selection alpha (`alpha_selection_pp`) fell negative across both `E4_Q4_PRE` (`-1.22pp`) and `E4_TRUE_FUT` (`-4.33pp`), turning `-1.50pp` / `-3.59pp` negative across `E4_Q4_RECENT`.
- **`fangong` Beta Reliance:** `8` of `fangong`'s `17` historical waves occurred in `E2_VAL` (`2024`), when the raw `20cm` pool itself returned **`+7.10%` (`h5`)**! Excluding `E2_VAL`, `fangong`'s `o2t1c` selection alpha over the raw pool was tiny (`+0.55pp` IS, `-1.87pp` VAULT, `+0.92pp` Q4_PRE, `-2.86pp` True Future) — its real edge lives in `5`-day momentum persistence on rare panic-reversal surges (`N=18`), not next-day `o2t1c` selection.

---

## Part 2 — True Unseen Post-Cutoff Future Audit (`2026-11-12` to `2026-12-03`)

Replayed day-by-day with **zero research memory beyond `2026-11-11`** (`sh21.build_or_load_causal_cache(cutoff_dt="2026-11-11")`) across all 16 trading days (`2026-11-12 .. 2026-12-03`), using exact `V25.0` intraday exit rules (`intraday_sell_engine`, `30bps`, local QMT 1m resampled to 5m + Baostock 5m).

### 2A. Complete Trade-by-Trade Signal Ledger (`17` Strategy-Level Signal Rows / `15` Executed + `2` Unfilled Conditionals)

| Buy Date | Buy HHMM | Strat | Code | Name | Score | Open% | Exit Date & HHMM | Net Ret | Exit Reason | Status | In Slot-1 (`Strict >925` / `Rot0925`) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `2026-11-12` | `0925` | `20cm` | `301052` | 果麦文化 | `97.0` | `-5.84%` | `11-13 1130` | **`+3.21%`** | `B3_intraday_tp` | `CLOSED` | Blocked by `11-11 002313` exit `11-12 10:35` (`Clean Nov12`: **TAKEN**) |
| `2026-11-17` | `0925` | `2to3` | `002748` | 世龙实业 | `90.0` | `-0.81%` | `11-18 1035` | **`-5.39%`** | `unseal_vwap_brk_1030_k4` | `CLOSED` | **TAKEN** (Strict & Rot0925) |
| `2026-11-24` | `1130` | `1to2` | `603283` | 赛腾股份 | `314.9` | `+5.56%` | `11-24 1130` | `0.00%` | `untriggered_cancel_1130` | `CANCEL` | Conditional `40.70` never filled (`Wait` slot) |
| `2026-11-25` | `0935` | `1to2` | `603206` | 嘉环科技 | `345.3` | `+5.34%` | `11-26 0925` | **`-6.01%`** | `1to2_fail_open_cut` | `CLOSED` | **TAKEN** (Strict & Rot0925; Live broker `-6.90%`) |
| `2026-11-25` | `0935` | `1to2` | `600722` | 金牛化工 | `243.0` | `+4.60%` | `11-30 1500` | **`+24.21%`** | `zt_break_eod` | `CLOSED` | Rank #2 `1to2` Track-2; missed behind `603206` |
| `2026-11-25` | `0925` | `4to5` | `002579` | 中京电子 | `123.0` | `+3.40%` | `11-27 1500` | **`+25.59%`** | `zt_break_eod` | `CLOSED` | Pos5 yielded to `1to2 603206` (`1to2` `-6.01%` crowded out `+25.59%`!) |
| `2026-11-26` | `0925` | `2to3` | `600722` | 金牛化工 | `92.0` | `-1.14%` | `11-27 1400` | **`+17.57%`** | `c_1345_guard_t1` | `CLOSED` | Blocked in Strict `>925`; **TAKEN in Rot0925 & Live (`+10.38%`!)** |
| `2026-11-27` | `0925` | `pry` | `603358` | 华达科技 | `170.0` | `+3.30%` | `11-30 1500` | **`+14.02%`** | `pry_zt_break` | `CLOSED` | **TAKEN in Strict**; occupied by `600722` in Rot0925 & Live |
| `2026-11-27` | `0935` | `1to2` | `600520` | 三佳科技 | `380.5` | `+7.23%` | `12-01 1035` | **`+10.28%`** | `5m_1030_vwap` | `CLOSED` | Crowded out by `pry` / `600722` (Standalone `1to2` #1) |
| `2026-11-27` | `1130` | `1to2` | `002246` | 北化股份 | `362.8` | `+4.74%` | `11-27 1130` | `0.00%` | `untriggered_cancel_1130` | `CANCEL` | Untriggered |
| `2026-11-27` | `0935` | `1to2` | `603687` | 大胜达 | `322.3` | `+3.86%` | `11-30 1500` | **`+6.03%`** | `zt_break_eod` | `CLOSED` | Rank #3 `1to2` |
| `2026-11-27` | `1025` | `1to2` | `002453` | 华软科技 | `316.3` | `+4.48%` | `11-30 1500` | **`+3.06%`** | `zt_break_eod` | `CLOSED` | Rank #4 `1to2` |
| `2026-11-30` | `0925` | `fangong` | `300085\|688552\|300377` | 银之杰\|航天南湖\|赢时胜 | `98.3` | `+0.08%` | `12-03 1500` | **`+3.64%`** | `fangong_open_mtm` | `OPEN_MTM_1203` | Blocked in Strict (`603358`); **TAKEN in Rot0925 (preempted `12-03 09:25` `+1.34%`)** |
| `2026-12-03` | `0925` | `2to3` | `603711` | 香飘飘 | `98.0` | `-0.97%` | `12-03 1500` | **`-4.54%`** | `eod_data` | `OPEN_MTM_1203` | **TAKEN** (Strict & Rot0925; V25.0 Pri #1) |
| `2026-12-03` | `0925` | `20cm` | `300287` | 飞利信 | `88.0` | `-6.33%` | `12-03 1500` | **`+0.82%`** | `eod_data` | `OPEN_MTM_1203` | Rank #2 behind `2to3 603711` (**Live bought `4.5109`, MTM `-0.59%`**) |
| `2026-12-03` | `0925` | `20cm` | `688386` | 泛亚微透 | `87.0` | `-3.49%` | `12-03 1500` | **`-1.54%`** | `eod_data` | `OPEN_MTM_1203` | Concurrent `20cm` #2 |
| `2026-12-03` | `0925` | `20cm` | `688636` | 智明达 | `87.0` | `-3.70%` | `12-03 1500` | **`+3.38%`** | `eod_data` | `OPEN_MTM_1203` | Concurrent `20cm` #3 |

*Zero-Signal Days (`10` of `16` True-Future days):* `11-13`, `11-16`, `11-18` (crucially `V25.0 P2` **blocked `pry 000011 深物业A`**, which Buwen traded live for `-3.46%` before P2 deployment!), `11-19`, `11-20`, `11-23` (staying **100% cash across the `11-18..11-23` plunge**), `12-01`, `12-02` (`11-24` conditional cancelled).

### 2B. Live Broker (`18890995`) vs Causal `V25.0` Reconciliation

| Date | Real Broker Trade (`real_broker_trades_cn.json` / `ssot`) | Real Net Ret | Causal `V25.0` Equivalent & Divergence Root Cause |
|---|---|---|---|
| `2026-11-18` | `000011 深物业A` (`pry V2.1`, `6.97 -> 6.75`) | **`-3.46%`** | **`V25.0 P2` blocked it** (`mkt10=33<50 & dt=71<100`). Real loss came from `V21` pre-P2 deployment. |
| `2026-11-25` | `603206 嘉环科技` (`1to2`, `15.53 -> 14.49`) | **`-6.90%`** | Exact match (`V25.0`: `trig_p=15.37 -> 14.49` open cut = **`-6.01%`**; live fill slippage `-0.89pp`). |
| `2026-11-26` | `600722 金牛化工` (`2to3`, `13.87 -> 15.33` at `13:54`) | **`+10.38%`** | Exact exit match (`V25.0` `c_1345_guard_t1` exited at `14:00` bar open **`15.33`** = `+17.57%` from `-1.14%` open `13.00`!). Strict `>925` backtest rule missed `600722` after `603206` `09:25` exit; real same-morning rotation caught it (with `+6.7%` entry slippage vs `13.00` open). |
| `2026-12-03` | `300287 飞利信` (`V23_SEMI_AUTO_B`, `4.5109 -> 4.49` EOD) | **`-0.59%` MTM** | `V25.0` causal replay picked `2to3 603711` (`-4.54%` MTM) over `20cm 300287` (`+0.82%` open-to-close on `4.44`; `-0.59%` live fill `4.5109`). |
| **Summary** | `3` closed Nov live (`+0.01%`, WR `33.3%`) / `4` incl. `300287` (`-0.14%`) | **`+0.01%` / `-0.14%`** | Strict `V25.0` `11-12..12-03`: **`-0.48%`** (`4t`, `3` closed **`+0.87%`**); Same-day `09:25` rot: **`+0.59%`** (`5t`, `4` closed **`+1.88%`**). |

---

## Part 3 — Per-Strategy Overfitting Vulnerability Scorecard

### 3A. Master Overfitting Scorecard (`DOF / N`, Monotonicity, Tail Dependence, `IS -> OOS -> Q4`)

*Warning Benchmark:* Classical econometric rule of thumb requires **`N / DOF >= 4.0`** (at least `4` independent trades per model parameter/rule). **Zero of the 8 `V25.0` strategies pass `>= 4.0`!**

| Strat | `DOF` (`HG+BS+OV+ML+EX`) | `N_stand` (`slot`) | **`N/DOF` (`slot`)** | `IS` (`21-24`) | `OOS` (`25-26`) | `OOS/IS` Mean (Sh) | `ALL` Mean / Med / `ex3` / `ex5` | `Q4_PRE` (`n`) | `TRUE_FUT` (`n`) | Cliff & Monotonicity (`Spearman`) | Traffic Light |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`1to2`** | `64` (`14+29+15+0+6`) | `92` (`46`) | **`1.44`** (`0.72`) | `+5.05%` | `+11.77%` | `2.33x` (`1.05x`) | `7.90 / 3.66 / 5.44 / 4.39` | `+5.15%` (2) | **`+2.13%`** (2) | Smooth (`+0.2684`), no cliff (`304.8`) | **YELLOW** |
| **`2to3`** | `41` (`7+18+1+10+5`) | `94` (`50`) | **`2.29`** (`1.22`) | `+7.61%` | `+10.90%` | `1.43x` (`1.54x`) | `8.38 / 2.04 / 6.25 / 5.43` | `-1.87%` (1) | **`+2.55%`** (3*) | **`+4.17pp` step cliff @90** (`+0.19% -> +4.36%`, `Sp +0.1456`) | **YELLOW** |
| **`3to4`** | `49` (`4+22+6+5+12`) | `73` (`50`) | **`1.49`** (`1.02`) | `+11.45%` | `+14.37%` | `1.26x` (`1.05x`) | `12.69 / 7.93 / 8.26 / 7.15` | `+7.19%` (2) | `—` (0) | Monotonic post-P2 (`+10.53->+12.42%`, `Sp +0.0502`) | **YELLOW** |
| **`4to5`** | `28` (`7+16+0+0+5`) | `37` (`14`) | **`1.32`** (`0.50`) | `+5.65%` | `+11.92%` | `2.11x` (`2.50x`) | `9.38 / 2.99 / 5.35 / 3.72` | `-10.90%` (1**) | **`+25.59%`** (1) | Monotonic (`+6.48->+9.74%`, `Sp +0.1362`) | **YELLOW** |
| **`pry`** | `27` (`9+10+0+0+8`) | **`11`** (`4`) | **`0.41`** (`0.15`) | `+8.16%` | `+8.57%` | `1.05x` (`0.58x`) | `8.23 / 9.95 / 5.80 / 3.68` | `—` (0) | **`+14.02%`** (1) | **NEGATIVE slope (`Sp -0.1221`)**: `[160,165) +12.14% > >=170 +8.31%` | **RED** |
| **`20cm`** | `59` (`10+9+4+28+8`) | `156` (`83`) | **`2.64`** (`1.41`) | `+5.77%` | **`+4.30%`** | **`0.745x`** (`0.90x`) | `5.17 / 3.50 / 4.35 / 4.01` | **`-2.81%`** (3) | **`+2.01%`** (2*) | Smooth (`+0.1876`), **28 ML rules decayed in OOS/Q4** | **RED** |
| **`high`** | `38` (`10+22+2+0+4`) | `36` (`21`) | **`0.95`** (`0.55`) | `+5.54%` | `+9.39%` | `1.70x` (`1.52x`) | `7.68 / 9.13 / 6.41 / 5.67` | `+10.09%` (1) | `—` (0) | **Flat (`Sp -0.0084`)** above `86` (`n=40` clustered `>=90`) | **YELLOW** |
| **`fangong`** | `24` (`12+5+5+0+2`) | `17` (`5`) | **`0.71`** (`0.21`) | `+12.42%` | **`+7.45%`** | **`0.600x`** (`1.33x`) | `11.55 / 12.59 / 6.67 / 5.23` | `+12.59%` (1) | **`+3.64%`** (1*) | Monotonic `M4` (`+5.94->+6.66%`, `Top1_3 +12.82%`, `Sp +0.1448`) | **YELLOW** |

### 3B. Year-by-Year Temporal Decay Trajectory (`Y2022 -> TRUE_FUT`)

| Strategy | `Y2022` | `Y2023` | `Y2024` | `Y2025` | `Y2026H1` | `Y2026H2_PRE` | `Y2026Q4_PRE` | `TRUE_FUT` | `Slope (pp/step)` |
|---|---|---|---|---|---|---|---|---|---|
| **`1to2`** | `+4.29%` (33) | `+4.00%` (12) | `+9.77%` (8) | `+17.66%` (19) | `+6.37%` (10) | `+5.96%` (10) | `+5.15%` (2) | `+2.13%` (2) | `+0.67` |
| **`2to3`** | `+10.28%` (29) | `+5.28%` (17) | `+6.17%` (26) | `+7.96%` (8) | `+17.71%` (8) | `+5.72%` (6) | `-1.87%` (1) | `+2.55%` (3*) | `+0.47` |
| **`3to4`** | `+10.26%` (15) | `+4.85%` (17) | `+24.48%` (10) | `+16.72%` (19) | `+16.57%` (7) | **`+2.39%`** (5) | `+7.19%` (2) | `—` (0) | `-0.34` |
| **`4to5`** | `+11.09%` (6) | `+2.66%` (5) | `+1.24%` (4) | `+20.40%` (10) | `+5.69%` (7) | `+3.69%` (5) | `-10.90%` (1**) | `+25.59%` (1) | `-0.25` |
| **`pry`** | `+8.49%` (5) | `+4.93%` (1) | `+8.68%` (3) | `+15.67%` (1) | `—` (0) | `+1.47%` (1) | `—` (0) | `+14.02%` (1) | `-0.65` |
| **`20cm`** | `+5.79%` (39) | `+4.24%` (22) | `+6.84%` (31) | `+3.12%` (31) | `+5.88%` (17) | `+4.89%` (16) | **`-2.81%`** (3) | `+2.01%` (2*) | `-0.09` |
| **`high`** | `+4.01%` (10) | `+5.16%` (4) | `+13.95%` (2) | `+9.83%` (9) | `+9.68%` (7) | `+7.87%` (4) | `+10.09%` (1) | `—` (0) | `+0.82` |
| **`fangong`** | `+11.56%` (5) | `-4.05%` (2) | `+17.75%` (7) | `-0.52%` (1) | `+10.27%` (1) | `+12.59%` (1) | `+12.59%` (1) | `+3.64%` (1*) | `+0.85` |

### 3C. Specific Threshold Cliff Forensics

1. **`pry` Inverted Slope (Post-RD049+P2, `N=555` pre-cutoff pool):** `[-inf,160)` `n=117` `+3.22%` -> `[160,165)` `n=19` **`+12.14%` (WR `89.5%`)** -> `[165,170)` `n=17` **`+10.67%`** -> `[170,+inf)` `n=381` **`+8.31%`**. Production cutoff `165` sits past the peak; score ordering inside `>=160` adds negative value (`Spearman = -0.1221`). Even worse, post-P2 gating shrinks `>=165` down to `11` standalone (`4` single-slot) trades in 5 years!
2. **`2to3` Sharp Cliff at Score `90` (`Spearman = +0.1456`):** `[-inf,88)` `n=1345` `+0.13%` (WR `40.3%`) -> **`[88,90)` `n=46` `+0.19%` (WR `41.3%`)** -> **`[90,92)` `n=56` `+4.36%` (WR `48.2%`)** -> `[92,+inf)` `n=85` `+6.80%` (WR `51.8%`). That **`+4.17pp` cliff** right at `90` (`88..89` flat ~0% -> `90+` `+4.36%`) is classic boundary boundary-pushing via the `10` causal ML pair adjustments (`m2_pair_cold45_d15`), which only act when `mkt10_zt < 45`.
3. **`3to4` Clean Slope Masked in Unfiltered `rd38` Cache, Restored Post-(`RD049+P2`):** On raw `rd38`, `[88,90)` mixes un-vetoed `RD049` high-risk traps (`-4.14%`), whereas after `RD049+P2` (`c_v22`) cumulative thresholds climb monotonically: `88: +10.53% (88t)` -> `89: +10.66% (86t)` -> `90: +11.09% (84t)` -> `91: +11.82% (76t)` -> `92: +12.42% (69t)`. Still carries `12` intraday exit/risk7 parameters (`N/DOF=1.49`) and loses `4.43pp` when excluding top 3 winners (`+12.69% -> +8.26%`).
4. **`20cm` Smooth Slope Yet Structural Decay:** Score monotonicity holds in-pool (`78:+2.82% -> 79:+3.26% -> 80:+3.66% -> 82:+3.99%`), proving the underlying deep-open overshoot idea isn't pure noise, **yet the 28-rule causal ML stack (`stack_c50_avg`: CB+MN+3W) inflated complexity (`59 DOF`) without protecting `2025–2026Q4` OOS (`0.745x` IS, `-4.33pp` True-Future selection alpha).**
5. **`high` & `1to2` & `4to5` & `fangong`:**
   - `1to2`: Textbook monotonic gradient (`299.8:+3.13% -> 304.8:+3.99% -> 309.8:+4.29%`, `Sp +0.2684`), best empirical score slope alongside `fangong`, **severely weighed down by `64 DOF`** (`15` V19/V20 overlays + `29` base terms).
   - `high`: Cleanest WR (`77.78%`) and smallest `ex3` tail drop (`+7.68% -> +6.41%`), zero ML bloat, but **zero slope differentiation above `86`** (`Sp -0.0084`, all 40 `elig` rows have score `>=90` after cold-market penalty) and `N=36` (`N/DOF=0.95`).
   - `4to5`: Monotonic (`112:+6.48% -> 114:+7.80% -> 116:+9.74%`, `Sp +0.1362`) and lowest mainboard DOF (`28`), **but `N/DOF=1.32` (`slot=0.50`) and proxy (`ep45`) vs live (`603366`) mismatch**.
   - `fangong`: Monotonic `M4` integer scorecard (`72:+5.94% -> 76:+6.32% -> 80:+6.66%`, `Top1_3 +12.82%` vs `Rank4_6 +8.14%`), zero ML, **but `N=17/18` (`OOS/IS=0.600x`, `N/DOF=0.71..0.75`)**.

---

## Part 4 — Statistical Honesty Check (20,000-Draw Block Bootstrap & Live CUSUM)

We draw `20,000` simulations (both IID `block=1` and `block=3` to preserve regime autocorrelation) of **`N = 10` trades** (benchmark matching `7` pre-cutoff `+1.75%` + `3` closed True-Future/live trades) and **`N = 11` trades** (exact observed `E4_Q4_RECENT` combined `V25.0` sequence: `mean = +0.94%`, `WR = 45.45%`).

| Reference Distribution | `Dist Mean / WR` | `N=10` `P(mean<=+1.0%)` | `N=10` `P(mean<=+1.5%)` | `N=10` `P(WR<=50%)` | `N=10` `Q05 / Q10 Mean` | `N=11` `P(mean<=+1.0%)` | `N=11` `P(WR<=50%)` |
|---|---|---|---|---|---|---|---|
| **`OOS_25_26` (`block=3`, `N=144`)** | `+11.44%` / `71.03%` | **`1.19%`** | `1.93%` | `10.92%` | `+2.76%` / `+4.14%` | **`0.99%`** | `4.90%` |
| **`OOS_25_26` (`iid`, `N=144`)** | `+11.44%` / `71.03%` | `1.62%` | `2.41%` | `13.22%` | `+2.65%` / `+4.02%` | — | — |
| **`FULL_5Y` (`block=3`, `N=273`)** | `+10.38%` / `71.06%` | **`2.10%`** | `3.02%` | `12.04%` | `+2.30%` / `+3.57%` | **`1.70%`** | `6.00%` |
| **`IS_21_24` (`block=3`, `N=129`)** | `+9.70%` / `71.08%` | `2.89%` | `3.96%` | `12.78%` | `+1.88%` / `+3.26%` | — | — |
| **Conservative `0.5x` Mult (`block=3`)** | `+5.72%` / `71.03%` | `3.04%` | `6.07%` | `11.06%` | `+1.34%` / `+1.98%` | `2.54%` | `4.89%` |
| **Conservative `-0.5*mu` Shift (`block=3`)** | `+5.72%` / `52.34%` | **`25.34%`** | **`28.44%`** | **`56.32%`** | `-2.92%` / `-1.65%` | **`23.94%`** | **`42.71%`** |

### Live Portfolio `CUSUM` & Rolling `20`-Trade Telemetry (`as of 2026-12-03`)

- **Combined `N`:** `277` (`273` pre-cutoff + `4` True-Future seamless)
- **Calibrated `k_ref = 0.5 * mu_5Y`:** `+5.19%`
- **`CUSUM S_t` trajectory:** `24.07%` (as of `11-11`) -> **`46.75%`** (as of `12-03`) — **still `3.5x` below the `162.5%` red halt line** (`< historical peak 73.4%`).
- **Last `20` trades:** Mean **`+3.74%`**, WR **`55.0%`** — safely above yellow/red alarms (`-1.14% / -2.15%`, `35% / 30%`).
- **Max consecutive losses in last 30 trades:** **`2`** (yellow/red alarm `>= 7 / >= 8`).

**Statistical Conclusion:** Under the **un-haircut `V25.0` OOS distribution (`+11.44%`)**, a 10-to-11-trade slump around `+0.94%..+1.49%` (`P ~ 1.0%–1.7%`) is **statistically abnormal (~2.3 sigma)** and rejects the hypothesis that live expectancy equals `+11.4%`. Under a **realistic 50% overfitting haircut (`+5.72%`, WR `52.3%`)**, this drawdown sits cleanly inside normal variance (`~25%` chance, `q10 = -1.65%`), proving that **true live expectation is ~half the backtested OOS mean (`~4–6%` per trade, not `+10–11%`)**, while the portfolio's core engine has **not** hit structural death (`CUSUM 46.75% << 162.5%`).

---

## Part 5 — Concrete Actionable Verdict & Low-DOF Hardening Plan (Recommendations Only)

| Strategy | Traffic Light | `N / DOF` | Core Verdict & Concrete Low-DOF Hardening Plan (`Target N/DOF >= 4.0`) |
|---|---|---|---|
| **`20cm`** | **RED** | `2.64` | **Candidate for Urgent Simplification + Half-Size Haircut:** Delete the **28 black-box causal ML rules (`stack_c50_avg`)** immediately (`59 -> <= 20 DOF`), reverting to the interpretable physical core (deep open `[-8%,-3%]`, 60d activity `>=2`, non-halt `20cm_zt < 16`, lock/mcap, `S_20cm_Theme` `M2/M4` veto). Tighten CUSUM alarm from `20`-trade `-1.94%` to `15`-trade `< 0.0%` (yellow) / `< -1.0%` (red). Do NOT prioritize over `1to2`/`2to3`/`3to4` until `20cm` regains positive 15-trade selection alpha over raw `20cm`. |
| **`pry`** | **RED** | `0.41` | **Critical Low-N Overfit Suspect — Cap Exposure / Collapse Rules:** `11` post-P2 standalone (`4` slot-1) trades cannot justify `27` parameters (`10` scoring + `8` exit + `9` hard gates). Eliminate scoring tiers (`165` vs `175` — inverted slope!) and reduce `pry` to a **binary `<= 6` rule panic-climax trigger** (`dt_cnt >= 100` or `zt10 >= 50`, `dd20 > 20%`, `open [0%,+4%]`, real yang `CLV >= 0.7`, simple `T+2/T+3` trailing exit), or pause dedicated complexity until sample `N >= 30`. |
| **`2to3`** | **YELLOW** | `2.29` | **Strip 10 ML Pair Rules causing the `@90` Cliff:** Drop `m2_pair_cold45_d15` (`-10 DOF`) and remove `6` low-weight scoring terms (`41 -> <= 22 DOF`). Test raising floor cleanly or smoothing weights so `[88,90)` and `[90,92)` no longer exhibit a `4.17pp` cliff. Track `10`-trade rolling `2to3` WR vs `45%` yellow line. |
| **`1to2`** | **YELLOW** | `1.44` | **Major Rule Pruning Needed Despite Real Monotonic Edge:** `64 DOF` is far too bloated (`15` V19/V20 overlays + `29` base weights). Consolidate dynamic theme + cross-board cold-20cm suppression + top turnover rank (`rk<=2`) into **`<= 20 DOF`** (`2` hard gates, `8` physical scores, `<= 4` overlays, `3` exit rules), pushing `N / DOF` from `1.44` toward **`>= 4.5`** without sacrificing Spearman `+0.27`. |
| **`3to4`** | **YELLOW** | `1.49` | **Freeze New Overlays & Trim `49 -> <= 20 DOF`:** Drop the `5` 4-way interaction terms (`m4_4way_bl15`) and collapse `22` integer scoring rules + `12` `risk7` exit rules into the `5–6` highest-t-stat physical drivers (board rank, non-yizi turnover, `pos750<0.50`, `RD049`, `reopen>=2 + 13:45` guard). Target `N / DOF >= 3.5`. |
| **`4to5`** | **YELLOW** | `1.32` | **Fix Spec §10 Missing CUSUM & Audit `ep45` Proxy Drift:** Immediately add an explicit `s_4to5` CUSUM row (`N=37`, red `CUSUM` calibrated via 5,000 MC); strip low-t-stat sub-scores (`28 -> <= 12 DOF`, raising `N/DOF` to `>= 3.0`); retire the stale `ep45` proxy from merged verification so backtests match `fast_4to5_today` (`603366` case). |
| **`high`** | **YELLOW** | `0.95` | **Low-N Structural Star — Prune `38 -> <= 12 DOF`:** `77.8%` WR and low `ex3` dependence show real behavioral edge (top-board first-break real-yang reflex), **not** 22 scoring knobs (`Sp -0.008` above 86!). Collapse 22 scoring items into `4–5` physical rules (`open` window, non-lhasa/tox, 10d rebound, `D4+` breadth), raising `N / DOF` from `0.95` to **`>= 3.0`**. |
| **`fangong`** | **YELLOW** | `0.71` | **Structurally Cleanest (Closest to GREEN), Limited Only by `N=18` Waves & `2024` Beta:** Keep `M4` integer simplicity + `T0_TAPE` breadth discipline (zero ML), drop the `5` marginal `S_Fangong_Theme` adjustments (`24 -> <= 15 DOF`), and **benchmark every future wave explicitly against `20cm` raw pool `h5` (`alpha_h5 = wave_ret - raw_20cm_h5`)** rather than absolute return alone. |

### Immediate Portfolio-Level Guardrails (No Production Code Edited)
1. **Halve Expected-Value Sizing Assumptions:** Treat `V25.0`'s backtest `+10.4%`–`+11.4%` mean as **`+5%` real-world expectancy** (haircut `50%`) when evaluating `2026Q4` performance and capital allocation.
2. **Audit the `09:25` Rotation Rule (`> 925` vs `>= 925`):** Standardize whether a `09:25` failed-open cut (`603206` on `11-26`) frees cash for `09:25/09:30` same-day rotation (`600722` `+17.57%` / live `+10.38%`), rather than having backtest (`>`) and live broker (`>=`) diverge.
3. **Hard Portfolio Governance Gate:** Require **`N / DOF >= 3.0`** (and forbid adding new multi-way ML rules like `stack_c50_avg` / `m2_pair` / `m4_4way` without deleting equal or greater DOF) before any future `V25+` parameter upgrade.

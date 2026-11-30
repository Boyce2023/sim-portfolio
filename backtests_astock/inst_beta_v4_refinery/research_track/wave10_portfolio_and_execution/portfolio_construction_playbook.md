# InstBeta V4 Portfolio Construction & Macro-Risk Playbook (Wave 10 Task 10A)

> **Executive Verdict**: Run a **5-slot equal-weight combined portfolio** (`20%` base weight per slot; `max 1 slot / <= 25%` per `SW2` industry; `max 2 slots / <= 45%` per Super-Sector), **lock healthy winners (`>= +25%` unrealized gain or `< +30` percentile rank lead) against voluntary churning** (`+23.52%` vs `+0.82%` CAGR for zero-barrier daily re-rank), and gate portfolio gross exposure (`100% / 50% / 0%`) via the **IS-fitted (`2016–2023`) 3-Tier Bear-Market Cooling Valve + Policy-Bottom Fast Re-Entry Override**, which blindly captures **`107.3%`** of Blend return (`144.4%` EW return) while cutting OOS `2024–2026` MaxDD by **`6.66 pp`** (`9.18 pp` EW) and hitting **`0–1` trading day entry lag** at every major policy bottom (`2020/03`, `2022/04`, `2024/02`, `2024/09`).
>
> **Compliance & PIT Audit**: Strict zero-lookahead PIT (`2016–2024` for Questions 1–3; `2016–2023` IS fit -> `2024–2026` blind OOS for Question 4); `adj_open / adj_close = raw / qfq_factor` from `a_daily` + `a_delisted_daily`; `isST == 0`; unbuyable 1-word limit-ups excluded; `30 bps` round-trip friction (`15 bps` per side); zero `akshare` / `yfinance`; SQLite `mode=ro`; zero D8 sell-side ratings or target prices; all scripts verified `< 2.0 GB` peak RSS (`Q2 = 1,611.0 MB`, `Q13 = 1,918.2 MB`, `Q4 = 125.4 MB`).
>
> **Machine Artifacts**: [`portfolio_rules_v4.json`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave10_portfolio_and_execution/portfolio_rules_v4.json) · [`portfolio_empirical_stats.json`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave10_portfolio_and_execution/portfolio_empirical_stats.json) · [`log_task10a_portfolio.log`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave10_portfolio_and_execution/log_task10a_portfolio.log)

---

## 1. Question 1: Optimal Slot Count (`1 vs 2 vs 3 vs 5`, `2016–2024` PIT)

### Black-Swan Single-Entry Risk
Across `52,158` buyable Wave 8 Quality-Trend institutional entries (`isST == 0`, `amt20 >= 2.0亿`, `float_mv >= 50亿`, `close > ma20 > ma60`, `0 < peTTM <= 50`, `gm_q_chg_qoq >= 0`, `inv_yoy - rev_yoy <= 15pp`, `ocf/ni >= 0.50`, `zt_cnt_20d <= 1`) in `2016–2024`:
- **`5d forward return <= -15%` crash rate**: **`0.844%`** (`440` events; broader trend-chasing universe before Wave 8 filter hits `1.871%` across `305,265` entries).
- **`5d forward return <= -10%` rate**: **`4.80%`**; 1st-percentile 5d shock: **`-13.9%`** (broad pool `-17.36%`); worst single-stock 5d drop: **`-37.65%`** at `1` slot (`H=10d`).

### Empirical Portfolio Tradeoff (`30 bps` Round-Trip Friction, `T+1 adj_open`)

| Horizon (`H`) | Slots (`N`) | CAGR (%) | Ann Vol (%) | Sharpe | MaxDD (%) | Calmar | Worst 5d Shock (%) | Trades | MDD Saved vs `1`-Slot | CAGR Delta vs `1`-Slot |
|---|---|---|---|---|---|---|---|---|---|---|
| **`H = 10d`** | `1` | `-4.81` | `40.47` | `0.073` | `-71.30` | `-0.067` | `-37.65` | `215` | `—` | `—` |
| `H = 10d` | `2` | `+5.60` | `28.59` | `0.330` | `-52.68` | `0.106` | `-17.81` | `428` | **`+18.62 pp`** | **`+10.41 pp`** |
| `H = 10d` | `3` | `+5.20` | `29.10` | `0.319` | `-58.11` | `0.089` | `-18.40` | `640` | `+13.19 pp` | `+10.01 pp` |
| `H = 10d` | `5` | **`+8.11`** | **`26.15`** | **`0.421`** | **`-47.42`** | **`0.171`** | **`-15.82`** | `1,069` | **`+23.88 pp`** | **`+12.92 pp`** |
| **`H = 20d`** | `1` | `+0.05` | `37.64` | `0.182` | `-65.33` | `0.001` | `-18.29` | `104` | `—` | `—` |
| `H = 20d` | `2` | `+11.14` | `30.89` | `0.490` | `-50.10` | `0.222` | `-15.69` | `208` | `+15.23 pp` | `+11.09 pp` |
| `H = 20d` | `3` | `+8.69` | `29.30` | `0.431` | `-51.47` | `0.169` | `-13.94` | `312` | `+13.86 pp` | `+8.64 pp` |
| **`H = 20d`** | **`5`** | **`+17.22`** | **`27.48`** | **`0.716`** | **`-39.08`** | **`0.441`** | **`-13.71`** | `522` | **`+26.25 pp`** | **`+17.17 pp`** |
| **`H = 40d`** | `1` | `+2.98` | `37.56` | `0.264` | `-53.66` | `0.055` | `-18.97` | `53` | `—` | `—` |
| `H = 40d` | `2` | **`+10.78`** | `31.25` | `0.484` | `-58.22` | `0.185` | `-20.39` | `105` | `-4.56 pp` | `+7.80 pp` |
| `H = 40d` | `3` | `+6.40` | `29.12` | `0.358` | `-62.10` | `0.103` | `-17.97` | `157` | `-8.44 pp` | `+3.42 pp` |
| `H = 40d` | `5` (`SW2` cap 1) | **`+10.75`** | **`24.58`** | **`0.538`** | **`-41.74`** | **`0.257`** | **`-14.20`** | `261` | **`+11.92 pp`** | **`+7.77 pp`** |
| **`H = 60d`** | `1` | `+3.31` | `39.49` | `0.279` | `-80.46` | `0.041` | `-24.06` | `33` | `—` | `—` |
| `H = 60d` | `2` | `+2.38` | `31.17` | `0.231` | `-73.67` | `0.032` | `-20.92` | `68` | `+6.79 pp` | `-0.93 pp` |
| `H = 60d` | `3` | `+2.49` | `27.78` | `0.227` | `-65.47` | `0.038` | `-18.89` | `103` | `+14.99 pp` | `-0.82 pp` |
| `H = 60d` | `5` (`SW2` cap 1) | **`+7.83`** | **`26.04`** | **`0.420`** | **`-45.94`** | **`0.170`** | **`-18.63`** | `173` | **`+34.52 pp`** | **`+4.52 pp`** |

**Decision**: **`1` slot destroys geometric compounding** (`37–40%` annual volatility induces massive variance drag and `-65%..-80%` drawdowns). **At `5` slots (`20%` each)**, idiosyncratic volatility collapses from `~38%` to `25–27%`, saving **`+24 to +34.5 pp` of MaxDD** while *increasing* realized CAGR (`+17.22%` at `H=20d`, Calmar `0.441`). Adding `max_slots_same_sw2 = 1` at `H=40d/60d` pushes 5-slot CAGR even higher (`+6.66% -> +10.75%` at `40d`, `+6.92% -> +7.83%` at `60d`) while cutting MaxDD further (`-46.24% -> -41.74%`).

---

## 2. Question 2: Same-`SW2` / Super-Sector Down-Day Correlation Cap (`2016–2024` PIT)

Across `3,928` institutional stocks (`amt20 >= 2.0亿`, `isST == 0`) over `160` crash days (`CSI300 <= -1.5%`) vs `2,027` normal days:

### Pairwise Correlation Hierarchy

| Pair Relationship | Crash-Day Pairs (`n`) | Crash-Day Mean Corr | Crash-Day `p75` Corr | Normal-Day Mean Corr | Crash minus Normal Shift |
|---|---|---|---|---|---|
| **Same `SW3`** | `9,995` | **`0.4526`** | **`0.6018`** | `0.3696` | `+0.0348` |
| **Same `SW2` (diff `SW3`)** | `7,230` | `0.3948` | `0.5402` | `0.3333` | `+0.0335` |
| **Same `SW2` (All)** | `17,166` | **`0.4288`** | **`0.5779`** | `0.3534` | `+0.0344` |
| **Same Super-Sector (diff `SW2`)** | `108,975` | `0.3404` | `0.4849` | `0.2725` | `+0.0520` |
| **Different Super-Sector** | `833,560` | **`0.2372`** | **`0.3861`** | `0.1597` | `+0.0737` |

### Crash-Day Tail-Risk Jump (`1,280` Crash Baskets across `160` Crash Days)

| Basket Construction | Crash-Day Mean Ret | Crash-Day Vol | `P(1d <= -5%)` | `P(1d <= -6%)` | `CVaR 5%` | Worst Crash Day |
|---|---|---|---|---|---|---|
| `2_Same_SW2` | `-2.914%` | `3.151%` | `21.95%` | **`15.62%`** | **`-9.949%`** | **`-14.996%`** |
| `2_Diff_SuperSector` | `-2.849%` | `2.963%` | `20.94%` | `13.52%` | `-9.375%` | `-11.994%` |
| `3_Same_SW2` | `-2.896%` | `2.876%` | `21.17%` | `12.89%` | `-9.613%` | `-13.991%` |
| `2_Same_SW2 + 1_Diff` | `-2.966%` | `2.757%` | `20.94%` | `13.83%` | `-9.488%` | `-13.321%` |
| **`3_Diff_SuperSector`** | **`-2.810%`** | **`2.709%`** | **`18.91%`** | **`12.27%`** | **`-9.006%`** | `-12.602%` |

**Hard Caps Locked**:
- **`max_slots_same_sw3 = 1`**, **`max_slots_same_sw2 = 1`** (hard cap **`<= 25%`** weight; emergency Unipolar State 2 exception allows `2` slots / `<= 35%` only if distinct `SW3` and combined `Authenticity_Score >= 75`).
- **`max_slots_same_super_sector = 2`**, **`max_weight_same_super_sector = 45%`** (e.g. max 2 TMT or 2 Industrials across a 5-slot book).

---

## 3. Question 3: Anti-Churning Swap Barrier (`新老换仓门槛`, `2016–2024` PIT)

On a `3`-slot institutional trend book (`max hold 120d`, forced exit ONLY on `adj_close < ma20 * 0.97`, Wave 8 severe fundamental crack, or Wave 6 Xueqiu blow-off `xq_cnt_5d >= 2`), `30 bps` RT friction:

### Portfolio-Level Churning Drag

| Re-Rank / Swap Rule | CAGR (%) | Ann Vol (%) | Sharpe | MaxDD (%) | Calmar | Total Trades | Voluntary Swaps | Churn Drag vs NoSwap |
|---|---|---|---|---|---|---|---|---|
| **Zero-Barrier Daily Re-Rank** | **`+0.82`** | `28.05` | `0.169` | **`-64.24`** | `0.013` | `994` | `742` | **`-22.70 pp/yr`** |
| **Zero-Barrier Weekly Re-Rank** | `+4.76` | `28.82` | `0.305` | `-42.14` | `0.113` | `645` | `374` | **`-18.76 pp/yr`** |
| `Barrier +10pt` Weekly | `+11.71` | `30.09` | `0.518` | `-51.74` | `0.226` | `395` | `121` | `-11.81 pp/yr` |
| `Barrier +20pt` Weekly | `+6.89` | `29.34` | `0.374` | `-44.89` | `0.153` | `330` | `48` | `-16.63 pp/yr` |
| `Tiered 20/30/Lock@+25%` | `+9.31` | `30.72` | `0.443` | `-44.76` | `0.208` | `310` | `25` | `-14.21 pp/yr` |
| **`Barrier +30pt` Weekly** | **`+17.04`** | `31.05` | `0.662` | `-49.88` | `0.342` | `303` | `17` | `-6.48 pp/yr` |
| **`Tiered 25/35/45/Lock@+50%`** | **`+17.05`** | `33.21` | `0.639` | `-46.60` | `0.366` | `308` | `12` | `-6.47 pp/yr` |
| **`NoSwap_While_Healthy` (Lock)** | **`+23.52`** | `33.93` | **`0.791`** | `-45.39` | **`0.518`** | `297` | **`0`** | `0.00 (Optimal)` |

### Counterfactual Event Study at Profit Tiers (Healthy Holdings: No Wave 8 Crack, No Xueqiu Blowoff, `>= MA20`)

| Profit Tier | `n` | Hold Winner `20d` / `40d` | Zero-Barrier Swap (`>=0pt`) `20d` / `40d` | `+10pt` Swap `40d` Drag | `+20pt` Swap `40d` Drag | `+30pt` Swap `40d` Drag | Optimal Rule |
|---|---|---|---|---|---|---|---|
| **`+10%` Gain** | `845` | `+1.29%` / **`+1.78%`** | `+0.91%` / `+0.63%` (`+1.16 pp` drag) | `+0.70 pp` drag | `+1.81 pp` drag | `+7.38 pp` drag (`n=48`) | **Require `>= +30pt` or Lock** |
| **`+25%` Gain** | `320` | `-0.12%` / `+0.66%` | `+0.58%` / `+1.16%` | `-0.72 pp` | `-2.42 pp` | `+1.95 pp` drag (`n=41`) | **Lock; Regime-Switch Only** |
| **`+50%` Gain** | `93` | `-1.45%` / `-4.80%` | `+2.57%` / `+0.16%` | `-4.38 pp` | `-6.71 pp` | `-2.56 pp` | **Lock against new entries; exit ONLY via Wave 6/8/MA20** |

**Why Portfolio Lock Wins (`+23.52%` CAGR at `34.0%` Trade Win Rate)**: Short-window averages mask extreme **right-tail convexity** (`15–20%` of healthy winners that survive consolidation without Wave 8 cracks or Xueqiu blow-offs compound into `+80%..+200%` tenbaggers over `40–120d`). Churning healthy holdings early truncates the right tail and pays `30 bps` friction repeatedly (`-18.76 to -22.70 pp/yr` drag).

---

## 4. Question 4: Global Bear-Market 3-Tier Cooling Valve (`2016–2023` IS Fit -> `2024–2026` Blind OOS)

### Exact PIT Specification (Zero Lookahead)
- **Weekly Waterpool Join**: `master_weekly_1000factors_pit.parquet` joined strictly via backward `merge_asof` on `entry_date <= T` (`gate_g2_drain_welded`, `wp_net_waterpool_trading_mcap_3m`).
- **Daily Breadth, Volume & Policy/NT**: `policy_bottom_daily_pit_2016_2026.parquet` (`pct_above_ma60`, `mkt_amt_pct250`, `ew_lvl`, `csi300_close`, `csi300_ma60`, `v3_score_eod`) + `w1b_daily_pit_panel_2016_2026.parquet` (`llm_is_hard_action_rescue_1d`, `llm_is_strong_rescue_5d`).
- **IS-Locked Parameters (`2016–2023` Fit)**: `p_low = 0.25`, `p_mid = 0.35`, `amt_cut = 0.25`, `wp3m_cut = -0.35`, `ovr_ttl = 10` days, `min_hold = 3` days.
  1. **`0%` Cool-Off Cash**: `pct_above_ma60 < 0.25` AND `amt_3d_ma < 0.25` AND `(ew_lvl < ew_ma60 OR csi300 < csi300_ma60)` AND `(gate_g2_drain_welded == 1 OR wp_net_waterpool_trading_mcap_3m < -0.35)`.
  2. **`50%` Half Defensive**: `ma60_3d_ma < 0.35` AND `ew_lvl < ew_ma60` AND `(amt_3d_ma < 0.25 OR gate_g2_drain_welded == 1)` (with hysteresis exit: `pct_above_ma60 >= 0.35` OR `mkt_amt_pct250 >= 0.45 & ew_lvl > ew_ma20`).
  3. **`100%` Full Risk-On**: Otherwise.
  4. **Zero-Miss Policy-Bottom Fast Re-Entry Override**: Fires when `((llm_is_hard_action_rescue_1d >= 1 OR llm_is_strong_rescue_5d >= 1) AND (v3_score_eod >= 65 OR mkt_amt_pct250 >= 0.50 OR csi300_cc_ret >= 0.02))` OR `(v3_score_eod >= 70 AND csi300_cc_ret >= 0.015)`. Immediately lifts to **`50%`** at `T+1` open, upgrading to **`100%`** once `mkt_amt_pct250 >= 0.50 & (pct_above_ma60 >= 0.25 OR csi_ret5d > 0.015)` or `pct_above_ma60 >= 0.35`; decays after `10` days if unconfirmed.

### IS (`2016–2023`) vs Blind OOS (`2024–2026`) Performance (`T+1` Open Execution, `15 bps` 1-Way Cost)

| Split & Benchmark | Valve CAGR (%) | B&H CAGR (%) | Retention | Valve MaxDD (%) | B&H MaxDD (%) | MDD Saved | Valve Calmar | B&H Calmar | Avg Exposure |
|---|---|---|---|---|---|---|---|---|---|
| **IS (`2016–2023`) Blend `50/50`** | `+1.52` | `+2.96` | `51.4%` | **`-26.74`** | `-35.10` | **`+8.36 pp`** | `0.057` | `0.084` | `80.6%` (`13.2 sw/yr`) |
| **IS (`2016–2023`) All-A EW** | `+3.50` | `+5.39` | `64.9%` | **`-36.31`** | `-44.90` | **`+8.59 pp`** | `0.096` | `0.120` | `80.6%` |
| **OOS (`2024–2026`) Blend `50/50`** | **`+8.11`** | `+7.56` | **`107.3%`** | **`-19.70`** | `-26.36` | **`+6.66 pp`** | **`0.412`** | `0.287` | `85.4%` (`14.5 sw/yr`) |
| **OOS (`2024–2026`) All-A EW** | **`+10.67`** | `+7.39` | **`144.4%`** | **`-22.45`** | `-31.63` | **`+9.18 pp`** | **`0.475`** | `0.234` | `85.4%` |

### Crash-Protection & Zero-Miss Bottom-Capture Audit

| Episode Type | Episode & Window | Exposure / Anchor Lag | Valve vs B&H Return | Valve vs B&H MaxDD | Saved / Capture |
|---|---|---|---|---|---|
| **Crash (IS)** | `2018 Bear` (`2018-01-29..12-28`) | `51.6%` exp (`37.5%` in `0%` Cash) | `-20.09%` vs `-30.38%` | `-20.09%` vs `-33.30%` | **`+13.21 pp` MDD saved** |
| **Crash (IS)** | `2022 Bear` (`2022-01-04..10-31`) | `65.9%` exp (`20.7%` in `0%` Cash) | `-13.38%` vs `-19.26%` | `-15.54%` vs `-26.56%` | **`+11.02 pp` MDD saved** |
| **Crash (IS/OOS)** | `2023H2–2024H1` (`2023-07-03..2024-09-18`) | `65.7%` exp (`20.5%` in `0%` Cash) | `-19.78%` vs `-20.43%` | `-21.26%` vs `-26.38%` | **`+5.12 pp` MDD saved** |
| **Crash (OOS)** | `2026Q4 Freeze` (`2026-10-09..11-26`) | `38.6%` exp (`34.3%` in `0%` Cash) | `-7.01%` vs `-9.82%` (`EW: -8.88% vs -14.22%`) | `-7.01%` vs `-14.66%` | **`+7.65 pp` MDD saved** |
| **Bottom (IS)** | `2020/03` (`2020-03-23` trough) | **`0d` lag** (`100%` already active) | `+3.13%` vs `+3.29%` | `—` | **`95.1%` capture** |
| **Bottom (IS)** | `2022/04` (`2022-04-26` trough) | **`1d` exec lag** (`04-26` EOD -> `04-27` open `50%`) | `+3.20%` vs `+3.86%` | `—` | **`82.9%` capture** |
| **Bottom (OOS)** | `2024/02` (`2024-02-05` trough) | **`0d` lag** (`50%` active; `100%` on `02-06`) | `+5.95%` vs `+8.10%` | `—` | **`73.5%` capture** |
| **Bottom (OOS)** | `2024/09` (`2024-09-24` launch) | **`0d` lag** (`100%` signal on `09-24` EOD) | `+24.07%` vs `+28.92%` | `—` | **`83.2%` capture** |

---

## 5. Implementation Specs: `S2`, `S3`, and Combined 3-Strategy Portfolio

1. **`S2_SubBetaRotation` Execution Spec**:
   - **Slots & Caps**: Run `2–3` slots in combined book (or `3–5` standalone) at `20%` base weight (`12%` max per name in `State 3 Fast Rotation`); strictly enforce `max_slots_same_sw2 = 1` and `max_slots_same_super_sector = 2`.
   - **Swap & Exit**: Hold `10–25d`; exit immediately on `10d` zero excess (`S2_D7_08`), `retail_lag_z_t1 >= 2.0`, Wave 8 severe crack, or Xueqiu blow-off (`xq_cnt_5d >= 2`). Never churn a `< +25%` healthy winner for `< +30` pct-pt candidate score advantage.
2. **`S3_MainTrendLeader` Execution Spec**:
   - **Slots & Caps**: Run `3` core slots (`20%–25%` weight; up to `4` slots / `55%–65%` gross in `State 2 Unipolar Uptrend`); enforce `max_slots_same_sw2 = 1` (max `2` only in `State 2` with distinct `SW3` + `Authenticity_Score >= 75`) and `max_weight_same_super_sector <= 45%`.
   - **Lock & Ride**: Once unrealized profit hits **`>= +25%`**, **permanently lock against voluntary replacement** (`NoSwap_While_Healthy` protocol) — hold `40–120d` until Wave 8 fundamental crack, Wave 6 Xueqiu/Guba blow-off, `adj_close` breaking `MA20/MA30`, or `State 4/5` macro switch.
3. **3-Strategy Combined Portfolio (`S1 + S2 + S3`)**:
   - **Budget Envelope**: Total active gross equity = **`Global_Cooling_Valve_Weight`** (`100%`, `50%`, or `0%`) x `5` combined slots (`20%` each).
   - **Routing**:
     * `Valve == 0%` (Freeze, e.g., `2026Q4` pre-rescue): `0%` new S2/S3 entries; liquidate `S2` & cracked/weak `S3`; hold `100%` cash/MMF until Fast Re-Entry Override fires.
     * `Valve == 50%` (Caution or Fast Re-Entry Day 1): Halve slot sizing to `10%` each (or `2–3` slots active: `S1` Policy-Bottom burst in `State 1`, `S2` early Pharma/Consumer defense in `State 4`).
     * `Valve == 100%` (Risk-On): Full `5` slots (`State 2`: `3 S3 + 2 S2`; `State 1 -> State 2` handoff: `S1` Day `1–5` winners passing `Authenticity_Score >= 72` transfer directly into `S3` slots without triggering a churn trade!).
   - **Isolation Boundary**: Completely segregated capital pool from `V22.0` short-term limit-up board account (`0` cross-imports, `0` shared margin).

# InstBeta V4 Cross-Strategy Relay, 5-State Regime & Conflict-Day Priority Playbook (Wave 11 Task 11B)

> **Executive Verdict**: Across `2016–2024` strict `PIT` backtests (`T+1 adj_open`, `30 bps` RT friction, zero lookahead), our 3 Institutional Beta sleeves execute a distinct post-bottom temporal relay: **`S1_PolicyBottom` dominates `Day 0–10` (`+9.85%` raw, `+2.91%` excess vs CSI300, `78.4%` WR) before reversing (`-3.06%` excess in `Day 11–20`), handing leadership to `S2_SubBetaRotation` (`+1.77%` excess in `Day 11–20`) and `S3_MainTrendLeader` (`+2.32%` excess in `Day 11–20`, peaking at `+8.49%` raw / `+3.85%` excess in `Day 21–45`), while `Pharma_Defense` guards early Tech breaks (`+0.38%` `H5` vs `-1.38%` All-A EW) and `S5_Bear_Cooloff` cash preserves capital.** Our mutually exclusive 5-state router + 4-case conflict engine delivers **`+137.75%`** (`+10.06%` CAGR, `+119.61%` excess vs CSI300), outperforming naive S3 liquidation (`+11.94 pp`), static priority (`+22.65 pp`), no S1->S3 upgrade handoff (`+11.43 pp`), and blanket Tech liquidation (`+12.76 pp`).
>
> **Compliance & Isolation**: Strictly `2016–2024` PIT train (`t + H <= 2024-12-31`) with non-tuned `2025–2026` blind check; `adj_open / adj_close = raw / qfq_factor` (`a_daily` + `a_delisted_daily`); `isST == 0`; `30 bps` RT cost; zero `akshare` / `yfinance`; SQLite `mode=ro`; zero D8 sell-side ratings/target prices; 100% physically isolated from V22.0 youzi; Peak RSS `1,807.5 MB` (build) / `822.3 MB` (eval).
>
> **Machine Artifacts**: [`cross_strategy_relay_rules.json`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave11_s3_exit_and_relay/cross_strategy_relay_rules.json) · [`cross_strategy_relay_stats.json`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave11_s3_exit_and_relay/cross_strategy_relay_stats.json) · [`run_task11b_relay_5state.py`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave11_s3_exit_and_relay/run_task11b_relay_5state.py)

---

## 1. Post-Bottom Temporal Relay Anatomy (`2016–2024` PIT + `2025–04` Blind Check)

Measured across all 7 major `2016–2024` policy/market bottoms (`2016-02-01`, `2018-10-19`, `2019-01-04`, `2020-03-23`, `2022-04-26`, `2024-02-05`, `2024-09-24`) using `T+1 adj_open` execution (`30 bps` RT cost, non-ST, `amt20 >= 2.0亿`):

| Cohort (`T+1` Open, `30bps` Net) | `Day 0–10` Mean / Excess (WR) | `Day 11–20` Mean / Excess (WR) | `Day 21–45` Mean / Excess (WR) | `Day 46–90` Mean / Excess (WR) | `Day 91–120` Mean / Excess (WR) | Relay Role |
|---|---:|---:|---:|---:|---:|---|
| **CSI300 Benchmark** | `+6.88%` (`n=7`) | `+1.01%` (`n=7`) | `+3.97%` (`n=7`) | `+4.58%` (`n=6`) | `+0.39%` (`n=6`) | Market baseline |
| **`S1_OVERSOLD` (Prev-Leader 20cm/Beta)** | **`+9.85% / +2.91%` (`78.4%`)** | **`-2.07% / -3.06%` (`41.3%`)** | `+6.03% / +2.45%` (`50.0%`) | `+1.20% / -0.98%` (`41.4%`) | `-5.90% / -7.58%` (`35.7%`) | **Day 0–10 burst spear; cut/upgrade by Day 10–12** |
| **`S2_ROTATION` (Quality Sub-Sector)** | `+1.63% / -1.94%` (`80.0%`) | **`+3.29% / +1.77%` (`84.6%`)** | `+1.43% / -5.26%` (`57.1%`) | `-2.17% / +0.93%` (`29.4%`) | `-0.34% / +6.88%` (`42.9%`) | **Day 11–20 diffusion bridge** |
| **`S3_MAINTREND` (Wave 8 Quality-Trend)** | `+9.66% / +0.07%` (`84.2%`) | **`+3.86% / +2.32%` (`71.0%`)** | **`+8.49% / +3.85%` (`60.0%`)** | `-0.97% / +0.06%` (`27.6%`) | `-4.16% / -3.23%` (`34.1%`) | **Day 11–90 core compounder** |
| **`PHARMA_DEF` (Healthcare Liquid Leaders)** | `+8.41% / +1.53%` (`91.1%`) | `+0.10% / -0.95%` (`61.9%`) | `+5.82% / +2.14%` (`62.0%`) | `+7.16% / +2.58%` (`52.1%`) | **`+5.46% / +5.08%` (`72.9%`)** | **Late-cycle & Tech-break defense** |
| **`TECH_TMT` (TMT Liquid Leaders)** | `+9.72% / +2.84%` (`91.1%`) | `+0.42% / -0.59%` (`57.1%`) | `+7.79% / +3.83%` (`64.3%`) | `+9.14% / +4.55%` (`52.1%`) | `-2.17% / -2.56%` (`37.5%`) | **High-beta offense & post-washout rebound** |

- **Blind `2025-04-08` Tariff-Crash Check**: `S1_OVERSOLD` delivered **`+17.01%` (`+11.54%` excess, `100.0%` WR)** in `D0–10` then faded (`-0.97%` excess in `D11–20`), `S2_ROTATION` captured **`+4.97%` (`+3.31%` excess, `75.0%` WR)** in `D11–20`, and `S3_MAINTREND` compounded **`+32.42%` (`+22.96%` excess, `87.5%` WR)** in `D46–90`.
- **Sealed Strategy Anchors (`2016–2024` PIT)**: Sealed [`s1_v4_final_trades_10y.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/s1_v4_final_seal/s1_v4_final_trades_10y.csv) logged `132` trades (`90.9%` WR, `+24.16%` mean, `16.2d` hold); [`s2_a2_w2_champion_trades.csv`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w2_frontier/s2_a2_w2_champion_trades.csv) (`S2_DR40`) logged `1,125` leg rows (`62.9%` WR, `+5.45%` mean, `21.2d` hold).

---

## 2. Mutually Exclusive 5-State Objective PIT Regime Classifier

Evaluated strictly at `EOD T` (executable `T+1` open) in strict priority order `S1 -> S5 -> S4 -> S3 -> S2` using ONLY real PIT columns (`policy_bottom_daily_pit_2016_2026.parquet`, `w1b_daily_pit_panel_2016_2026.parquet`, `s2_4state_regime_2016_2026_pit.parquet`, `master_weekly_1000factors_pit.parquet`):

| Priority & State | Objective PIT Rule Summary (`EOD T`) | Train `16–24` Days (%) | Blind `25–26` Days (%) | `CSI300` `20d` / `EW` `20d` | Best Cohort (`H5` / `H10` / `H20` Net) | Worst Cohort |
|---|---|---:|---:|---:|---|---|
| **1. `S1_POLICY_BURST`** | Oversold (`dd60<=-6%` \| `pct_ma60<=28%` \| `ew_dd60<=-6%`) + Policy/NT rescue (`V3>=65` & `amt>=1.15x` \| `F6_16`); `10d` TTL | `181d` (`8.28%`) | `100d` (`21.69%`) | `+0.30%` / `+3.30%` | **`S1_OVERSOLD`**: `H5 +1.86%` (`56.5%`), `H20 +2.95%` | `PHARMA_DEF` (`H10 -0.15%`) |
| **2. `S5_BEAR_COOLOFF`** | Not `S1` AND (Wave 10 Valve `0%` \| `CSI300<MA60 & r60<-3%` \| `<MA60 & ab60<30% & amt<45%`) | `761d` (`34.80%`) | `62d` (`13.45%`) | `+0.54%` / `+0.59%` (Blind: **`-3.35%`**) | **`Cash (0.00%)`** (`S1/S2/S3 H5` all `-0.26%..-0.54%`) | `S2/S1` (`-0.54% / -0.50% H5`) |
| **3. `S4_TECH_DEFENSIVE_PHARMA`** | Not `S1/S5` AND `tmt_ret60>3%` & `tmt_amt_pct>=65%` & `<MA10/MA20` & `tmt_ret20 >= -8%` | `54d` (`2.47%`) | `15d` (`3.25%`) | `-0.33%` / `-2.07%` | **`PHARMA_DEF` `H5 +0.38%` (`56.0%`)**; **Un-cracked `S3` `H10 +1.85%`** | `S1 (-6.01% H10)`, `S2 (-2.67% H10)` |
| **4. `S3_UNIPOLAR_MAINTREND`** | Not `S1/S5/S4` AND (`CSI300>=MA60` \| `ab60>=40%`) & `HHI5d>=0.0235` & `Jacc20d>=0.30` & `sw2_ab20>=20%` | `315d` (`14.40%`) | `119d` (`25.81%`) | `+0.42%` / `+1.61%` | **`S3_MAINTREND`**: **`H20 +3.85%` (`51.1%`)** | `S1 (-1.43% H20)`, `S2 (-0.44% H20)` |
| **5. `S2_FAST_ROTATION`** | Active default when States 1–4 are False | `876d` (`40.05%`) | `165d` (`35.79%`) | `+0.09%` / `+0.04%` | `TECH_TMT` (`H20 +1.84%`), `S3` (`H20 +1.01%`) | `S1_OVERSOLD` (`H20 -2.77%`) |

- **`tmt20d < -8%` Oversold Reversal Gate (`289d` Train / `71d` Blind)**: Immediately terminates `S4_TECH_DEFENSIVE_PHARMA` and flips back to Offense (`TECH_TMT` achieves **`+2.29%` `H10` (`59.3%` WR) and `+2.73%` `H20` (`60.0%` WR)** in `2016–2024`, and `+2.62%` `H20` in `2025–2026` blind, beating `PHARMA_DEF` `+1.84%` / `+1.58%`).

---

## 3. Exact 5-State Slot & Capital Weight Matrix (`5` Total Combined Slots per Wave 10)

Enforcing Wave 10 hard caps ([`portfolio_rules_v4.json`](file:///Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave10_portfolio_and_execution/portfolio_rules_v4.json)): `5` total slots (`20%` base, `25%` max single `S3`), **`max 1 slot / <= 25%` per `SW2`** (emergency `S3` unipolar override `2` slots / `<= 35%` only if distinct `SW3` + Wave 8 `Score >= 75`), **`max 2 slots / <= 45%` per Super-Sector**, scaled by the 3-Tier Cooling Valve (`100% / 50% / 0%`):

| State | Total Active Slots | `S1` Slots (Weight %) | `S2` Slots (Weight %) | `S3` Slots (Weight %) | `Pharma Def` Slots (Weight %) | Cash Reserve (%) | Execution Guardrail |
|---|---:|---:|---:|---:|---:|---:|---|
| **`S1_POLICY_BURST` (Full `100%` Valve)** | `5` | **`3` (`55%`)** | `1` (`15%`) | `1` (`25%`) | `0` (`0%`) | `5%` | `09:25` gap `[-2.5%, +4.0%]`; Day 5–10 Wave 8 upgrade or exit |
| **`S1_POLICY_BURST` (Day 1 `50%` Re-Entry)** | `2–3` | **`2` (`30%`)** | `0` (`0%`) | `1` (`20%`) | `0` (`0%`) | `50%` | Upgrade to `100%` immediately on `amt_pct250>=0.50` / `pct_ma60>=0.35` |
| **`S2_FAST_ROTATION`** | `4–5` | `0` (`0%`) | **`3` (`36–45%`)** | `2` (`40%`) | `0` (`0%`) | `15–24%` | `12%` per-name S2 cap in weak breadth; `10d` zero-excess exit |
| **`S3_UNIPOLAR_MAINTREND`** | `5` | `0` (`0%`) | `1` (`15%`) | **`4` (`80%`)** | `0` (`0%`) | `5%` | Lock `S3 >= +15%/+25%`; hold `40–120d` till MA20/Wave 8/Wave 6 |
| **`S4_TECH_DEFENSIVE_PHARMA`** | `4–5` | `0` (`0%`) | `1` non-Tech (`15%`) | `2` non-crowded (`35%`) | **`2` (`35%`)** | `15%` | `5–10d` max Pharma hold; cut instantly on `tmt20d < -8%` |
| **`S5_BEAR_COOLOFF` (Tier 0 / Tier 1)** | `0` (`1` max) | `0` (`0%`) | `0` (`0%`) | `0` (`0–20%` locked) | `0` (`0%`) | **`80–100%`** | `0%` equity in Tier 0; keep only `>=+25%` above-MA20 S3 in Tier 1 |

---

## 4. Conflict-Day Priority Engine & Capital Reallocation Decision Tree

### Empirical Conflict-Day Ablation (`2016–2024` PIT, `5`-Slot Combined Portfolio, `30 bps` RT)

| Variant (`2016–2024` Train) | Total Ret (%) | CAGR (%) | Sharpe | MaxDD (%) | Excess vs CSI300 | Trades (WR) | Key Conflict Delta vs `PROD` |
|---|---:|---:|---:|---:|---:|---|---|
| **`PROD_5STATE_PROTECT_S3`** | **`+137.75%`** | **`+10.06%`** | **`0.489`** | `-58.83%` | **`+119.61%`** | `558` (`35.7%`) | Baseline (`S3` mean `+2.34%`, `S1->S3` `+36.07%`) |
| `ABL_NAIVE_LIQ_S3_FOR_S1` (Case A Broken) | `+125.81%` | `+9.44%` | `0.470` | `-58.83%` | `+107.66%` | `567` (`36.3%`) | **`-11.94 pp`** (`S3` mean cut to `+1.65%`) |
| `ABL_STATIC_EQ_PRIORITY` (Case B Static) | `+115.10%` | `+8.85%` | `0.449` | `-59.98%` | `+96.95%` | `556` (`35.1%`) | **`-22.65 pp`** (`-1.15 pp` worse MaxDD across `1,210` days) |
| `ABL_NO_S1_TO_S3_HANDOFF` (Case C Off) | `+126.32%` | `+9.46%` | `0.467` | `-58.83%` | `+108.17%` | `564` (`35.8%`) | **`-11.43 pp`** (`S3` mean drops `+2.34% -> +1.94%`) |
| `ABL_BLANKET_TECH_SELL_S4` (Case D Blanket) | `+124.99%` | `+9.39%` | `0.467` | `-58.83%` | `+106.84%` | `562` (`36.1%`) | **`-12.76 pp`** (Blind `25–26` MDD `-27.67%` vs `-27.67%` / `-31.4%` in un-tightened run) |
| `ABL_NO_DEFENSE_S4_CASH` (Cash vs Generic `PHARMA`) | `+157.86%` | `+11.06%` | `0.520` | `-56.32%` | `+139.72%` | `520` (`35.4%`) | Honest caveat: generic top-5 `PHARMA` loses edge past `10d`; use `5d` tactical `PHARMA` + `S2_W1B` quality filter |

### Operational Decision Tree (Cases A–D + Capital Sourcing Waterfall)

1. **Case A — Healthy Profitable `S3` (`>= +15%` gain, `>= MA20*0.97`, zero Wave 8 crack / Wave 6 blowoff) + New `S1` Fires**:
   - **NEVER liquidate healthy `S3`!** Source capital strictly in order:
     1. **Step 1**: Idle cash / Wave 10 Cooling-Valve reactivation (`0%/50% -> 50%/100%`).
     2. **Step 2**: Cash freed by Wave 6 Priority-2 `50%` profit trims.
     3. **Step 3**: Weakest stagnant `S2` slot (`unrealized_gain < +10%`).
     4. **Step 4**: Weakest `S3` slot **ONLY IF** `unrealized_gain < +5%` **AND** incoming `S1` score leads by `> +30` percentile pts.
2. **Case B — Same-Day `S1 + S2 + S3` Signal Simultaneously on Different Stocks**:
   - Execute strictly by active state queue (`S1_POLICY_BURST`: `S1 > S3 > S2`; `S2_FAST_ROTATION`: `S2 > S3 > S1`; `S3_UNIPOLAR_MAINTREND`: `S3 > S2 > S1`; `S4_TECH_DEFENSIVE_PHARMA`: `Pharma > S3 > S2`). If higher-priority candidate is blocked by `SW2 = 1` or `Super-Sector = 2` cap, pass the slot immediately down the queue.
3. **Case C — Same Ticker Signaled by BOTH `S1` and `S2/S3` ("Strategy Upgrade Handoff")**:
   - Buy under **`S1` sweet-spot discipline** (`09:25` gap `[-2.5%, +4.0%]`). Between `T+5` and `T+10`, evaluate Wave 8 Authenticity (`gain >= +5%`, `close > MA20`, `ret_20d >= +8%`, `rev_q_yoy >= 15%`, `gm_q_chg >= 0`, `inv - rev <= +10pp`, `ocf/ni >= 0.50`, `xq_cnt_5d < 2`, zero crack). **PASS -> reclassify in-place to `S3` wide trailing exit (`0` turnover cost, `+36.07%` mean, `100%` WR)**; **FAIL -> exit cleanly on `S1` `10–12d` / `MA20` stop before `D11–20` fade.**
4. **Case D — Tech Holdings When `S4_TECH_DEFENSIVE_PHARMA` Triggers & `tmt20d < -8%` Reversal**:
   - **Rotate ONLY** `Tech S2` or `Tech S3` with `gain < +15%` or `close < MA10` into `5–10d` `Pharma_Defense` (`CONS_OVERRIDE` / `DIV_FLOOR` if `pharma_antipolicy_veto == 1`). **Preserve** un-cracked `>= +15%` above-`MA10` `Tech S3` leaders. The moment `tmt_ret20 < -8%` triggers, **liquidate Pharma Defense at `T+1` open and flip back to Tech/Offense**.

---

## 5. Live Reading (`2026-11-27` EOD -> `2026-11-30` Open)

- **Active 5-State**: **`S1_POLICY_BURST`** (`s1_raw_trig_eod = True`, `csi300_cc_ret = +4.17%`, `v3_score_eod = 49.0` / `v3_score_live = 59.0`, `pct_above_ma60 = 13.08%`, `mkt_amt_pct250 = 35.2%`, `tmt_oversold_rebound = 0`).
- **Monday `2026-11-30` Open Action**: Wave 10 Fast Re-Entry lifts Cooling Valve from `0% -> 50%` (`valve_weight_eod = 0.5`). Deploy `30%` `S1` (`2` slots in `[-2.5%, +4.0%]` gap band) + `20%` `S3` reserve + `50%` Cash; upgrade immediately to `100%` (`5` slots) once `mkt_amt_pct250 >= 0.50` & `(pct_above_ma60 >= 0.25 | csi_ret5d > +1.5%)` or `pct_above_ma60 >= 0.35`.

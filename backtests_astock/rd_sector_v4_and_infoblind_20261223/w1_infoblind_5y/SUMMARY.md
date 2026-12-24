# W1: 5-Year Strict PIT Backtest of 4 Information-Processing Blind Spots

Output dir: `sim-portfolio/backtests_astock/rd_sector_v4_and_infoblind_20261223/w1_infoblind_5y/`
Windows: `Dev1` (`2021-01-01..2024-12-31`, HS300 span `-25.30%`), `Dev2` (`2025-01-01..2025-12-31`, HS300 span `+21.19%`), `OOS` (`2026-01-01..2026-12-14`, HS300 span `-15.25%`), `All5Y` (HS300 span `-24.10%`).
Constraints verified: zero `yfinance`, SQLite `?mode=ro`, explicit parquet `columns=[...]`, strict PIT cutoffs (`<= sig_date` or `< buy_date 09:25:00`), zero look-ahead.

## Executive Verdict

| Blind Spot | Verdict | 1-Line Reason |
|---|---|---|
| 1. E02 Expanded Synonyms + App Fallback | **NO-GO as S5 penalty upgrade** | Fixes coverage (`21.6%->48.5%`, `300308`: `0->0.9669`), but cuts 8 trades (`+1.40%` mean) and lowers `20cm_l4_v11` SS compound (`+16,001%->+14,531%`, vs `NO_E02 +19,098%`). |
| 2. `1to2` LHB `TRADE_ID` 1D-Priority Dedup | **NO-GO as alpha upgrade (low-impact hygiene only)** | SSOT139 flips `1` trade (`0.0%`, `0` under 1D-prio-else-3D); Master703 flips `3` (`-6.54%` mean, `002855 -19.79%`, `000700 +6.70%`). |
| 3. `TOX_EXEMPT_RE` Unification (`1to2`/`2to3`/`s_high`) | **NO-GO for `1to2`; HOLD (low-n) for `2to3`/`s_high`** | `1to2` rescued `RES_JC` (`n=14`) averaged `-3.21%` (WR `14.3%`, worse than remaining true-tox `-1.49%`). `2to3` cache has only `n=1` (`+16.62%`), `s_high` `n=3` (`-0.02%`). |
| 4. `SW2 >= 4B` Siphon Misclassification | **NO-GO (keep hard veto)** | On `L4`, `KPL_NO_OVERLAP` (`n=81`) loses `-4.40%` (SS `-71.05%`), far worse than `KPL_ANY_OVERLAP` (`-0.29%`); on `L1` sole-blocked (`n=508`), every misclassified bucket is negative (`-0.42%` to `-0.73%`). |

## Detailed Scripts & Artifacts

1. `common_w1.py` — Shared D15 metric engine (`calc_d15_metrics`: `n`, `wr_pct`, `mean_pct`, `med_pct`, `ew_dt_mean_pct`, `ss_comp_pct`, `ss_mdd_pct`, `hs300_span_pct`, `ss_excess_hs300_pct`).
2. `t1_e02_synonyms_5y.py` -> `t1_e02_839_signals.csv`, `t1_e02_strategy_splits.csv`, `t1_e02_l4_replay_d15.csv`, `t1_e02_l4_newly_blocked_by_v2fb.csv`.
   - 839 S6.2 signals: `v1>0 = 181 (21.6%)`, `v2_syn>0 = 405 (48.3%, 224 0->pos)`, `v2_fb>0 = 407 (48.5%, 226 0->pos, 20 fallback triggers)`.
   - `300308 中际旭创` (`2023-03-23`, `人工智能`): `e02_v1=0.0 -> e02_v2_fb=0.9669 (光通信收发模块)`.
   - `w3 df_l4` Rank-1 NO_PROMOTE replay (193 days):
     - `NO_E02`: Dev1 `112 / 56.3% / +2.54%`, Dev2 `38 / 68.4% / +4.61%`, OOS `43 / 65.1% / +3.62%`, All5Y `193 / 60.6% / +3.19% / SS +19,098% / MDD -42.53% / Exc +19,122%`.
     - `W1_V1_ALL5Y` (exact match to `STORED_V1_ALL5Y`): Dev2 `35 / 68.6% / +5.00%`, OOS `37 / 64.9% / +3.57%`, All5Y `184 / 60.3% / +3.22% / SS +16,001% / Exc +16,025%`.
     - `W1_V2_FB_ALL5Y`: Dev2 `33 / 69.7% / +5.16%`, OOS `31 / 67.7% / +4.05%`, All5Y `176 / 60.8% / +3.30% / SS +14,531% / Exc +14,556%`.
   - Unfiltered Rank-1 `V2_FB >0 vs ==0` flips sign by regime: Dev1 `+3.80% vs +1.18%`, Dev2 `+0.73% vs +7.15%`, OOS `+2.70% vs +4.91%` (median `+4.93% vs +3.41%`).
   - Across ALL 839 S6.2 signals, `V2_FB >0` (`n=407`) has higher WR (`62.2% vs 59.3%`) but lower mean (`+4.93% vs +6.62%`), strongest gap in `3to4` (`+9.32% vs +16.21%`), `4to5` (`+8.34% vs +12.78%`), `1to2` (`+4.06% vs +6.38%`), `2to3` (`+7.91% vs +10.16%`).
3. `t2_1to2_lhb_dedup_5y.py` -> `t2_1to2_ssot139_lhb_audit.csv`, `t2_1to2_master703_lhb_diff.csv`, `t2_1to2_lhb_d15_comparison.csv`.
   - SSOT 139: `NONE=113, 1D=25, 3D=1, MIX=0`. `bad_old=7, bad_1dc=6, bad_1dp=7`. Only flip: `2024-02-22 002786 银宝山新 (3D, 0.0%)`.
   - Master 703 (`pool_1to2_master_pit.parquet`, `sig_date` mapped via `ssot["prev_all"]`): `NONE=582, 1D=116, 3D=3, MIX=2`. `bad_old=42, bad_1dc=39, bad_1dp=41`. Only 3 flips: `2023-11-23 002855 捷荣技术 (MIX, -19.79%)`, `2024-02-22 002786 银宝山新 (3D, NaN)`, `2025-12-30 000700 模塑科技 (3D, +6.70%)`.
4. `t3_tox_exempt_5y.py` -> `t3_tox_exempt_detail.csv`, `t3_tox_exempt_d15.csv`.
   - `1to2_master703` (`TOX_1TO2_RAW`): 97 raw hits (63 w/ ret, All5Y WR `28.6%`, `-1.81%`, SS `-63.21%`, Exc `-39.11%`).
     - `RES_JC` (`不减持/终止/完成`): 21 raw / 14 w/ ret, Dev1 `3 / 0.0% / -5.89%`, Dev2 `7 / 28.6% / -1.95%`, OOS `4 / 0.0% / -3.40%`, All5Y `14 / 14.3% / -3.21% / SS -37.28% / Exc -13.18%`.
     - `RES_FULL`: All5Y `13 / 23.1% / -3.01% / SS -33.61%`. `STILL_FULL`: All5Y `50 / 30.0% / -1.49% / SS -43.49%`.
   - `2to3_all` (591 rows): 17 raw hits, 9 rescued (all 3 regexes), only `n=1` w/ ret in cache (`Dev1 +16.62%`). W5 `s_2to3_core_tox` cross-check (`n=948`): `NON_EVIL_ALL` (`n=527`) is `-0.92%` (5Y).
   - `s_high` (119 rows): 8 raw hits (6 w/ ret, `-2.63%`); `RES_JC` `3 / 33.3% / -0.02%` (Dev2 only); `RES_FULL` `2 / 50.0% / +0.85%`; `STILL_FULL` `4 / 25.0% / -4.38%`.
5. `t4_sw2_siphon_misclass_5y.py` -> `t4_sw2_siphon_detail.csv`, `t4_sw2_siphon_d15.csv`.
   - `000573 粤宏远A` (`房地产开发`): 7 `streak>=4` days in SFC (`2022-09-07..08`, `2025-01-08..10`, `2026-12-22..23`), `0` blocks inside `w3` historical 20cm pool (note `2026-12-22..23` is post-SSOT cutoff `2026-12-14`).
   - `20cm_l4_v11` (`leader_found=169/173`):
     - `ALL_SW2_GE4`: Dev1 `76 / 27.6% / -2.99%`, Dev2 `57 / 35.1% / -1.48%`, OOS `36 / 47.2% / -1.94%`, All5Y `169 / 34.3% / -2.26% / SS -75.71% / Exc -51.61%`.
     - `KPL_NO_OVERLAP` (`n=81`): Dev1 `-5.65%`, Dev2 `-3.74%`, OOS `-1.95%`, All5Y `-4.40% / SS -71.05% / Exc -46.95%` (vs `KPL_ANY_OVERLAP` `n=88`: `-0.29% / SS +6.55%`).
     - `SOLE_SW2_BLOCKED` (`n=15`): `KPL_NO_OVERLAP` (`n=5`) `-2.89%`, `LEADER_CB_SW2_MISMATCH` (`n=9`) Dev1 `+8.04%` / Dev2 `-10.74%` / OOS `-6.57%` / All5Y `+0.62% / SS -36.66%`.
   - `20cm_l1_lowopen` (`leader_found=590/634`, `SOLE_SW2_BLOCKED` `n=508`):
     - `TOTAL`: All5Y `508 / 38.8% / -0.63% / SS -92.49% / Exc -68.39%`.
     - `KPL_NO_OVERLAP` (`299`): Dev1 `-0.80%`, Dev2 `-1.19%`, OOS `+0.10%`, All5Y `-0.73% / SS -85.31% / Exc -61.21%`.
     - `LEADER_CB_SW2_MISMATCH` (`253`): Dev1 `-0.28%`, Dev2 `-1.57%`, OOS `+0.21%`, All5Y `-0.59% / SS -70.21% / Exc -46.11%`.
     - `MISCLASS_EITHER` (`412`): Dev1 `-0.47%`, Dev2 `-0.99%`, OOS `+0.51%`, All5Y `-0.42% / SS -78.63% / Exc -54.53%`.

## Caveats
- Original quarantined `pool_1to2.pkl` (`rd_factor_decay_2026h2_20261214`) was absent on disk; `t2` and `t3` cleanly used surviving `pool_1to2_master_pit.parquet` (703 rows, `2021-11-15..2026-11-11`). Note this covers the traded/near-miss `1to2` pool rather than every raw un-filtered `1to2` board.
- In `t3`, `2to3_all` cache had `net_ret_080` populated for only `1` of the `9` rescued rows (others were unbuyable/missing return); W5's `global_tox_90d_dissection.csv` (`n=948`) was cited alongside for full-population confirmation.

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage3_is_0_100_design.py — STRICTLY IS (2021-2023) 0-100 Weighted Scorecard Design Lab.
Zero PRE / OOS peeking!
Tests:
1. Single-factor deciles/quantiles & Spearman ICs on:
   - U1: True Monster Press-Abnormal Restart EOD (broad: min_hr10<=0.25, hr10>=0.20, bullish candle >=2%/3.5%)
   - U2: True Monster Broad EOD Union (B1 | B2 | B4 | B5, minimal baseline only)
   - U3: True Monster T+1 Open (B3 ZT / B5 Dip / B1 Low-Vol)
2. Build 5-8 orthogonal factor 0-100 Weighted Scorecards (positive bonuses + negative penalties).
3. Test Score-Bin Monotonicity (<50 / 50-60 / 60-70 / 70-80 / 80-90 / >=90) & High-Score S1/S2/EW in IS (2021-2023).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, load_hub
from _stage3_deep_is_probe import sim_extra_exits
from _stage3_is_deep_scorecard_lab import _has_in_win, build_true_poison_dict
from _wave2_exits import build_sell_helpers, eval_d15_v2

IS_PERIOD = {"IS_21_23": ("2021-01-01", "2023-12-31", None)}


def factor_report(sub: pd.DataFrame, ret_col: str, cols: list[str], title: str) -> None:
    print(f"\n=== {title} (n={len(sub)}, base_mean={sub[ret_col].mean()*100:+.2f}%, wr={(sub[ret_col]>0).mean()*100:.1f}%) ===")
    y = sub[ret_col].to_numpy(float)
    rows = []
    for c in cols:
        if c not in sub.columns:
            continue
        x = sub[c].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 40 or np.std(x[ok]) < 1e-12:
            continue
        rho, pval = spearmanr(x[ok], y[ok])
        xv, yv = x[ok], y[ok]
        uniq = np.unique(xv)
        if len(uniq) <= 2:
            q1 = xv == uniq[0]
            q3 = xv == uniq[-1]
            rows.append((c, int(ok.sum()), rho, pval, float(yv[q1].mean()*100), float(yv[q3].mean()*100), float((yv[q3].mean()-yv[q1].mean())*100)))
        else:
            p25, p50, p75 = np.nanpercentile(xv, [25, 50, 75])
            q_lo = xv <= p25
            q_hi = xv >= p75
            rows.append((c, int(ok.sum()), rho, pval, float(yv[q_lo].mean()*100), float(yv[q_hi].mean()*100), float((yv[q_hi].mean()-yv[q_lo].mean())*100)))
    rows.sort(key=lambda r: abs(r[2]), reverse=True)
    for c, n, rho, pv, m_lo, m_hi, sp in rows[:25]:
        print(f"  {c:22s}: n={n:5d} | IC={rho:+.4f} (p={pv:.4f}) | Q1={m_lo:+6.2f}% vs Q4={m_hi:+6.2f}% | spread={sp:+6.2f}%")


def score_monotone_table(sub: pd.DataFrame, sc_col: str, ret_col: str, title: str, bps: int = 30) -> None:
    c = bps / 10000.0
    bins = [(-999, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 999, ">=90")]
    print(f"\n--- Monotonicity Table: {title} ({ret_col}, {bps}bps) ---")
    for lo, hi, lbl in bins:
        g = sub[(sub[sc_col] >= lo) & (sub[sc_col] < hi)]
        if len(g) == 0:
            print(f"  {lbl:6s}: n=    0")
            continue
        nr = (1.0 + g[ret_col].to_numpy(float)) * (1.0 - c) - 1.0
        wr = float((nr > 0).mean() * 100)
        aw = float(nr[nr > 0].mean()) if (nr > 0).any() else 0.0
        al = float(-nr[nr <= 0].mean()) if (nr <= 0).any() else 0.0
        plr = aw / al if al > 1e-9 else 99.0
        # Also EW day mean
        ew_d = g.groupby("date")[ret_col].mean().to_numpy(float)
        ew_n = (1.0 + ew_d) * (1.0 - c) - 1.0
        print(f"  {lbl:6s}: n={len(g):5d} (days={len(ew_n):3d}) | trade_mean={nr.mean()*100:+6.2f}% | ew_mean={ew_n.mean()*100:+6.2f}% | wr={wr:5.1f}% | plr={plr:5.2f} | med_amt={g['amt_t_yi'].median():5.2f}yi")


def main() -> None:
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    dates, csi = d["dates"], d["csi300_c"]

    df = pd.read_parquet(CACHE_DIR / "v2_candidates_10y.parquet")
    df_is = df[(df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31")].copy()
    tox_true, reg_true = build_true_poison_dict()

    # True poison veto (excludes routine 股票交易风险提示)
    dt_s = pd.to_datetime(df_is["date"])
    d90 = (dt_s - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    d10 = (dt_s - pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d").to_numpy()
    t1_s = pd.to_datetime(df_is["t1_date"])
    t1_d90 = (t1_s - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    t1_d10 = (t1_s - pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d").to_numpy()
    tv_eod = np.zeros(len(df_is), dtype=int)
    tv_t1 = np.zeros(len(df_is), dtype=int)
    c_arr, dt_arr, t1_arr = df_is["code"].to_numpy(), df_is["date"].to_numpy(), df_is["t1_date"].to_numpy()
    for i in range(len(df_is)):
        c6 = str(c_arr[i])
        ta, ra = tox_true.get(c6), reg_true.get(c6)
        tv_eod[i] = int(_has_in_win(ta, d90[i], dt_arr[i] + " 14:55:00") or _has_in_win(ra, d10[i], dt_arr[i] + " 14:55:00"))
        tv_t1[i] = int(_has_in_win(ta, t1_d90[i], t1_arr[i] + " 09:25:00") or _has_in_win(ra, t1_d10[i], t1_arr[i] + " 09:25:00"))
    df_is["true_veto_eod"] = tv_eod
    df_is["true_veto_t1"] = tv_t1
    df_is["hr10_released"] = df_is["hr10_t"] - df_is["min_hr10_wave"]
    df_is["no_lhasa_eod"] = np.where(df_is["lhb_days_eod"] > 0, (df_is["lhb_lhasa_max_eod"] < 0.15).astype(float), 0.5)
    df_is["high_amt_log"] = np.log1p(np.maximum(df_is["wave_peak_amt_yi"], 0.0))
    df_is["sw2_hot_score"] = np.where(np.isfinite(df_is["sw2_ex5_t"]), df_is["sw2_ex5_t"], 0.0)

    eod_mask = (df_is["b1_eod"] == 1) | (df_is["b2_eod"] == 1) | (df_is["b4_eod"] == 1) | (df_is["b5_eod"] == 1)
    df_eod = sim_extra_exits(sh, df_is[eod_mask & (df_is["true_veto_eod"] == 0)].copy(), is_eod=True)
    df_eod["buy_ti"] = df_eod["ti"]

    # Broad U1: Press-Abn Restart EOD (either b4_eod==1 OR (min_hr10_wave<=0.25 & hr10_t>=0.20 & bullish restart ret>=2% & clv>=0.5))
    u1_mask = (df_eod["b4_eod"] == 1) | (
        (df_eod["min_hr10_wave"] <= 0.25) & (df_eod["hr10_t"] >= 0.20) & (df_eod["ret1_t"] >= 0.02) & (df_eod["clv_t"] >= 0.50)
    )
    u1 = df_eod[u1_mask].copy()

    # Check factors in U1 (T5, T10, MA10_G3, ASYM_V2) and U2 (all EOD)
    check_cols = [
        "turn_pct_t", "vol_ratio_pk", "pull_min_vol_ratio", "dist_ma5_t", "dist_ma10_t", "dist_ma20_t",
        "hr10_t", "hr30_t", "min_hr10_wave", "hr10_released", "w_days", "wave_gain", "max_streak_pk",
        "retrace_fib", "rebound_vs_pk", "pull_dd_pct", "pull_dt_cnt", "amp_ratio", "amp_t",
        "ma10_slope_5d", "pos20_t", "pos60_t", "amt_t_yi", "amt_rank_t", "wave_peak_amt_yi", "float_mv_yi",
        "mkt_ew_ret_t", "mkt_zt_tot_t", "mkt_dt_tot_t", "csi300_r5_t",
        "sw2_ex5_t", "sw2_ex3_t", "sw2_pull_ex", "sw2_zt_3d", "sw2_rk_r5",
        "fh_heat_z60", "fh_mainline_z", "fh_inst_lead", "fh_lead_minus_ret",
        "lhb_lhasa_max_eod", "lhb_hhi_max_eod", "lhb_cap_pre_eod", "lhb_org_pre_eod", "lhb_fam_cnt_eod", "lhb_reflow_eod",
        "is_20", "ret1_t", "clv_t", "b4_eod", "b2_eod", "b1_eod", "b5_eod",
    ]
    factor_report(u1, "ext_X_T5_ret", check_cols, "U1 (Press-Abn Broad EOD) vs X_T5")
    factor_report(u1, "ext_X_MA10_G3_ret", check_cols, "U1 (Press-Abn Broad EOD) vs X_MA10_G3")
    factor_report(df_eod, "ext_X_T5_ret", check_cols, "U2 (Full Monster EOD Union) vs X_T5")
    factor_report(df_eod, "ext_X_MA10_G3_ret", check_cols, "U2 (Full Monster EOD Union) vs X_MA10_G3")

    # ============================================================
    # DESIGN 0-100 WEIGHTED SCORECARDS (5-8 ORTHOGONAL IS FACTORS)
    # ============================================================
    # Card A: 0-100 Scorecard for U1 (Press-Abn / Fierce-Wave Restart EOD, base=50, 7 orthogonal factors)
    # Minimal baseline: m_any==1, can_eod==1, true_veto_eod==0, min_hr10_wave<=0.25, hr10_t>=0.20, ret1>=2%, clv>=0.5
    # 7 Orthogonal Factors (Total theoretical range ~ 5..100, Base = 50):
    #   F1 Chip Lockup / Turnover Contraction (turn_pct_t): <5% +18, <8% +12, <11% +5, >=16% -15
    #   F2 Volume Dry-up vs Wave-1 Peak (vol_ratio_pk): <0.25 +12, <0.40 +6, >=0.75 -10
    #   F3 Trend Cooling & Support (dist_ma20_t): <=0.05 +8, <=0.12 +4, >=0.25 -10
    #   F4 Abnormal Headroom Release (hr10_t): >=0.55 +8, >=0.35 +4, <0.25 -8
    #   F5 LHB Purity / Anti-Lhasa Retail Crowd (lhb_lhasa_max_eod): recorded & <0.10 +7, >=0.25 -12
    #   F6 Market Tail-Wind & Anti-Panic (mkt_ew_ret_t): >=+0.5% +6, >=0% +3, <=-1.0% -10
    #   F7 Board/Sector Anti-Overheat & Purity (is_20==0 + sw2_ex5_t<3%): 10cm +5, 20cm -5; sw2_ex5>=5% -6
    sc_u1 = np.full(len(u1), 50.0)
    sc_u1 += np.where(u1["turn_pct_t"] < 5.0, 18.0, np.where(u1["turn_pct_t"] < 8.0, 12.0, np.where(u1["turn_pct_t"] < 11.0, 5.0, np.where(u1["turn_pct_t"] >= 16.0, -15.0, 0.0))))
    sc_u1 += np.where(u1["vol_ratio_pk"] < 0.25, 12.0, np.where(u1["vol_ratio_pk"] < 0.40, 6.0, np.where(u1["vol_ratio_pk"] >= 0.75, -10.0, 0.0)))
    sc_u1 += np.where(u1["dist_ma20_t"] <= 0.05, 8.0, np.where(u1["dist_ma20_t"] <= 0.12, 4.0, np.where(u1["dist_ma20_t"] >= 0.25, -10.0, 0.0)))
    sc_u1 += np.where(u1["hr10_t"] >= 0.55, 8.0, np.where(u1["hr10_t"] >= 0.35, 4.0, np.where(u1["hr10_t"] < 0.25, -8.0, 0.0)))
    sc_u1 += np.where((u1["lhb_days_eod"] > 0) & (u1["lhb_lhasa_max_eod"] < 0.10), 7.0, np.where(u1["lhb_lhasa_max_eod"] >= 0.25, -12.0, 0.0))
    sc_u1 += np.where(u1["mkt_ew_ret_t"] >= 0.005, 6.0, np.where(u1["mkt_ew_ret_t"] >= 0.0, 3.0, np.where(u1["mkt_ew_ret_t"] <= -0.01, -10.0, 0.0)))
    sc_u1 += np.where(u1["is_20"] == 0, 5.0, -5.0)
    sc_u1 += np.where(u1["sw2_ex5_t"].fillna(0.0) >= 0.05, -6.0, np.where(u1["sw2_ex5_t"].fillna(0.0) < 0.02, 2.0, 0.0))
    u1["score_u1"] = np.clip(sc_u1, 0.0, 100.0)

    score_monotone_table(u1, "score_u1", "ext_X_T5_ret", "Card A (U1 Press-Abn Broad) -> X_T5", 30)
    score_monotone_table(u1, "score_u1", "ext_X_T10_ret", "Card A (U1 Press-Abn Broad) -> X_T10", 30)
    score_monotone_table(u1, "score_u1", "ext_X_MA10_G3_ret", "Card A (U1 Press-Abn Broad) -> X_MA10_G3", 30)
    score_monotone_table(u1, "score_u1", "eod_X_TP15_ret", "Card A (U1 Press-Abn Broad) -> X_TP15", 30)

    # Card B: 0-100 Scorecard for U2 (Full Monster EOD Union: B1|B2|B4|B5, NO hard min_hr10 filter!)
    # Base = 45, 8 orthogonal factors (max 100):
    #   F1 Turnover Contraction (turn_pct_t): <4.5% +16, <7.5% +10, >=14% -14
    #   F2 Volume Contraction (vol_ratio_pk): <0.22 +14, <0.32 +8, >=0.60 -12
    #   F3 Wave-1 Monster Fierceness (min_hr10_wave / m_high_board): min_hr10<=0.15 +10, <=0.30 +5; max_streak>=4 +4
    #   F4 MA10/MA20 Cooling Support (dist_ma10_t & dist_ma20_t): dist_ma10<=0.01 & dist_ma20<=0.05 +10; dist_ma10>=0.08 -10
    #   F5 Abnormal Headroom Released (hr10_t): >=0.50 +8, <0.20 -12
    #   F6 LHB Purity (lhb_lhasa_max_eod & org): lhb_lhasa<0.10 +5, >=0.25 -10; org_pre>0 +3
    #   F7 Market Tail-Wind (mkt_ew_ret_t): >=+0.5% +5, <=-1.0% -10
    #   F8 Board & Restart Quality (is_20==0 +5/-5; b4_eod==1 +4)
    sc_u2 = np.full(len(df_eod), 45.0)
    sc_u2 += np.where(df_eod["turn_pct_t"] < 4.5, 16.0, np.where(df_eod["turn_pct_t"] < 7.5, 10.0, np.where(df_eod["turn_pct_t"] >= 14.0, -14.0, 0.0)))
    sc_u2 += np.where(df_eod["vol_ratio_pk"] < 0.22, 14.0, np.where(df_eod["vol_ratio_pk"] < 0.32, 8.0, np.where(df_eod["vol_ratio_pk"] >= 0.60, -12.0, 0.0)))
    sc_u2 += np.where(df_eod["min_hr10_wave"] <= 0.15, 10.0, np.where(df_eod["min_hr10_wave"] <= 0.30, 5.0, 0.0))
    sc_u2 += np.where((df_eod["dist_ma10_t"] <= 0.01) & (df_eod["dist_ma20_t"] <= 0.05), 10.0, np.where(df_eod["dist_ma10_t"] >= 0.08, -10.0, 0.0))
    sc_u2 += np.where(df_eod["hr10_t"] >= 0.50, 8.0, np.where(df_eod["hr10_t"] < 0.20, -12.0, 0.0))
    sc_u2 += np.where((df_eod["lhb_days_eod"] > 0) & (df_eod["lhb_lhasa_max_eod"] < 0.10), 5.0, np.where(df_eod["lhb_lhasa_max_eod"] >= 0.25, -10.0, 0.0))
    sc_u2 += np.where(df_eod["mkt_ew_ret_t"] >= 0.005, 5.0, np.where(df_eod["mkt_ew_ret_t"] <= -0.01, -10.0, 0.0))
    sc_u2 += np.where(df_eod["is_20"] == 0, 5.0, -5.0) + np.where(df_eod["b4_eod"] == 1, 4.0, 0.0)
    df_eod["score_u2"] = np.clip(sc_u2, 0.0, 100.0)

    score_monotone_table(df_eod, "score_u2", "ext_X_T5_ret", "Card B (U2 Full Union) -> X_T5", 30)
    score_monotone_table(df_eod, "score_u2", "ext_X_T10_ret", "Card B (U2 Full Union) -> X_T10", 30)
    score_monotone_table(df_eod, "score_u2", "ext_X_MA10_G3_ret", "Card B (U2 Full Union) -> X_MA10_G3", 30)
    score_monotone_table(df_eod, "score_u2", "eod_X_TP15_ret", "Card B (U2 Full Union) -> X_TP15", 30)

    # Evaluate S1 / S2 / EW across score thresholds in IS (2021-2023)!
    print("\n=== High-Score Threshold S1 / S2 / EW Performance in IS (2021-2023) ===")
    eval_specs = []
    for thr in [75, 80, 85, 90]:
        eval_specs.append((f"CardA_U1>={thr}", u1[u1["score_u1"] >= thr], "score_u1"))
        eval_specs.append((f"CardB_U2>={thr}", df_eod[df_eod["score_u2"] >= thr], "score_u2"))

    out_rows = []
    for nm, sub, rkc in eval_specs:
        if len(sub) < 15:
            continue
        for ex_nm, rc, ec in [
            ("X_T5", "ext_X_T5_ret", "ext_X_T5_ex"),
            ("X_T10", "ext_X_T10_ret", "ext_X_T10_ex"),
            ("X_MA10_G3", "ext_X_MA10_G3_ret", "ext_X_MA10_G3_ex"),
            ("X_ASYM_V2", "ext_X_ASYM_V2_ret", "ext_X_ASYM_V2_ex"),
            ("X_TP15", "eod_X_TP15_ret", "eod_X_TP15_ex"),
            ("X_TP25", "eod_X_TP25_ret", "eod_X_TP25_ex"),
        ]:
            ev = eval_d15_v2(sub, rc, ec, rkc, dates, csi, sh, costs_bps=(30, 50, 100), periods=IS_PERIOD)["IS_21_23"]
            c30, c50, c100 = ev["costs"]["30bps"], ev["costs"]["50bps"], ev["costs"]["100bps"]
            out_rows.append({
                "card": nm, "exit": ex_nm, "n": len(sub), "med_amt": round(float(sub["amt_t_yi"].median()), 2),
                "ew_days": c30["ew_days"], "ew_mean": c30["ew_mean_pct"], "ew_wr": c30["ew_wr_pct"],
                "ew_mult": c30["ew_mult"], "ew_ex3": c30["ew_ex3_mult"],
                "s1_n": c30["s1"]["n"], "s1_mean": c30["s1"]["mean_pct"], "s1_wr": c30["s1"]["wr_pct"],
                "s1_plr": c30["s1"]["plr"], "s1_mult": c30["s1"]["mult"], "s1_ex3": c30["s1"]["ex3_mult"],
                "s1_mdd": c30["s1"]["mdd_pct"], "s1_hold": c30["s1"]["avg_hold"],
                "s2_mult": c30["s2"]["mult"], "s1_50": c50["s1"]["mult"], "s1_100": c100["s1"]["mult"], "ew_100": c100["ew_mult"],
            })
    odf = pd.DataFrame(out_rows)
    print(odf.sort_values(["s1_ex3", "ew_ex3"], ascending=[False, False]).head(30).to_string(index=False))


if __name__ == "__main__":
    main()

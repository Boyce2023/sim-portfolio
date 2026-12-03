#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage3_is_refine_card.py — STRICTLY IS (2021-2023) Scorecard Refinement, Orthogonality & Ablation.
Tests 10Y-consistent 0-100 Scorecard vs 5Y-LHB/Heat enhanced version, factor correlations,
liquidity checks, and clean swing exit comparison — strictly in IS (2021-2023) ONLY.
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, load_hub
from _stage3_deep_is_probe import sim_extra_exits
from _stage3_is_deep_scorecard_lab import _has_in_win, build_true_poison_dict
from _wave2_exits import _defer_close, build_sell_helpers, eval_d15_v2

IS_PERIOD = {"IS_21_23": ("2021-01-01", "2023-12-31", None)}


def sim_wave2_trail(sh: dict, df_sub: pd.DataFrame) -> pd.DataFrame:
    """
    Test clean Wave-2 Swing Exit (X_WAVE2_TRAIL):
    - Stop anchor: min low of [sig_ti-2, sig_ti] (3d low) or -10% hard cap.
    - Grace first 4 days against MA10 wobble; once peak >= +18% (or after day 5 close > +5%), trail MA5 or -10% peak DD.
    - Never sell on ZT close; max hold 15 days.
    """
    T = sh["T"]
    ht, ac, ah, al, ma5, ma10, is_zt, sc = (
        sh["ht"], sh["ac"], sh["ah"], sh["al"], sh["ma5"], sh["ma10"], sh["is_zt"], sh["sellable_close"]
    )
    out = df_sub.copy()
    rets = np.full(len(out), np.nan, dtype=np.float64)
    exs = np.full(len(out), -1, dtype=np.int32)
    for idx, r in enumerate(out.itertuples(index=False)):
        ti = int(r.ti)
        j = int(r.j)
        p_in = float(ac[ti, j])
        if not (np.isfinite(p_in) and p_in > 0) or ti + 1 >= T:
            continue
        lo3 = al[max(0, ti - 2) : ti + 1, j]
        fin = lo3[np.isfinite(lo3)]
        stop_3d = max(p_in * 0.89, float(np.min(fin)) if len(fin) else p_in * 0.90)
        max_tr = min(ti + 15, T - 1)
        pk_c = p_in
        pk_h = float(ah[ti, j]) if np.isfinite(ah[ti, j]) else p_in
        trail_active = False
        ex_i, ex_p = -1, np.nan
        for tr in range(ti + 1, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            pk_c = max(pk_c, cv)
            pk_h = max(pk_h, hv)
            if (pk_h / p_in - 1.0 >= 0.18) or (pk_c / p_in - 1.0 >= 0.15):
                trail_active = True
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            trig = False
            if cv < stop_3d:
                trig = True
            elif trail_active and ((cv < m5v) or (cv <= pk_c * 0.90)):
                trig = True
            elif (not trail_active) and d_h >= 6 and (cv < p_in):
                # If after 6 trading days still below entry, exit dead bounce
                trig = True
            if trig or tr == max_tr:
                if sc[tr, j]:
                    ex_i, ex_p = tr, cv
                else:
                    ex_i, ex_p = _defer_close(sh, tr + 1, j, T)
                break
        if ex_i >= 0:
            exs[idx] = ex_i
            rets[idx] = ex_p / p_in - 1.0
    out["w2tr_ret"] = rets
    out["w2tr_ex"] = exs
    return out


def score_card_v2_components(df: pd.DataFrame, include_5y_lhb: bool = True) -> pd.DataFrame:
    """
    Compute 0-100 weighted scorecard with 7 orthogonal factors (10Y-safe base + optional 5Y LHB/Heat penalty-only/symmetric):
    Base = 45
    1. F1 Chip Lockup (Turnover Contraction, turn_pct_t): <5% +18, <8% +12, <11% +5, >=16% -15
    2. F2 Volume Dry-up vs Peak (vol_ratio_pk): <0.25 +14, <0.40 +7, >=0.70 -12
    3. F3 MA20 Cooling & Support (dist_ma20_t): <=0.05 +10, <=0.12 +5, >=0.25 -10
    4. F4 Abnormal Headroom Release (hr10_t): >=0.55 +8, >=0.35 +4, <0.25 -10
    5. F5 Market Tail-Wind (mkt_ew_ret_t): >=+0.5% +6, >=0% +3, <=-1.0% -10
    6. F6 Board & Sector Anti-Overheat (is_20, sw2_ex5_t): 10cm +5 / 20cm -5; sw2_ex5>=5% -6 else +2 (when <2%)
    7. F7 LHB / Heat Chip Quality (5Y only; neutral 0 when absent in 2016-2020!):
       - Penalty-only / symmetric variant A: if LHB Lhasa>=0.25 -> -12; if LHB Lhasa<0.10 -> +4 (or 0 in 10Y-invariant!)
       - Let's compute BOTH `score_10y` (exact 10Y distribution invariant) and `score_5y_adj` (adds LHB/Heat)!
    """
    f1 = np.where(df["turn_pct_t"] < 5.0, 18.0, np.where(df["turn_pct_t"] < 8.0, 12.0, np.where(df["turn_pct_t"] < 11.0, 5.0, np.where(df["turn_pct_t"] >= 16.0, -15.0, 0.0))))
    f2 = np.where(df["vol_ratio_pk"] < 0.25, 14.0, np.where(df["vol_ratio_pk"] < 0.40, 7.0, np.where(df["vol_ratio_pk"] >= 0.70, -12.0, 0.0)))
    f3 = np.where(df["dist_ma20_t"] <= 0.05, 10.0, np.where(df["dist_ma20_t"] <= 0.12, 5.0, np.where(df["dist_ma20_t"] >= 0.25, -10.0, 0.0)))
    f4 = np.where(df["hr10_t"] >= 0.55, 8.0, np.where(df["hr10_t"] >= 0.35, 4.0, np.where(df["hr10_t"] < 0.25, -10.0, 0.0)))
    f5 = np.where(df["mkt_ew_ret_t"] >= 0.005, 6.0, np.where(df["mkt_ew_ret_t"] >= 0.0, 3.0, np.where(df["mkt_ew_ret_t"] <= -0.01, -10.0, 0.0)))
    sw2ex = df["sw2_ex5_t"].fillna(0.0)
    f6 = np.where(df["is_20"] == 0, 5.0, -5.0) + np.where(sw2ex >= 0.05, -6.0, np.where(sw2ex < 0.02, 2.0, 0.0))
    # Max of 45 + f1..f6 = 45 + 18 + 14 + 10 + 8 + 6 + 7 = 108 -> clip [0, 100]!
    sc_10y = np.clip(45.0 + f1 + f2 + f3 + f4 + f5 + f6, 0.0, 100.0)

    # F7 LHB & Heat: symmetric / penalty so 2016-2020 neutral=0 doesn't starve PRE!
    # When LHB exists: Lhasa>=0.25 -> -12; Lhasa<0.10 & org_pre>0 -> +4; Flash inst_lead<=-0.5 -> +2 / >=1.5 -> -4
    f7_lhb = np.where(df["lhb_lhasa_max_eod"] >= 0.25, -12.0, np.where((df["lhb_days_eod"] > 0) & (df["lhb_lhasa_max_eod"] < 0.10), 4.0, 0.0))
    sc_with_lhb = np.clip(45.0 + f1 + f2 + f3 + f4 + f5 + f6 + f7_lhb, 0.0, 100.0)

    out = df.copy()
    out["f1_turn"] = f1
    out["f2_vol"] = f2
    out["f3_ma20"] = f3
    out["f4_hr10"] = f4
    out["f5_mkt"] = f5
    out["f6_anti_oh"] = f6
    out["f7_lhb"] = f7_lhb
    out["score_10y"] = sc_10y
    out["score_full"] = sc_with_lhb if include_5y_lhb else sc_10y
    return out


def main() -> None:
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    dates, csi = d["dates"], d["csi300_c"]

    df = pd.read_parquet(CACHE_DIR / "v2_candidates_10y.parquet")
    df_is = df[(df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31")].copy()
    tox_true, reg_true = build_true_poison_dict()

    dt_s = pd.to_datetime(df_is["date"])
    d90 = (dt_s - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    d10 = (dt_s - pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d").to_numpy()
    tv_eod = np.zeros(len(df_is), dtype=int)
    c_arr, dt_arr = df_is["code"].to_numpy(), df_is["date"].to_numpy()
    for i in range(len(df_is)):
        c6 = str(c_arr[i])
        tv_eod[i] = int(_has_in_win(tox_true.get(c6), d90[i], dt_arr[i] + " 14:55:00") or _has_in_win(reg_true.get(c6), d10[i], dt_arr[i] + " 14:55:00"))
    df_is["true_veto_eod"] = tv_eod

    eod_mask = (df_is["b1_eod"] == 1) | (df_is["b2_eod"] == 1) | (df_is["b4_eod"] == 1) | (df_is["b5_eod"] == 1)
    df_eod = sim_extra_exits(sh, df_is[eod_mask & (df_is["true_veto_eod"] == 0)].copy(), is_eod=True)
    df_eod = sim_wave2_trail(sh, df_eod)
    df_eod["buy_ti"] = df_eod["ti"]

    # Broad U1 Press-Abnormal Restart EOD
    u1_mask = (df_eod["b4_eod"] == 1) | (
        (df_eod["min_hr10_wave"] <= 0.25) & (df_eod["hr10_t"] >= 0.20) & (df_eod["ret1_t"] >= 0.02) & (df_eod["clv_t"] >= 0.50)
    )
    u1 = score_card_v2_components(df_eod[u1_mask].copy())

    # 1. Orthogonality Check (Pairwise Pearson Correlation Matrix of F1..F7!)
    fcols = ["f1_turn", "f2_vol", "f3_ma20", "f4_hr10", "f5_mkt", "f6_anti_oh", "f7_lhb"]
    print("=== 1. Orthogonality Check: Factor Score Correlation Matrix in IS (U1, n=%d) ===" % len(u1))
    print(u1[fcols].corr().round(3).to_string())

    # 2. Monotonicity check for score_10y vs score_full across exits in IS
    for sc_c in ["score_10y", "score_full"]:
        for rc, ex_lbl in [("ext_X_T5_ret", "X_T5"), ("ext_X_T10_ret", "X_T10"), ("eod_X_TP15_ret", "X_TP15"), ("eod_X_TP25_ret", "X_TP25"), ("w2tr_ret", "X_WAVE2_TRAIL")]:
            print(f"\n--- Monotonicity [{sc_c}] -> {ex_lbl} (30bps) ---")
            for lo, hi, lbl in [(-99, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 999, ">=90")]:
                g = u1[(u1[sc_c] >= lo) & (u1[sc_c] < hi)]
                nr = (1.0 + g[rc].to_numpy(float)) * 0.997 - 1.0
                ew_d = (1.0 + g.groupby("date")[rc].mean().to_numpy(float)) * 0.997 - 1.0
                wr = (nr > 0).mean() * 100 if len(nr) else 0.0
                print(f"  {lbl:6s}: n={len(g):4d} (days={len(ew_d):3d}) | mean={nr.mean()*100:+6.2f}% | ew_mean={ew_d.mean()*100:+6.2f}% | wr={wr:5.1f}% | med_amt={g['amt_t_yi'].median():.2f}yi | med_pk_amt={g['wave_peak_amt_yi'].median():.2f}yi")

    # 3. Compare thresholds (>=80 / >=85 / >=90) & exits & liquidity filters in IS
    print("\n=== 3. Threshold x Exit x Liquidity Matrix in IS (2021-2023) ===")
    ex_specs = [
        ("X_T5", "ext_X_T5_ret", "ext_X_T5_ex"),
        ("X_T10", "ext_X_T10_ret", "ext_X_T10_ex"),
        ("X_TP15", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("X_TP25", "eod_X_TP25_ret", "eod_X_TP25_ex"),
        ("X_WAVE2_TRAIL", "w2tr_ret", "w2tr_ex"),
        ("X_MA10_G3", "ext_X_MA10_G3_ret", "ext_X_MA10_G3_ex"),
    ]
    rows = []
    for sc_c in ["score_10y", "score_full"]:
        for thr in [80, 85, 90]:
            for amt_min in [0.5, 2.0]:
                sub = u1[(u1[sc_c] >= thr) & (u1["amt_t_yi"] >= amt_min)]
                if len(sub) < 15:
                    continue
                for ex_nm, rc, ec in ex_specs:
                    ev = eval_d15_v2(sub, rc, ec, sc_c, dates, csi, sh, costs_bps=(30, 50, 100), periods=IS_PERIOD)["IS_21_23"]
                    c30, c50, c100 = ev["costs"]["30bps"], ev["costs"]["50bps"], ev["costs"]["100bps"]
                    rows.append({
                        "card": f"{sc_c}>={thr}(amt>={amt_min})", "exit": ex_nm,
                        "n": len(sub), "med_amt": round(float(sub["amt_t_yi"].median()), 2),
                        "med_pk_amt": round(float(sub["wave_peak_amt_yi"].median()), 2),
                        "ew_days": c30["ew_days"], "ew_mean": c30["ew_mean_pct"], "ew_wr": c30["ew_wr_pct"],
                        "ew_mult": c30["ew_mult"], "ew_ex3": c30["ew_ex3_mult"],
                        "s1_n": c30["s1"]["n"], "s1_mean": c30["s1"]["mean_pct"], "s1_wr": c30["s1"]["wr_pct"],
                        "s1_plr": c30["s1"]["plr"], "s1_mult": c30["s1"]["mult"], "s1_ex3": c30["s1"]["ex3_mult"],
                        "s1_mdd": c30["s1"]["mdd_pct"], "s1_hold": c30["s1"]["avg_hold"],
                        "s2_mult": c30["s2"]["mult"], "s1_50": c50["s1"]["mult"], "s1_100": c100["s1"]["mult"], "ew_100": c100["ew_mult"],
                    })
    rdf = pd.DataFrame(rows)
    print(rdf.sort_values(["s1_ex3", "ew_ex3"], ascending=[False, False]).head(30).to_string(index=False))

    # 4. Factor Ablation on score_full >= 85 (X_TP15 & X_WAVE2_TRAIL & X_T5) in IS
    print("\n=== 4. Factor Ablation in IS (Drop 1 factor at a time from score_full >= 85) ===")
    for ex_nm, rc, ec in [("X_TP15", "eod_X_TP15_ret", "eod_X_TP15_ex"), ("X_WAVE2_TRAIL", "w2tr_ret", "w2tr_ex"), ("X_T5", "ext_X_T5_ret", "ext_X_T5_ex")]:
        base_s = u1[u1["score_full"] >= 85]
        ev_b = eval_d15_v2(base_s, rc, ec, "score_full", dates, csi, sh, costs_bps=(30,), periods=IS_PERIOD)["IS_21_23"]["costs"]["30bps"]
        print(f"  [{ex_nm}] FULL>=85: n={len(base_s)}, ew={ev_b['ew_mult']:.2f}x (ex3={ev_b['ew_ex3_mult']:.2f}x), s1={ev_b['s1']['mult']:.2f}x (ex3={ev_b['s1']['ex3_mult']:.2f}x)")
        for drop_f in fcols:
            sc_drop = np.clip(u1["score_full"] - u1[drop_f], 0.0, 100.0)
            # Adjust threshold proportionally or keep relative top fraction? Keep same top ~350 count threshold or raw >=80
            sub_d = u1[sc_drop >= (85 - max(0.0, float(u1[drop_f].max())))].copy()
            sub_d["sc_d"] = sc_drop.loc[sub_d.index]
            ev_d = eval_d15_v2(sub_d, rc, ec, "sc_d", dates, csi, sh, costs_bps=(30,), periods=IS_PERIOD)["IS_21_23"]["costs"]["30bps"]
            print(f"    drop {drop_f:10s}: n={len(sub_d):3d}, ew={ev_d['ew_mult']:.2f}x (ex3={ev_d['ew_ex3_mult']:.2f}x), s1={ev_d['s1']['mult']:.2f}x (ex3={ev_d['s1']['ex3_mult']:.2f}x)")


if __name__ == "__main__":
    main()

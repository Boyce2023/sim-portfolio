#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage3_build_final_card_is.py — Fix `ic_w2` in factor_atlas_200plus.csv, inspect best orthogonal
factors per dimension (D1..D9), and construct & compare 0-100 Weighted Scorecards STRICTLY in IS (2021-2023).
Zero PRE / OOS peeking!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, WORK_DIR, load_hub
from _wave2_exits import build_sell_helpers, eval_d15_v2

IS_PERIOD = {"IS_21_23": ("2021-01-01", "2023-12-31", None)}


def fix_atlas_ic_w2(df_all: pd.DataFrame, dim_map: dict[str, str]) -> pd.DataFrame:
    df_is = df_all[(df_all["date"] >= "2021-01-01") & (df_all["date"] <= "2023-12-31") & (df_all["true_veto_eod"] == 0)].copy()
    atlas = pd.read_csv(WORK_DIR / "factor_atlas_200plus.csv")
    y_w2 = df_is["w2tr_ret"].to_numpy(float)
    ic_w2_list = []
    for fn in atlas["factor"]:
        x = df_is[str(fn)].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y_w2)
        if ok.sum() >= 50 and np.std(x[ok]) > 1e-12:
            r, _ = spearmanr(x[ok], y_w2[ok])
            ic_w2_list.append(round(float(r), 4) if np.isfinite(r) else np.nan)
        else:
            ic_w2_list.append(np.nan)
    atlas["ic_w2"] = ic_w2_list
    atlas.to_csv(WORK_DIR / "factor_atlas_200plus.csv", index=False)
    return atlas


def compute_score_wide_10f(df: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Wide True Monster Pool 0-100 Weighted Scorecard (NO rigid hard gates before scoring!).
    10 Orthogonal Factors across D1/D2/D3/D4/D5/D6/D7/D8 (10Y-safe calibration; LHB/regime 5Y penalty/bonus centered):
    Base = 40
      F1 [D6] Turnover Contraction (d6_turn_pct_t): <4.5% +14, <7.5% +9, <11% +4, >=16% -14
      F2 [D2] Volume Dry-up vs Peak (d2_vol_ratio_pk): <0.25 +12, <0.40 +6, >=0.70 -10
      F3 [D5] Wave-1 Abn Pressure Depth (d5_min_hr10_wave): <=0.15 +10, <=0.25 +6, >0.50 -8
      F4 [D5] Abn Headroom Released (d5_hr10_t): >=0.55 +8, >=0.35 +4, <0.22 -10
      F5 [D2] MA20 Cooling & Support (d2_dist_ma20): <=0.05 +8, <=0.12 +4, >=0.25 -8
      F6 [D2] Restart Bullish Impulse (d2_ret1_t & d2_clv_t): (ret>=2.5% & clv>=0.55) +8, (ret>=1% & clv>=0.5) +4, (ret<-1%) -6
      F7 [D8] Market Anti-Zhaban & Tail-Wind (mkt_zhaban_rate & mkt_ew_ret): (zhaban<=0.25 & mkt>=0) +6, (zhaban>=0.40 or mkt<=-1%) -10
      F8 [D4] Sector Anti-Crowding (d4_sw2_ex5_t): <0.02 +3, >=0.05 -6
      F9 [D3] LHB Anti-Lhasa Retail Purity (d3_lhasa_max_eod, 0 when missing in PRE): <0.10 & lhb>0 +4, >=0.25 -12
     F10 [D1/D6] Board & Main-Biz Focus (is_20==0 +5/-5; d7_main_rev_pct>=0.60 +2 / <0.30 -2)
    Theoretical Max (10Y): 40 + 14 + 12 + 10 + 8 + 8 + 8 + 6 + 3 + 5 + 2 = 116 -> clipped [0, 100]!
    Wait: let's calibrate Base=34 so max 10Y = 34 + 66 = 100! (Or Base=32 + 68 = 100, with LHB bonus +4 -> 104 clipped to 100!)
    """
    base = 34.0
    f1 = np.where(df["d6_turn_pct_t"] < 4.5, 14.0, np.where(df["d6_turn_pct_t"] < 7.5, 9.0, np.where(df["d6_turn_pct_t"] < 11.0, 4.0, np.where(df["d6_turn_pct_t"] >= 16.0, -14.0, 0.0))))
    f2 = np.where(df["d2_vol_ratio_pk"] < 0.25, 12.0, np.where(df["d2_vol_ratio_pk"] < 0.40, 6.0, np.where(df["d2_vol_ratio_pk"] >= 0.70, -10.0, 0.0)))
    f3 = np.where(df["d5_min_hr10_wave"] <= 0.15, 10.0, np.where(df["d5_min_hr10_wave"] <= 0.25, 6.0, np.where(df["d5_min_hr10_wave"] > 0.50, -8.0, 0.0)))
    f4 = np.where(df["d5_hr10_t"] >= 0.55, 8.0, np.where(df["d5_hr10_t"] >= 0.35, 4.0, np.where(df["d5_hr10_t"] < 0.22, -10.0, 0.0)))
    f5 = np.where(df["d2_dist_ma20"] <= 0.05, 8.0, np.where(df["d2_dist_ma20"] <= 0.12, 4.0, np.where(df["d2_dist_ma20"] >= 0.25, -8.0, 0.0)))
    r1, clv = df["d2_ret1_t"].to_numpy(float), df["d2_clv_t"].to_numpy(float)
    f6 = np.where((r1 >= 0.025) & (clv >= 0.55), 8.0, np.where((r1 >= 0.01) & (clv >= 0.50), 4.0, np.where(r1 < -0.01, -6.0, 0.0)))
    zb = df["d8_mkt_zhaban_rate_t"].to_numpy(float)
    mew = df["d8_mkt_ew_ret_t"].to_numpy(float)
    f7 = np.where((zb <= 0.25) & (mew >= 0.0), 6.0, np.where((zb >= 0.40) | (mew <= -0.01), -10.0, 0.0))
    sw2ex = df["d4_sw2_ex5_t"].fillna(0.0).to_numpy(float)
    f8 = np.where(sw2ex >= 0.05, -6.0, np.where(sw2ex < 0.02, 3.0, 0.0))
    lh_d = df["d3_lhb_days_eod"].to_numpy(float)
    lh_m = df["d3_lhasa_max_eod"].to_numpy(float)
    f9 = np.where(lh_m >= 0.25, -12.0, np.where((lh_d > 0) & (lh_m < 0.10), 4.0, 0.0))
    f10 = np.where(df["is_20"] == 0, 5.0, -5.0) + np.where(df["d7_main_rev_pct"].fillna(0.5) >= 0.60, 2.0, np.where(df["d7_main_rev_pct"].fillna(0.5) < 0.30, -2.0, 0.0))

    raw = base + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10
    sc = np.clip(raw, 0.0, 100.0)
    comps = {"f1_turn": f1, "f2_vol": f2, "f3_min_hr10": f3, "f4_hr10": f4, "f5_ma20": f5,
             "f6_impulse": f6, "f7_mkt_zb": f7, "f8_sw2": f8, "f9_lhb": f9, "f10_board_biz": f10}
    return sc, comps


def compute_score_u1_10f(df: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Press-Abnormal Restart 0-100 Weighted Scorecard (10 Orthogonal Factors across D1..D9):
    Base = 40
      F1 [D6] Turnover Contraction (d6_turn_pct_t): <5% +16, <8% +11, <11% +5, >=16% -15
      F2 [D2] Volume Dry-up vs Peak (d2_vol_ratio_pk): <0.25 +12, <0.40 +6, >=0.70 -10
      F3 [D2] MA20 Cooling & Support (d2_dist_ma20): <=0.05 +8, <=0.12 +4, >=0.25 -10
      F4 [D5] Abnormal Headroom Released (d5_hr10_t): >=0.55 +7, >=0.35 +4, <0.25 -8
      F5 [D2] Tight Intraday Amplitude (d2_amp_t): <=0.05 +5, >=0.10 -6
      F6 [D8] Market Anti-Zhaban & Tail-Wind (mkt_zhaban_rate & mkt_ew_ret): (zb<=0.25 & mew>=0) +6, (zb>=0.38 or mew<=-1%) -10
      F7 [D4] Sector Anti-Overheat (d4_sw2_zt_10d & d4_sw2_ex5_t): sw2_ex5<0.02 +3, sw2_ex5>=0.05 -6
      F8 [D3] LHB Anti-Lhasa Purity (d3_lhasa_max_eod): >=0.25 -12, (<0.10 & lhb>0) +4
      F9 [D1] Board Type (is_20==0): +5 / -5
     F10 [D7] Main Business Concentration (d7_main_rev_pct): >=0.60 +3, <0.30 -2
    Max 10Y = 40 + 16 + 12 + 8 + 7 + 5 + 6 + 3 + 5 + 3 = 105 (LHB +4 -> 109) clipped [0, 100].
    """
    base = 38.0
    f1 = np.where(df["d6_turn_pct_t"] < 5.0, 16.0, np.where(df["d6_turn_pct_t"] < 8.0, 11.0, np.where(df["d6_turn_pct_t"] < 11.0, 5.0, np.where(df["d6_turn_pct_t"] >= 16.0, -15.0, 0.0))))
    f2 = np.where(df["d2_vol_ratio_pk"] < 0.25, 12.0, np.where(df["d2_vol_ratio_pk"] < 0.40, 6.0, np.where(df["d2_vol_ratio_pk"] >= 0.70, -10.0, 0.0)))
    f3 = np.where(df["d2_dist_ma20"] <= 0.05, 8.0, np.where(df["d2_dist_ma20"] <= 0.12, 4.0, np.where(df["d2_dist_ma20"] >= 0.25, -10.0, 0.0)))
    f4 = np.where(df["d5_hr10_t"] >= 0.55, 7.0, np.where(df["d5_hr10_t"] >= 0.35, 4.0, np.where(df["d5_hr10_t"] < 0.25, -8.0, 0.0)))
    f5 = np.where(df["d2_amp_t"] <= 0.055, 5.0, np.where(df["d2_amp_t"] >= 0.10, -6.0, 0.0))
    zb = df["d8_mkt_zhaban_rate_t"].to_numpy(float)
    mew = df["d8_mkt_ew_ret_t"].to_numpy(float)
    f6 = np.where((zb <= 0.25) & (mew >= 0.0), 6.0, np.where((zb >= 0.38) | (mew <= -0.01), -10.0, 0.0))
    sw2ex = df["d4_sw2_ex5_t"].fillna(0.0).to_numpy(float)
    f7 = np.where(sw2ex >= 0.05, -6.0, np.where(sw2ex < 0.02, 3.0, 0.0))
    lh_d = df["d3_lhb_days_eod"].to_numpy(float)
    lh_m = df["d3_lhasa_max_eod"].to_numpy(float)
    f8 = np.where(lh_m >= 0.25, -12.0, np.where((lh_d > 0) & (lh_m < 0.10), 4.0, 0.0))
    f9 = np.where(df["is_20"] == 0, 5.0, -5.0)
    f10 = np.where(df["d7_main_rev_pct"].fillna(0.5) >= 0.60, 3.0, np.where(df["d7_main_rev_pct"].fillna(0.5) < 0.30, -2.0, 0.0))

    raw = base + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10
    sc = np.clip(raw, 0.0, 100.0)
    comps = {"f1_turn": f1, "f2_vol": f2, "f3_ma20": f3, "f4_hr10": f4, "f5_amp": f5,
             "f6_mkt_zb": f6, "f7_sw2": f7, "f8_lhb": f8, "f9_board": f9, "f10_biz": f10}
    return sc, comps


def print_mono(sub: pd.DataFrame, sc_col: str, rc: str, title: str) -> None:
    print(f"\n--- IS Monotonicity: {title} ({rc}, 30bps) ---")
    for lo, hi, lbl in [(-99, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 999, ">=90")]:
        g = sub[(sub[sc_col] >= lo) & (sub[sc_col] < hi)]
        if len(g) == 0:
            print(f"  {lbl:6s}: n=0")
            continue
        nr = (1.0 + g[rc].to_numpy(float)) * 0.997 - 1.0
        ew = (1.0 + g.groupby("date")[rc].mean().to_numpy(float)) * 0.997 - 1.0
        wr = (nr > 0).mean() * 100
        aw = nr[nr > 0].mean() if (nr > 0).any() else 0.0
        al = -nr[nr <= 0].mean() if (nr <= 0).any() else 0.0
        plr = aw / al if al > 1e-9 else 99.0
        print(f"  {lbl:6s}: n={len(g):5d} (days={len(ew):3d}) | mean={nr.mean()*100:+6.2f}% | ew={ew.mean()*100:+6.2f}% | wr={wr:5.1f}% | plr={plr:5.2f} | med_amt={g['amt_t_yi'].median():5.2f}yi")


def main() -> None:
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    dates, csi = d["dates"], d["csi300_c"]

    df_all = pd.read_parquet(CACHE_DIR / "v2_candidates_220f.parquet")
    with open(CACHE_DIR / "factor_dim_map.json", encoding="utf-8") as f:
        dmap = json.load(f)
    atlas = fix_atlas_ic_w2(df_all, dmap)
    print(f"Fixed ic_w2 in factor_atlas_200plus.csv (total={len(atlas)} factors).")

    # STRICT IS ONLY
    df_is = df_all[(df_all["date"] >= "2021-01-01") & (df_all["date"] <= "2023-12-31") & (df_all["true_veto_eod"] == 0)].copy()

    sc_w, comp_w = compute_score_wide_10f(df_is)
    df_is["sc_wide"] = sc_w
    print("\n=== Correlation Matrix of Wide 10F Scorecard Components in IS ===")
    print(pd.DataFrame(comp_w).corr().round(2).to_string())

    print_mono(df_is, "sc_wide", "eod_X_TP15_ret", "Wide Pool 10F -> X_TP15")
    print_mono(df_is, "sc_wide", "ext_X_T5_ret", "Wide Pool 10F -> X_T5")
    print_mono(df_is, "sc_wide", "w2tr_ret", "Wide Pool 10F -> X_WAVE2_TRAIL")

    u1_m = (df_is["b4_eod"] == 1) | ((df_is["min_hr10_wave"] <= 0.25) & (df_is["hr10_t"] >= 0.20) & (df_is["ret1_t"] >= 0.02) & (df_is["clv_t"] >= 0.50))
    u1_is = df_is[u1_m].copy()
    sc_u, comp_u = compute_score_u1_10f(u1_is)
    u1_is["sc_u1"] = sc_u
    print("\n=== Correlation Matrix of U1 10F Scorecard Components in IS ===")
    print(pd.DataFrame(comp_u).corr().round(2).to_string())

    print_mono(u1_is, "sc_u1", "eod_X_TP15_ret", "U1 Press-Abn 10F -> X_TP15")
    print_mono(u1_is, "sc_u1", "ext_X_T5_ret", "U1 Press-Abn 10F -> X_T5")
    print_mono(u1_is, "sc_u1", "w2tr_ret", "U1 Press-Abn 10F -> X_WAVE2_TRAIL")

    print("\n=== IS (2021-2023) S1 / S2 / EW Matrix across Thresholds & Exits ===")
    ex_specs = [
        ("X_TP15", "eod_X_TP15_ret", "eod_X_TP15_ex"),
        ("X_TP25", "eod_X_TP25_ret", "eod_X_TP25_ex"),
        ("X_T5", "ext_X_T5_ret", "ext_X_T5_ex"),
        ("X_T10", "ext_X_T10_ret", "ext_X_T10_ex"),
        ("X_WAVE2_TRAIL", "w2tr_ret", "w2tr_ex"),
        ("X_MA10_G3", "ext_X_MA10_G3_ret", "ext_X_MA10_G3_ex"),
    ]
    rows = []
    for lbl, sub, rkc in [
        ("Wide10F>=75", df_is[df_is["sc_wide"] >= 75], "sc_wide"),
        ("Wide10F>=80", df_is[df_is["sc_wide"] >= 80], "sc_wide"),
        ("Wide10F>=85", df_is[df_is["sc_wide"] >= 85], "sc_wide"),
        ("Wide10F>=90", df_is[df_is["sc_wide"] >= 90], "sc_wide"),
        ("U1_10F>=75", u1_is[u1_is["sc_u1"] >= 75], "sc_u1"),
        ("U1_10F>=80", u1_is[u1_is["sc_u1"] >= 80], "sc_u1"),
        ("U1_10F>=85", u1_is[u1_is["sc_u1"] >= 85], "sc_u1"),
        ("U1_10F>=90", u1_is[u1_is["sc_u1"] >= 90], "sc_u1"),
    ]:
        if len(sub) < 15:
            continue
        for ex_nm, rc, ec in ex_specs:
            ev = eval_d15_v2(sub, rc, ec, rkc, dates, csi, sh, costs_bps=(30, 50, 100), periods=IS_PERIOD)["IS_21_23"]
            c30, c50, c100 = ev["costs"]["30bps"], ev["costs"]["50bps"], ev["costs"]["100bps"]
            rows.append({
                "card": lbl, "exit": ex_nm, "n": len(sub), "med_amt": round(float(sub["amt_t_yi"].median()), 2),
                "ew_days": c30["ew_days"], "ew_mean": c30["ew_mean_pct"], "ew_wr": c30["ew_wr_pct"],
                "ew_mult": c30["ew_mult"], "ew_ex3": c30["ew_ex3_mult"],
                "s1_n": c30["s1"]["n"], "s1_mean": c30["s1"]["mean_pct"], "s1_wr": c30["s1"]["wr_pct"],
                "s1_plr": c30["s1"]["plr"], "s1_mult": c30["s1"]["mult"], "s1_ex3": c30["s1"]["ex3_mult"],
                "s1_mdd": c30["s1"]["mdd_pct"], "s1_hold": c30["s1"]["avg_hold"],
                "s2_mult": c30["s2"]["mult"], "s1_50": c50["s1"]["mult"], "s1_100": c100["s1"]["mult"], "ew_100": c100["ew_mult"],
            })
    print(pd.DataFrame(rows).sort_values(["s1_ex3", "ew_ex3"], ascending=[False, False]).head(35).to_string(index=False))


if __name__ == "__main__":
    main()

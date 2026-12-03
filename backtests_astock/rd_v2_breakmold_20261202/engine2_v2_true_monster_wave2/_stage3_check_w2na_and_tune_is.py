#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage3_check_w2na_and_tune_is.py — Diagnose w2tr_ret NaNs & finalize orthogonal (|corr|<=0.60)
10-12 factor 0-100 Scorecards strictly in IS (2021-2023) before locking for blind OOS/PRE test.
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
from _wave2_exits import build_sell_helpers, eval_d15_v2

IS_PERIOD = {"IS_21_23": ("2021-01-01", "2023-12-31", None)}


def compute_final_cards_is(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # ------------------------------------------------------------
    # 11 Orthogonal Factors across all 9 dimensions (max pairwise |corr| <= 0.60!)
    # Let's avoid putting BOTH dist_ma20 and hr10_t with |corr|=0.65;
    # Use:
    #   F1 [D6] Turnover Contraction (d6_turn_pct_t)
    #   F2 [D2] Volume Dry-up vs Wave Peak (d2_vol_ratio_pk)
    #   F3 [D2] MA20 Cooling & Support (d2_dist_ma20)
    #   F4 [D5] Abn Pressure & Release (d5_hr10_released = hr10_t - min_hr10_wave, orthogonal to dist_ma20!)
    #   F5 [D2] Tight Consolidation Amplitude (d2_amp_t)
    #   F6 [D6] Margin Lock Ratio (d6_rzye_vs_amt: when margin-elig, >8x +5, <2x -4; 0 if non-margin)
    #   F7 [D8] Market Anti-Zhaban & Tail-Wind (d8_mkt_zhaban_rate_t & d8_mkt_ew_ret_t)
    #   F8 [D4] Sector Anti-Overheat (d4_sw2_ex5_t & d4_sw2_zt_10d)
    #   F9 [D3] LHB Anti-Lhasa Purity (d3_lhasa_max_eod)
    #  F10 [D7] Main Business Concentration (d7_main_rev_pct)
    #  F11 [D1] Board Regime & Liquidity Capacity (is_20==0 & wave_peak_amt_yi)
    # ------------------------------------------------------------
    turn = out["d6_turn_pct_t"].to_numpy(float)
    vpk = out["d2_vol_ratio_pk"].to_numpy(float)
    dma20 = out["d2_dist_ma20"].to_numpy(float)
    h10_rel = out["d5_hr10_released"].to_numpy(float)
    min_h10 = out["d5_min_hr10_wave"].to_numpy(float)
    h10 = out["d5_hr10_t"].to_numpy(float)
    amp = out["d2_amp_t"].to_numpy(float)
    rz_rat = out["d6_rzye_vs_amt"].to_numpy(float)
    zb = out["d8_mkt_zhaban_rate_t"].to_numpy(float)
    mew = out["d8_mkt_ew_ret_t"].to_numpy(float)
    sw2ex = out["d4_sw2_ex5_t"].fillna(0.0).to_numpy(float)
    lhd = out["d3_lhb_days_eod"].to_numpy(float)
    lhm = out["d3_lhasa_max_eod"].to_numpy(float)
    revp = out["d7_main_rev_pct"].fillna(0.5).to_numpy(float)
    is20 = out["is_20"].to_numpy(float)
    pkamt = out["d1_pk_amt_yi"].to_numpy(float)
    r1 = out["d2_ret1_t"].to_numpy(float)
    clv = out["d2_clv_t"].to_numpy(float)

    # Card U1_11F (for Press-Abnormal Restart EOD Pool U1):
    # Calibrate Base = 37, Max 10Y = 37 + 16 + 12 + 8 + 7 + 5 + 4 + 6 + 3 + 3 + 5 = 106 (LHB +4, Margin +4)
    u_f1 = np.where(turn < 5.0, 16.0, np.where(turn < 8.0, 11.0, np.where(turn < 11.0, 5.0, np.where(turn >= 16.0, -15.0, 0.0))))
    u_f2 = np.where(vpk < 0.25, 12.0, np.where(vpk < 0.40, 6.0, np.where(vpk >= 0.70, -10.0, 0.0)))
    u_f3 = np.where(dma20 <= 0.05, 8.0, np.where(dma20 <= 0.12, 4.0, np.where(dma20 >= 0.25, -10.0, 0.0)))
    u_f4 = np.where(h10_rel >= 0.50, 7.0, np.where(h10_rel >= 0.30, 4.0, np.where(h10 < 0.25, -8.0, 0.0)))
    u_f5 = np.where(amp <= 0.055, 5.0, np.where(amp >= 0.10, -6.0, 0.0))
    u_f6 = np.where(np.isfinite(rz_rat) & (rz_rat >= 8.0), 4.0, np.where(np.isfinite(rz_rat) & (rz_rat < 2.0), -4.0, 0.0))
    u_f7 = np.where((zb <= 0.25) & (mew >= 0.0), 6.0, np.where((zb >= 0.38) | (mew <= -0.01), -10.0, 0.0))
    u_f8 = np.where(sw2ex >= 0.05, -6.0, np.where(sw2ex < 0.02, 3.0, 0.0))
    u_f9 = np.where(lhm >= 0.25, -12.0, np.where((lhd > 0) & (lhm < 0.10), 4.0, 0.0))
    u_f10 = np.where(revp >= 0.60, 3.0, np.where(revp < 0.30, -2.0, 0.0))
    u_f11 = np.where(is20 == 0, 5.0, -5.0) + np.where(pkamt >= 8.0, 2.0, 0.0)
    out["sc_u1_11f"] = np.clip(35.0 + u_f1 + u_f2 + u_f3 + u_f4 + u_f5 + u_f6 + u_f7 + u_f8 + u_f9 + u_f10 + u_f11, 0.0, 100.0)

    # Also build Card W_12F (Zero hard gates! Wide Pool EOD, putting Press-Abn + Bullish Restart inside the score!)
    # Base = 26: F1(14)+F2(12)+F3(8)+F4_press(14)+F5_impulse(10)+F6_amp(4)+F7_margin(4)+F8_mkt(6)+F9_sw2(3)+F10_lhb(4)+F11_biz(2)+F12_board(5)
    w_f4 = np.where((min_h10 <= 0.18) & (h10 >= 0.30), 14.0, np.where((min_h10 <= 0.28) & (h10 >= 0.20), 8.0, np.where(min_h10 > 0.50, -10.0, 0.0)))
    w_f5 = np.where((r1 >= 0.025) & (clv >= 0.55), 10.0, np.where((r1 >= 0.01) & (clv >= 0.50), 4.0, np.where(r1 < -0.01, -8.0, 0.0)))
    out["sc_wide_12f"] = np.clip(24.0 + u_f1 + u_f2 + u_f3 + w_f4 + w_f5 + u_f5 + u_f6 + u_f7 + u_f8 + u_f9 + u_f10 + u_f11, 0.0, 100.0)

    # Store component dict on out for corr check
    out.attrs["u1_comps"] = pd.DataFrame({
        "f1_turn": u_f1, "f2_vol": u_f2, "f3_ma20": u_f3, "f4_hr10rel": u_f4, "f5_amp": u_f5,
        "f6_margin": u_f6, "f7_mkt": u_f7, "f8_sw2": u_f8, "f9_lhb": u_f9, "f10_biz": u_f10, "f11_board_cap": u_f11,
    })
    return out


def main() -> None:
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    dates, csi = d["dates"], d["csi300_c"]

    df_all = pd.read_parquet(CACHE_DIR / "v2_candidates_220f.parquet")
    df_is = df_all[(df_all["date"] >= "2021-01-01") & (df_all["date"] <= "2023-12-31") & (df_all["true_veto_eod"] == 0)].copy()

    # 1. Check w2tr_ret NaNs
    nans = df_is["w2tr_ret"].isna().sum()
    print(f"w2tr_ret NaNs in IS: {nans} / {len(df_is)}")
    if nans > 0:
        print(df_is[df_is["w2tr_ret"].isna()][["date", "code", "name", "w2tr_ex"]].head(5))

    df_is = compute_final_cards_is(df_is)
    corr_u1 = df_is.attrs["u1_comps"].corr().round(2)
    print("\n=== Max off-diagonal correlation in U1 11F Scorecard ===")
    c_vals = corr_u1.to_numpy().copy()
    np.fill_diagonal(c_vals, 0.0)
    print(f"Max |corr| = {np.max(np.abs(c_vals)):.3f}")
    print(corr_u1.to_string())

    u1_m = (df_is["b4_eod"] == 1) | ((df_is["min_hr10_wave"] <= 0.25) & (df_is["hr10_t"] >= 0.20) & (df_is["ret1_t"] >= 0.02) & (df_is["clv_t"] >= 0.50))
    u1_is = df_is[u1_m].copy()

    # Monotonicity tables in IS
    for name, sub, scc in [("U1_11F", u1_is, "sc_u1_11f"), ("Wide_12F", df_is, "sc_wide_12f")]:
        print(f"\n--- IS Monotonicity [{name}] -> X_TP15 (30bps) ---")
        for lo, hi, lbl in [(-99, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 999, ">=90")]:
            g = sub[(sub[scc] >= lo) & (sub[scc] < hi)]
            if len(g) == 0:
                continue
            nr = (1.0 + g["eod_X_TP15_ret"].dropna().to_numpy(float)) * 0.997 - 1.0
            ew = (1.0 + g.groupby("date")["eod_X_TP15_ret"].mean().dropna().to_numpy(float)) * 0.997 - 1.0
            wr = (nr > 0).mean() * 100
            aw = nr[nr > 0].mean() if (nr > 0).any() else 0.0
            al = -nr[nr <= 0].mean() if (nr <= 0).any() else 0.0
            plr = aw / al if al > 1e-9 else 99.0
            print(f"  {lbl:6s}: n={len(g):5d} (days={len(ew):3d}) | mean={nr.mean()*100:+6.2f}% | ew={ew.mean()*100:+6.2f}% | wr={wr:5.1f}% | plr={plr:5.2f} | med_amt={g['amt_t_yi'].median():5.2f}yi | pk_amt={g['wave_peak_amt_yi'].median():5.2f}yi")

    # S1/S2/EW matrix in IS
    print("\n=== IS (2021-2023) S1 / S2 / EW Matrix for U1_11F & Wide_12F ===")
    rows = []
    ex_specs = [("X_TP15", "eod_X_TP15_ret", "eod_X_TP15_ex"), ("X_TP25", "eod_X_TP25_ret", "eod_X_TP25_ex"),
                ("X_T5", "ext_X_T5_ret", "ext_X_T5_ex"), ("X_T10", "ext_X_T10_ret", "ext_X_T10_ex"),
                ("X_WAVE2_TRAIL", "w2tr_ret", "w2tr_ex")]
    for lbl, sub, rkc in [
        ("U1_11F>=75", u1_is[u1_is["sc_u1_11f"] >= 75], "sc_u1_11f"),
        ("U1_11F>=80", u1_is[u1_is["sc_u1_11f"] >= 80], "sc_u1_11f"),
        ("U1_11F>=85", u1_is[u1_is["sc_u1_11f"] >= 85], "sc_u1_11f"),
        ("Wide_12F>=80", df_is[df_is["sc_wide_12f"] >= 80], "sc_wide_12f"),
        ("Wide_12F>=85", df_is[df_is["sc_wide_12f"] >= 85], "sc_wide_12f"),
        ("Wide_12F>=90", df_is[df_is["sc_wide_12f"] >= 90], "sc_wide_12f"),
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
    print(pd.DataFrame(rows).sort_values(["s1_ex3", "ew_ex3"], ascending=[False, False]).head(25).to_string(index=False))


if __name__ == "__main__":
    main()

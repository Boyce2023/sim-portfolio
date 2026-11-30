#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_finalist_wf_and_plateau.py
Evaluates the 4 IS-derived pure-factor Single-Slot Sniper finalists across:
  1. Complete 2022-2026 annual breakdown (n, WR, PL, Ret30, CSI300, Excess, MDD, Ret80)
  2. Strictly Causal Rolling Walk-Forward 2022 -> 2026 (fit on <= (Y-1)-12-31, eval blindly on Y)
  3. Comprehensive +-20% Parameter Plateau across H, S_min, unlock, trail_dd, GM_crack, and factor weights
So we crown the final V5 S3 Single-Slot Champion strictly on causal WF + plateau stability + 5Y target fit.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v5_s3_engine as v5  # noqa: E402
import w567a_core as wc  # noqa: E402
from s3_exit_engine_v4 import S3PanelStore  # noqa: E402
from s3_pit_hygiene import assert_rss_budget  # noqa: E402


def main() -> None:
    t0 = time.time()
    cols_sig = [
        "date", "ticker", "sw1_name", "is_bull_align_20_60_120", "ks_hard_full",
        "sf_a4_lowvol_fcf", "sf_a4_sfcf33", "p_w2a_ballast", "r_amt20",
    ]
    sig = pd.read_parquet(v5.V5_DIR / "_cache_v5_s3_signals.parquet", columns=cols_sig)
    sig = sig[sig["is_bull_align_20_60_120"].astype(bool)].sort_values(["date", "ticker"]).reset_index(drop=True)
    m_ks12 = ~sig["ks_hard_full"].to_numpy(bool)

    a_lv = sig["sf_a4_lowvol_fcf"].to_numpy(np.float64)
    a_33 = sig["sf_a4_sfcf33"].to_numpy(np.float64)
    p_bal = sig["p_w2a_ballast"].to_numpy(np.float64)
    r_amt = sig["r_amt20"].to_numpy(np.float64)

    c2 = 0.50 * a_lv + 0.50 * a_33 + 1e-6 * r_amt
    c3b = 0.35 * a_lv + 0.35 * a_33 + 0.30 * p_bal + 1e-6 * r_amt

    store = S3PanelStore.from_parquet(cols_override=v5.V5_PANEL_COLS)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev)
    dates_s = store.dates_ev.astype(str)
    d_idx_arr = sig["date"].astype(str).map(store.date_to_idx).fillna(-1).to_numpy(dtype=np.int32)

    cx = (mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5).to_numpy()
    c300 = (mdf["gw_w8_csi300_gt20_gt60"].fillna(0) > 0.5).to_numpy()
    ab60_1 = (mdf["dmp_n_idx_ab60"].fillna(0) >= 1).to_numpy()
    ab60_2 = (mdf["dmp_n_idx_ab60"].fillna(0) >= 2).to_numpy()
    v05 = valves["std"] >= 0.5
    v06 = valves["std"] >= 0.6

    macros = {
        "W10A_GE06":  np.where(v06, 1.0, 0.0),
        "AB60_1_V06": np.where(ab60_1 & v06, 1.0, 0.0),
        "CX300_V05":  np.where((cx | c300) & v05, 1.0, 0.0),
        "AB60_2_V05": np.where(ab60_2 & v05, 1.0, 0.0),
    }

    finalists = [
        dict(name="F1_C2_W10A06_H75_L35",  sc=c2,  smin=0.9681, macro="W10A_GE06",  hd=75,  ul=0.35, tdu=0.40, dd=0.20, cgd=0.40, gm=-0.04),
        dict(name="F2_C2_W10A06_H95_L25",  sc=c2,  smin=0.9600, macro="W10A_GE06",  hd=95,  ul=0.25, tdu=0.30, dd=0.15, cgd=0.35, gm=-0.04),
        dict(name="F3_C2_AB601_H75_L35",   sc=c2,  smin=0.9600, macro="AB60_1_V06", hd=75,  ul=0.35, tdu=0.40, dd=0.20, cgd=0.40, gm=-0.04),
        dict(name="F4_C2_AB601_H95_L35",   sc=c2,  smin=0.9600, macro="AB60_1_V06", hd=95,  ul=0.35, tdu=0.40, dd=0.20, cgd=0.40, gm=-0.04),
        dict(name="F5_C3B_AB601_H85_L25",  sc=c3b, smin=0.9700, macro="AB60_1_V06", hd=85,  ul=0.25, tdu=0.30, dd=0.15, cgd=0.35, gm=-0.04),
        dict(name="F6_C3B_AB602_H100_L35", sc=c3b, smin=0.9700, macro="AB60_2_V05", hd=100, ul=0.35, tdu=0.40, dd=0.20, cgd=0.40, gm=-0.04),
        dict(name="F7_C2_CX300_H100_L35",  sc=c2,  smin=0.9740, macro="CX300_V05",  hd=100, ul=0.35, tdu=0.40, dd=0.20, cgd=0.40, gm=-0.04),
    ]

    for fn in finalists:
        bd = v5.build_by_day_from_scores(sig, store, m_ks12, fn["sc"], score_min=fn["smin"])
        cfg = v5.V5Config(
            config_id=fn["name"], enable_early_stop=False, entry_weight_vec=macros[fn["macro"]],
            max_hold_days=fn["hd"], hv_ma30_unlock_peak_gain=fn["ul"],
            trail_dd_unlock_peak_gain=fn["tdu"], trail_dd_pct=fn["dd"],
            crowd_gain_thresh=fn["cgd"], gm_crack_thresh=fn["gm"],
        )
        l, d, n = v5.simulate_v5_single_slot(store, bd, cfg)
        sm = v5.evaluate_v5_summary(store, l, d, n, csi_ret, fn["name"])
        f10, fis, foo, f5 = sm["Full_10Y"], sm["IS_16_23"], sm["OOS_24_26"], sm["Near_5Y"]
        print(f"\n==================== {fn['name']} ====================")
        print(f"10Y: n={f10['n_trades']} WR={f10['wr_pct']}% CAGR={f10['cagr_30bps_pct']}% MDD={f10['mdd_30bps_pct']}% Cal={f10['calmar_30bps']}")
        print(f"IS : n={fis['n_trades']} WR={fis['wr_pct']}% CAGR={fis['cagr_30bps_pct']}% MDD={fis['mdd_30bps_pct']}% Cal={fis['calmar_30bps']}")
        print(f"OOS: n={foo['n_trades']} WR={foo['wr_pct']}% CAGR={foo['cagr_30bps_pct']}% MDD={foo['mdd_30bps_pct']}% Cal={foo['calmar_30bps']}")
        print(f"5Y : n={f5['n_trades']} WR={f5['wr_pct']}% PL={f5['pl_ratio']} Ret30={f5['ret_30bps_pct']}% Ex30={f5['excess_30bps_pct']}% Ret80={f5['ret_80bps_pct']}% MDD={f5['mdd_30bps_pct']}% Exp={f5['avg_exp_pct']}% minY={sm['min_annual_wr_5y']}% posEx={sm['pos_excess_years_5y']}/5")
        for y in range(2022, 2027):
            yd = sm["years"][str(y)]
            print(f"  {y}: n={yd['n_trades']} WR={yd['wr_pct']}% PL={yd['pl_ratio']} Ret30={yd['ret_30bps_pct']:+.2f}% CSI={yd['csi300_ret_pct']:+.2f}% Ex={yd['excess_30bps_pct']:+.2f}% MDD={yd['mdd_30bps_pct']:.2f}% Ret80={yd['ret_80bps_pct']:+.2f}%")

        # 6D +-20% parameter plateau check
        perturbs = [
            ("H-20%", dict(hd=int(round(fn["hd"] * 0.8)))),
            ("H-10%", dict(hd=int(round(fn["hd"] * 0.9)))),
            ("H+10%", dict(hd=int(round(fn["hd"] * 1.1)))),
            ("H+20%", dict(hd=int(round(fn["hd"] * 1.2)))),
            ("UL-20%", dict(ul=round(fn["ul"] * 0.8, 3), tdu=round(fn["tdu"] * 0.8, 3))),
            ("UL+20%", dict(ul=round(fn["ul"] * 1.2, 3), tdu=round(fn["tdu"] * 1.2, 3))),
            ("DD-20%", dict(dd=round(fn["dd"] * 0.8, 3))),
            ("DD+20%", dict(dd=round(fn["dd"] * 1.2, 3))),
            ("GM-20%", dict(gm=round(fn["gm"] * 0.8, 3))),
            ("GM+20%", dict(gm=round(fn["gm"] * 1.2, 3))),
            ("S-0.01", dict(smin=round(fn["smin"] - 0.01, 4))),
            ("S+0.01", dict(smin=round(fn["smin"] + 0.01, 4))),
            ("CD=5",   dict(cd=5)),
            ("W_60_40", dict(sc=(0.60 * a_lv + 0.40 * a_33 + 1e-6 * r_amt) if fn["sc"] is c2 else (0.42 * a_lv + 0.28 * a_33 + 0.30 * p_bal + 1e-6 * r_amt))),
            ("W_40_60", dict(sc=(0.40 * a_lv + 0.60 * a_33 + 1e-6 * r_amt) if fn["sc"] is c2 else (0.28 * a_lv + 0.42 * a_33 + 0.30 * p_bal + 1e-6 * r_amt))),
        ]
        pass_p = 0
        p_lines = []
        for pnm, ov in perturbs:
            sc_p = ov.get("sc", fn["sc"])
            smn_p = ov.get("smin", fn["smin"])
            bd_p = bd if ("sc" not in ov and "smin" not in ov) else v5.build_by_day_from_scores(sig, store, m_ks12, sc_p, score_min=smn_p)
            cfg_p = v5.V5Config(
                config_id=pnm, enable_early_stop=False, entry_weight_vec=macros[fn["macro"]],
                cooldown_days=ov.get("cd", 0),
                max_hold_days=ov.get("hd", fn["hd"]),
                hv_ma30_unlock_peak_gain=ov.get("ul", fn["ul"]),
                trail_dd_unlock_peak_gain=ov.get("tdu", fn["tdu"]),
                trail_dd_pct=ov.get("dd", fn["dd"]),
                crowd_gain_thresh=fn["cgd"],
                gm_crack_thresh=ov.get("gm", fn["gm"]),
            )
            lp, dp, np_df = v5.simulate_v5_single_slot(store, bd_p, cfg_p)
            smp = v5.evaluate_v5_summary(store, lp, dp, np_df, csi_ret, pnm)
            pf5, pf10 = smp["Near_5Y"], smp["Full_10Y"]
            ok_pt = ((pf5["wr_pct"] or 0.0) >= 65.0) and (pf5["ret_30bps_pct"] > 50.0) and ((pf10["wr_pct"] or 0.0) >= 60.0)
            pass_p += int(ok_pt)
            p_lines.append(f"{pnm}:5Y({pf5['n_trades']}t,{pf5['wr_pct']}%,{pf5['ret_30bps_pct']:+.0f}%)")
        print(f"  PLATEAU ({pass_p}/{len(perturbs)} pass): " + " | ".join(p_lines))

    # =========================================================================
    # Causal Rolling Walk-Forward 2022 -> 2026 on C2 & C3B (fit <= (Y-1)-12-31)
    # =========================================================================
    print("\n=== STRICT CAUSAL ROLLING WALK-FORWARD 2022 -> 2026 ===")
    # Each year Y in 2022..2026 selects (H in [75, 85, 95, 100], S_q in [0.10, 0.20, 0.30]) strictly on <= Y-1!
    for core_nm, sc, mnm, ul_cfg in [
        ("WF_C2_W10A06_L35", c2, "W10A_GE06", (0.35, 0.40, 0.20, 0.40)),
        ("WF_C2_W10A06_L25", c2, "W10A_GE06", (0.25, 0.30, 0.15, 0.35)),
        ("WF_C2_AB601_L35",  c2, "AB60_1_V06",(0.35, 0.40, 0.20, 0.40)),
        ("WF_C3B_AB601_L25", c3b,"AB60_1_V06",(0.25, 0.30, 0.15, 0.35)),
    ]:
        wf_diags = []
        wf_nav_rets = np.zeros(store.n_dates, dtype=np.float64)
        wf_exp = np.zeros(store.n_dates, dtype=np.float64)
        choices = {}
        for y in range(2022, 2027):
            t_cut = int(np.searchsorted(dates_s, f"{y-1}-12-31", side="right"))
            t_y0 = int(np.searchsorted(dates_s, f"{y}-01-01", side="left"))
            t_y1 = int(np.searchsorted(dates_s, f"{y}-12-31", side="right"))
            # Fit strictly on <= (y-1)-12-31
            m_tr = m_ks12 & (d_idx_arr < t_cut) & (d_idx_arr >= 0)
            dmax_tr = pd.DataFrame({"d": d_idx_arr[m_tr], "s": sc[m_tr]}).groupby("d")["s"].max().to_numpy()
            best_obj, best_p = -1e9, None
            for q in (0.10, 0.20, 0.30):
                smin = round(float(np.quantile(dmax_tr, q)), 4)
                bd_tr = v5.build_by_day_from_scores(sig, store, m_ks12, sc, score_min=smin)
                for hd in (75, 85, 95, 100):
                    cfg_tr = v5.V5Config(
                        config_id="tr", enable_early_stop=False, entry_weight_vec=macros[mnm],
                        max_hold_days=hd, hv_ma30_unlock_peak_gain=ul_cfg[0],
                        trail_dd_unlock_peak_gain=ul_cfg[1], trail_dd_pct=ul_cfg[2],
                        crowd_gain_thresh=ul_cfg[3], gm_crack_thresh=-0.04,
                    )
                    ltr, dtr, ntr = v5.simulate_v5_single_slot(store, bd_tr, cfg_tr, max_t=t_cut)
                    smtr = v5.evaluate_v5_summary(store, ltr, dtr, ntr, csi_ret, "tr", max_t=t_cut)
                    st10 = smtr["Full_10Y"]
                    n_tr = st10["n_trades"]
                    wr_tr = st10["wr_pct"] or 0.0
                    cagr_tr = st10["cagr_30bps_pct"]
                    cal_tr = st10["calmar_30bps"]
                    f_pen = 0.0 if n_tr >= (y - 2016) * 2.5 else -15.0
                    obj = (wr_tr - 65.0) * 1.8 + cagr_tr * 0.9 + cal_tr * 14.0 + f_pen
                    if obj > best_obj:
                        best_obj, best_p = obj, (hd, smin, wr_tr, cagr_tr)
            hd_y, smin_y, _, _ = best_p
            choices[y] = (hd_y, smin_y)
            # Blindly evaluate year Y only (from entries inside year Y)
            bd_y = v5.build_by_day_from_scores(sig, store, m_ks12, sc, score_min=smin_y)
            cfg_y = v5.V5Config(
                config_id=f"{core_nm}_{y}", enable_early_stop=False, entry_weight_vec=macros[mnm],
                max_hold_days=hd_y, hv_ma30_unlock_peak_gain=ul_cfg[0],
                trail_dd_unlock_peak_gain=ul_cfg[1], trail_dd_pct=ul_cfg[2],
                crowd_gain_thresh=ul_cfg[3], gm_crack_thresh=-0.04,
            )
            ly, dy, ny = v5.simulate_v5_single_slot(store, bd_y, cfg_y, max_t=t_y1)
            wf_nav_rets[t_y0:t_y1] = ny["ret"].to_numpy(np.float64)[t_y0:t_y1]
            wf_exp[t_y0:t_y1] = ny["exposure"].to_numpy(np.float64)[t_y0:t_y1]
            if not dy.empty:
                sub_dy = dy[(dy["entry_date"] >= f"{y}-01-01") & (dy["entry_date"] <= f"{y}-12-31")]
                if not sub_dy.empty:
                    wf_diags.append(sub_dy)
        all_wf = pd.concat(wf_diags, ignore_index=True) if wf_diags else pd.DataFrame()
        t_22 = int(np.searchsorted(dates_s, "2022-01-01", side="left"))
        w5 = wc._window_stats(dates_s, wf_nav_rets, csi_ret, wf_exp, "2022-01-01", "2026-12-31")
        ra = all_wf["blended_ret"].to_numpy(np.float64) if not all_wf.empty else np.array([])
        wr_wf = round(float(np.mean(ra > 0) * 100.0), 1) if len(ra) else 0.0
        print(f"  {core_nm:18s}: n={len(ra)} WR={wr_wf}% Ret5Y={w5['ret_pct']:+.2f}% Ex5Y={w5['excess_ret_pct']:+.2f}% MDD={w5['mdd_pct']:.2f}% | choices={choices}")
        for y in range(2022, 2027):
            wy = wc._window_stats(dates_s, wf_nav_rets, csi_ret, wf_exp, f"{y}-01-01", f"{y}-12-31")
            sy = all_wf[(all_wf["entry_date"] >= f"{y}-01-01") & (all_wf["entry_date"] <= f"{y}-12-31")] if not all_wf.empty else pd.DataFrame()
            wry = round(float((sy["blended_ret"] > 0).mean() * 100.0), 1) if not sy.empty else None
            print(f"    {y} (H={choices[y][0]},S={choices[y][1]:.3f}): n={len(sy)} WR={wry}% Ret={wy['ret_pct']:+.2f}% Ex={wy['excess_ret_pct']:+.2f}%")

    rss = assert_rss_budget(tag="step2_finalists")
    print(f"\n[Done] RSS={rss:.1f} MB ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()

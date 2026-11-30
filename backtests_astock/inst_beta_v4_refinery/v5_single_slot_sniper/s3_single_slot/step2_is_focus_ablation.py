#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_is_focus_ablation.py
Focused strictly-IS optimization around pure LowVol-FCF + EarningsYield (C2_LVFCF_SFCF33)
and 1-partner minimalist 3F cores (zero nl10y/IS-overfit bells, zero -12% mechanical stop).
Tests:
  - Macros: CX_V05, CX300_V05, ANY3_V05, AB60_2_V05, W10A_GE06
  - Anti-bubble cap: G1_KS12 vs G1B_KS12_VOL45 (vol_60d <= 0.45, avoiding speculative vol traps without excluding steady low-vol compounders!)
  - Score conviction gates: S=0.0, 0.94, 0.96, 0.974, 0.980
  - Pure buy-side exits: H=75, 80, 90, 100 with GM4 (-4pp crack) vs GM2 (-2pp)
Locks top candidates strictly on IS (<=2023-12-31), then prints blind OOS (2024-2026) & 5Y (2022-2026).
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

import gc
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

V5_DIR = v5.V5_DIR
SIG_PARQ = V5_DIR / "_cache_v5_s3_signals.parquet"


def main() -> None:
    t0 = time.time()
    cols_sig = [
        "date", "ticker", "is_bull_align_20_60_120", "ks_hard_full", "ks_hygiene_4",
        "sf_a4_lowvol_fcf", "sf_a4_sfcf33", "sf_a4_sfcf16", "sf_a4_sfcf40",
        "sf_a4_ebit_ev", "sf_a5_dist_ath", "p_w2a_ballast", "rk_pm_fp",
        "vol_60d", "r_amt20", "top50_pm_cnt",
    ]
    sig = pd.read_parquet(SIG_PARQ, columns=cols_sig)
    sig = sig[sig["is_bull_align_20_60_120"].astype(bool)].sort_values(["date", "ticker"]).reset_index(drop=True)

    store = S3PanelStore.from_parquet(cols_override=v5.V5_PANEL_COLS, cutoff_date=None)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=None)
    dates_ev_s = store.dates_ev.astype(str)
    t_is_end = int(np.searchsorted(dates_ev_s, "2023-12-31", side="right"))

    tkr_to_tid = {t: i for i, t in enumerate(store.ticker_vocab)}
    t_idx_arr = sig["ticker"].astype(str).map(tkr_to_tid).fillna(-1).to_numpy(dtype=np.int32)
    d_idx_arr = sig["date"].astype(str).map(store.date_to_idx).fillna(-1).to_numpy(dtype=np.int32)

    cx = (mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5).to_numpy()
    c300 = (mdf["gw_w8_csi300_gt20_gt60"].fillna(0) > 0.5).to_numpy()
    c1k = (mdf["gw_w8_csi1000_gt20_gt60"].fillna(0) > 0.5).to_numpy()
    ab60_2 = (mdf["dmp_n_idx_ab60"].fillna(0) >= 2).to_numpy()
    v05 = valves["std"] >= 0.5
    v06 = valves["std"] >= 0.6

    macros = {
        "CX_V05":     np.where(cx & v05, 1.0, 0.0),
        "CX300_V05":  np.where((cx | c300) & v05, 1.0, 0.0),
        "ANY3_V05":   np.where((cx | c300 | c1k) & v05, 1.0, 0.0),
        "AB60_2_V05": np.where(ab60_2 & v05, 1.0, 0.0),
        "W10A_GE06":  np.where(v06, 1.0, 0.0),
    }

    m_ks12 = ~sig["ks_hard_full"].to_numpy(bool)
    m_vol45 = m_ks12 & (sig["vol_60d"].to_numpy(np.float64) <= 0.45)
    m_vol40 = m_ks12 & (sig["vol_60d"].to_numpy(np.float64) <= 0.40)
    m_pm_le10 = m_vol45 & (sig["top50_pm_cnt"].to_numpy(np.float64) <= 10.0)
    gates = {
        "G1_KS12":    m_ks12,
        "G1B_VOL45":  m_vol45,
        "G1C_VOL40":  m_vol40,
        "G1D_V45_PM": m_pm_le10,
    }

    a_lv = sig["sf_a4_lowvol_fcf"].to_numpy(np.float64)
    a_33 = sig["sf_a4_sfcf33"].to_numpy(np.float64)
    a_16 = sig["sf_a4_sfcf16"].to_numpy(np.float64)
    a_40 = sig["sf_a4_sfcf40"].to_numpy(np.float64)
    a_eb = sig["sf_a4_ebit_ev"].to_numpy(np.float64)
    a_ath = sig["sf_a5_dist_ath"].to_numpy(np.float64)
    p_bal = sig["p_w2a_ballast"].to_numpy(np.float64)
    r_amt = sig["r_amt20"].to_numpy(np.float64)

    cores = {
        "C2_LVFCF_33":        0.50 * a_lv + 0.50 * a_33 + 1e-6 * r_amt,
        "C2_BAL_33":          0.50 * p_bal + 0.50 * a_33 + 1e-6 * r_amt,
        "C3_LVFCF_33_BAL":    0.35 * a_lv + 0.35 * a_33 + 0.30 * p_bal + 1e-6 * r_amt,
        "C3_LVFCF_33_40":     0.40 * a_lv + 0.40 * a_33 + 0.20 * a_40 + 1e-6 * r_amt,
        "C3_LVFCF_33_EBIT":   0.40 * a_lv + 0.40 * a_33 + 0.20 * a_eb + 1e-6 * r_amt,
        "C3_LVFCF_33_ATH15":  0.425 * a_lv + 0.425 * a_33 + 0.15 * a_ath + 1e-6 * r_amt,
        "C3_LVFCF_33_16_15":  0.425 * a_lv + 0.425 * a_33 + 0.15 * a_16 + 1e-6 * r_amt,
    }
    del sig
    gc.collect()

    exits = {
        "E_H75_GM4":  dict(max_hold_days=75,  hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40, trail_dd_pct=0.20, crowd_gain_thresh=0.40, gm_crack_thresh=-0.04),
        "E_H80_GM4":  dict(max_hold_days=80,  hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40, trail_dd_pct=0.20, crowd_gain_thresh=0.40, gm_crack_thresh=-0.04),
        "E_H90_GM4":  dict(max_hold_days=90,  hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40, trail_dd_pct=0.20, crowd_gain_thresh=0.40, gm_crack_thresh=-0.04),
        "E_H100_GM4": dict(max_hold_days=100, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40, trail_dd_pct=0.20, crowd_gain_thresh=0.40, gm_crack_thresh=-0.04),
        "E_H100_GM2": dict(max_hold_days=100, hv_ma30_unlock_peak_gain=0.35, trail_dd_unlock_peak_gain=0.40, trail_dd_pct=0.20, crowd_gain_thresh=0.40, gm_crack_thresh=-0.02),
    }

    def _by_day(mask, sc, smin=0.0):
        m = mask & (d_idx_arr >= 0) & (t_idx_arr >= 0)
        if smin > 0:
            m = m & (sc >= smin)
        da, ta, sa = d_idx_arr[m], t_idx_arr[m], sc[m]
        order = np.lexsort((ta, -sa, da))
        da, ta, sa = da[order], ta[order], sa[order]
        out = {}
        chg = np.flatnonzero(da[1:] != da[:-1]) + 1
        for a, b in zip(np.concatenate([[0], chg]), np.concatenate([chg, [len(da)]])):
            out[int(da[a])] = (ta[a:min(b, a + 10)], sa[a:min(b, a + 10)])
        return out

    rows_is = []
    is_mask = d_idx_arr < t_is_end
    for cname, sc in cores.items():
        for gname, gmask in gates.items():
            # Causal IS daily max quantiles
            m_is = gmask & is_mask & (d_idx_arr >= 0)
            dmax = pd.DataFrame({"d": d_idx_arr[m_is], "s": sc[m_is]}).groupby("d")["s"].max().to_numpy()
            s_cands = [0.0, round(float(np.quantile(dmax, 0.15)), 4), round(float(np.quantile(dmax, 0.30)), 4)]
            for smin in s_cands:
                bd = _by_day(gmask, sc, smin=smin)
                for mname, wv in macros.items():
                    for ename, ep in exits.items():
                        cid = f"{cname}__{gname}__S{smin:.3f}__{mname}__{ename}"
                        cfg = v5.V5Config(config_id=cid, enable_early_stop=False, entry_weight_vec=wv, **ep)
                        l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg, max_t=t_is_end)
                        sm = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, cid, max_t=t_is_end)
                        fis = sm["IS_16_23"]
                        n_is = fis["n_trades"]
                        if n_is < 18 or n_is > 44:
                            continue
                        wr_is = fis["wr_pct"] or 0.0
                        if wr_is < 70.0:
                            continue
                        cagr_is = fis["cagr_30bps_pct"]
                        cal_is = fis["calmar_30bps"]
                        y22, y23 = sm["years"]["2022"], sm["years"]["2023"]
                        wr22 = y22["wr_pct"] if y22["wr_pct"] is not None else 0.0
                        wr23 = y23["wr_pct"] if y23["wr_pct"] is not None else 0.0
                        yrs_is = [sm["years"][str(y)]["wr_pct"] for y in range(2016, 2024) if sm["years"][str(y)]["n_trades"] > 0]
                        min_is_yr = min(yrs_is) if yrs_is else 0.0
                        # Reward sweet 24-38 IS trades (3.0-4.8/yr) AND high WR/Calmar/22-23 stability
                        f_bonus = 10.0 if (24 <= n_is <= 38) else 0.0
                        obj = (wr_is - 70.0) * 2.0 + cagr_is * 0.9 + cal_is * 14.0 + 0.25 * (wr22 + wr23 - 130.0) + 0.15 * min_is_yr + f_bonus
                        rows_is.append({
                            "cid": cid, "core": cname, "gate": gname, "s_min": smin, "macro": mname, "exit": ename,
                            "n_is": n_is, "wr_is": wr_is, "pl_is": fis["pl_ratio"],
                            "cagr_is": cagr_is, "mdd_is": fis["mdd_30bps_pct"], "cal_is": cal_is, "min_is_yr": min_is_yr,
                            "n_22": y22["n_trades"], "wr_22": wr22, "ret_22": y22["ret_30bps_pct"],
                            "n_23": y23["n_trades"], "wr_23": wr23, "ret_23": y23["ret_30bps_pct"],
                            "is_obj": round(obj, 2),
                        })

    df_is = pd.DataFrame(rows_is).sort_values("is_obj", ascending=False).reset_index(drop=True)
    df_is.to_csv(V5_DIR / "step2f_is_focus.csv", index=False)
    print(f"=== STEP 2 FOCUS IS TOP 25 (<=2023 ONLY, n_eligible={len(df_is)}) ===")
    print(df_is.head(25)[["cid", "n_is", "wr_is", "pl_is", "cagr_is", "mdd_is", "cal_is", "min_is_yr", "n_22", "wr_22", "n_23", "wr_23", "is_obj"]].to_string(index=False))

    # Blindly evaluate top 25 IS-locked distinct (core, gate, macro) + top 10 overall on OOS & 5Y
    picks = []
    seen = set()
    for r in df_is.itertuples(index=False):
        if len(picks) < 8:
            picks.append(r)
            seen.add((r.core, r.gate, r.macro))
        elif (r.core, r.gate, r.macro) not in seen:
            picks.append(r)
            seen.add((r.core, r.gate, r.macro))
        if len(picks) >= 28:
            break

    oos_rows = []
    print("\n=== STEP 2 FOCUS BLIND OOS (2024-2026) & NEAR 5Y (2022-2026) ===")
    for r in picks:
        bd = _by_day(gates[r.gate], cores[r.core], smin=float(r.s_min))
        cfg = v5.V5Config(config_id=r.cid, enable_early_stop=False, entry_weight_vec=macros[r.macro], **exits[r.exit])
        l30, d30, n30 = v5.simulate_v5_single_slot(store, bd, cfg)
        sm = v5.evaluate_v5_summary(store, l30, d30, n30, csi_ret, r.cid)
        f10, fis, foo, f5 = sm["Full_10Y"], sm["IS_16_23"], sm["OOS_24_26"], sm["Near_5Y"]
        yr_str = " | ".join(f"{str(y)[2:]}:{sm['years'][str(y)]['n_trades']}t/{sm['years'][str(y)]['wr_pct']}%/{sm['years'][str(y)]['ret_30bps_pct']:+.0f}%" for y in range(2022, 2027))
        print(f"{r.core:17s} {r.gate:10s} {r.macro:10s} S{r.s_min:.2f} {r.exit:10s} | 10Y:n={f10['n_trades']:2d} {f10['wr_pct']:4.1f}%/{f10['cagr_30bps_pct']:4.1f}% | IS:n={fis['n_trades']:2d} {fis['wr_pct']:4.1f}%/{fis['cagr_30bps_pct']:4.1f}% | OOS:n={foo['n_trades']:2d} {foo['wr_pct']:4.1f}%/{foo['cagr_30bps_pct']:4.1f}% | 5Y:n={f5['n_trades']:2d} wr={f5['wr_pct']:4.1f}% ret={f5['ret_30bps_pct']:5.1f}% mdd={f5['mdd_30bps_pct']:5.1f}% | {yr_str}")
        row = {
            "cid": r.cid, "core": r.core, "gate": r.gate, "s_min": r.s_min, "macro": r.macro, "exit": r.exit,
            "n_10y": f10["n_trades"], "wr_10y": f10["wr_pct"], "cagr_10y": f10["cagr_30bps_pct"], "mdd_10y": f10["mdd_30bps_pct"], "cal_10y": f10["calmar_30bps"],
            "n_is": fis["n_trades"], "wr_is": fis["wr_pct"], "cagr_is": fis["cagr_30bps_pct"], "cal_is": fis["calmar_30bps"],
            "n_oos": foo["n_trades"], "wr_oos": foo["wr_pct"], "cagr_oos": foo["cagr_30bps_pct"], "mdd_oos": foo["mdd_30bps_pct"],
            "n_5y": f5["n_trades"], "wr_5y": f5["wr_pct"], "pl_5y": f5["pl_ratio"], "ret_5y": f5["ret_30bps_pct"], "ex_5y": f5["excess_30bps_pct"], "mdd_5y": f5["mdd_30bps_pct"], "ret80_5y": f5["ret_80bps_pct"],
            "min_yr_wr_5y": sm["min_annual_wr_5y"], "pos_ex_5y": sm["pos_excess_years_5y"], "is_obj": r.is_obj,
        }
        for y in range(2022, 2027):
            yd = sm["years"][str(y)]
            row[f"n_{y}"], row[f"wr_{y}"], row[f"ret_{y}"], row[f"ex_{y}"] = yd["n_trades"], yd["wr_pct"], yd["ret_30bps_pct"], yd["excess_30bps_pct"]
        oos_rows.append(row)

    pd.DataFrame(oos_rows).to_csv(V5_DIR / "step2f_oos_blind.csv", index=False)
    rss = assert_rss_budget(tag="step2f")
    print(f"\n[Step 2 Focus Done] RSS={rss:.1f} MB ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Rounds 5-7: Scorecard Monotonicity (IS & VAL), Liquidity Crisis Cash Switch (VAL Ckpt 2), and Turnover Buffer."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_aux2 import build_aux_panel
from _hub_loader import WORK_DIR, build_core_panel
from _round4_scan import build_deferred_fwd_rets
from _scorecard_14f import S_MR_14F_SPEC, compute_scorecard_and_regime
from _sim_engine import PERIOD_SPECS, build_sell_masks, in_period_mask, simulate_basket_mtm, summarize_daily_returns

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def compute_monotonicity_table(
    score: np.ndarray,
    elig: np.ndarray,
    fwd3: np.ndarray,
    dates: np.ndarray,
    dip_mask: np.ndarray,
    period_names: tuple[str, ...],
    rt_bps: float = 25.0,
) -> dict[str, Any]:
    c = rt_bps / 10000.0
    bin_defs = [(-1, 35, "<35"), (35, 45, "35-45"), (45, 55, "45-55"), (55, 65, "55-65"), (65, 75, "65-75"), (75, 101, ">=75")]
    out: dict[str, Any] = {}
    for pname in period_names:
        pm = in_period_mask(dates, PERIOD_SPECS[pname])
        bin_rows, dec_rows = [], []
        # All clean days and Dip-impulse days monotonicity
        t_indices = np.flatnonzero(pm & dip_mask)
        # 6 score bins
        for lo, hi, lbl in bin_defs:
            vals = []
            for t in t_indices:
                m = elig[t] & np.isfinite(fwd3[t]) & (score[t] >= lo) & (score[t] < hi)
                if m.any():
                    vals.append(float(np.mean(fwd3[t, m])))
            if not vals:
                bin_rows.append({"bin": lbl, "days": 0, "gross_bps": None, "net25_bps": None, "wr_pct": None})
            else:
                arr = np.array(vals, float)
                net = (1.0 + arr) * (1.0 - c) - 1.0
                bin_rows.append({"bin": lbl, "days": int(len(arr)), "gross_bps": round(float(arr.mean() * 1e4), 1), "net25_bps": round(float(net.mean() * 1e4), 1), "wr_pct": round(float((net > 0).mean() * 100), 1)})
        # 10 cross-sectional deciles (D1 lowest .. D10 highest)
        dec_acc = [[] for _ in range(10)]
        for t in t_indices:
            idx = np.flatnonzero(elig[t] & np.isfinite(score[t]) & np.isfinite(fwd3[t]))
            if len(idx) < 50:
                continue
            ord_i = idx[np.argsort(score[t, idx], kind="mergesort")]
            chunks = np.array_split(ord_i, 10)
            for qi, ch in enumerate(chunks):
                dec_acc[qi].append(float(np.mean(fwd3[t, ch])))
        for qi in range(10):
            arr = np.array(dec_acc[qi], float)
            net = (1.0 + arr) * (1.0 - c) - 1.0 if len(arr) else arr
            dec_rows.append({
                "decile": f"D{qi+1}",
                "days": int(len(arr)),
                "gross_bps": round(float(arr.mean() * 1e4), 1) if len(arr) else None,
                "net25_bps": round(float(net.mean() * 1e4), 1) if len(arr) else None,
                "wr_pct": round(float((net > 0).mean() * 100), 1) if len(arr) else None,
            })
        # Also Top 10 stocks vs universe EW on dip days
        t10_l, ew_l = [], []
        for t in t_indices:
            idx = np.flatnonzero(elig[t] & np.isfinite(score[t]) & np.isfinite(fwd3[t]))
            if len(idx) >= 20:
                ew_l.append(float(np.mean(fwd3[t, idx])))
                o10 = idx[np.argsort(-score[t, idx])[:10]]
                t10_l.append(float(np.mean(fwd3[t, o10])))
        out[pname] = {
            "score_bins_dip": bin_rows,
            "deciles_dip": dec_rows,
            "top10_gross_bps": round(float(np.mean(t10_l) * 1e4), 1) if t10_l else None,
            "univ_ew_gross_bps": round(float(np.mean(ew_l) * 1e4), 1) if ew_l else None,
            "d10_minus_d1_bps": round(float((dec_rows[9]["gross_bps"] or 0) - (dec_rows[0]["gross_bps"] or 0)), 1),
        }
    return out


def run_rounds_5_to_7() -> None:
    t0 = time.time()
    d = build_core_panel(use_cache=True)
    a = build_aux_panel(d, use_cache=True)
    sm = build_sell_masks(d)
    dates = d["dates"]
    i0 = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_is_end = int(np.searchsorted(dates, "2023-12-31", side="right") - 1)
    i_val_end = int(np.searchsorted(dates, "2025-06-30", side="right") - 1)

    # Strictly truncate to i_val_end (VAULT >= 2025-07-01 UNTOUCHED!)
    sr = compute_scorecard_and_regime(d, a, max_ti=i_val_end, min_amt=5e7)
    score, elig = sr["score"], sr["elig"]
    dip_base = (sr["mkt_ew3"] < -0.012) | (sr["mkt_ew5"] < -0.020)
    fwd_val = build_deferred_fwd_rets(d, sm, i_val_end)

    # =========================================================
    # ROUND 5: S_MR_14F Scorecard + Monotonicity (IS & VAL) + K sweep
    # =========================================================
    mono_r5 = compute_monotonicity_table(score, elig, fwd_val[3], dates[: i_val_end + 1], dip_base, ("IS_20_23", "VAL_EX924"))
    print("\n=== ROUND 5: S_MR_14F MONOTONICITY (IS & VAL_EX924) ===")
    for wn in ("IS_20_23", "VAL_EX924"):
        print(f"  [{wn}] Top10={mono_r5[wn]['top10_gross_bps']}bps vs Univ={mono_r5[wn]['univ_ew_gross_bps']}bps | D10-D1={mono_r5[wn]['d10_minus_d1_bps']}bps")
        print(pd.DataFrame(mono_r5[wn]["deciles_dip"]).to_string(index=False))

    k_sweep_rows = []
    for nm, ab, kp in [
        ("AlwaysIn_K8", np.ones(i_val_end + 1, bool), 8),
        ("DipBase_K3", dip_base, 3),
        ("DipBase_K5", dip_base, 5),
        ("DipBase_K8", dip_base, 8),
        ("DipBase_K10", dip_base, 10),
    ]:
        r25 = simulate_basket_mtm(d, sm, score, elig, i0, i_is_end, k_per_rebal=kp, hold_days=3, rt_bps=25.0, allow_buy=ab, ride_zt=True, mode="tranche", record_trades=True)
        r50 = simulate_basket_mtm(d, sm, score, elig, i0, i_is_end, k_per_rebal=kp, hold_days=3, rt_bps=50.0, allow_buy=ab, ride_zt=True, mode="tranche")
        s25 = summarize_daily_returns(r25["dates"], r25["dr"], d["csi300_c"][i0 : i_is_end + 1], ("IS_20_23", "Y2021", "Y2022", "Y2023"), r25["daily_to"], r25["trades_df"])
        s50 = summarize_daily_returns(r50["dates"], r50["dr"], d["csi300_c"][i0 : i_is_end + 1], ("IS_20_23",), r50["daily_to"])["IS_20_23"]
        a25 = s25["IS_20_23"]
        k_sweep_rows.append({
            "spec": nm, "K": kp, "to_1w": a25["avg_1w_to_pct"],
            "cagr25": a25["cagr_pct"], "mdd25": a25["mdd_pct"], "sh25": a25["sharpe"], "wr25": a25.get("tr_wr_pct", 0),
            "cagr50": s50["cagr_pct"], "sh50": s50["sharpe"],
            "y21": s25["Y2021"]["cagr_pct"], "y22": s25["Y2022"]["cagr_pct"], "y23": s25["Y2023"]["cagr_pct"],
        })
    df_r5_k = pd.DataFrame(k_sweep_rows)
    print("\n--- Round 5 Basket Size K Sweep (IS) ---")
    print(df_r5_k.to_string(index=False))

    # =========================================================
    # ROUND 6: Liquidity Crisis / Micro-Cap Stampede Switch (IS + VAL Ckpt 2)
    # =========================================================
    elig_liq_tilt = elig & ((sr["mkt_dt"][:, None] < 60) | ((d["float_mv"][: i_val_end + 1] >= 40.0) & (d["amt"][: i_val_end + 1] >= 1e8)))
    guards = {
        "G0_NoGuard": (dip_base, None, elig),
        "G1_DT60_Pause": (dip_base & (sr["mkt_dt"] < 60), None, elig),
        "G2_DT50_EW10_Pause": (dip_base & (sr["mkt_dt"] < 50) & (sr["mkt_ew10"] > -0.08), None, elig),
        "G3_DT40_C1000_Pause": (dip_base & (sr["mkt_dt"] < 40) & (sr["c1000_r5"] > -0.06), None, elig),
        "G4_DT50_Pause_DT100_Exit": (dip_base & (sr["mkt_dt"] < 50), sr["mkt_dt"] >= 100, elig),
        "G5_DT60_LiqTilt_40yi_1yi": (dip_base, None, elig_liq_tilt),
    }
    r6_rows = []
    for gname, (ab_g, fex_g, el_g) in guards.items():
        # Check BOTH Tranche_H3_K10 and Buf_K10_R40_m3_M5 on IS & VAL (incl Jan-Feb 2024 slice!)
        for mtag, md, hd, bfr, mnh, mxh in [
            ("Tr_H3_K10", "tranche", 3, 0, 3, 3),
            ("Buf_K10_R40_m3_M5", "buffer", 5, 40, 3, 5),
        ]:
            r_is = simulate_basket_mtm(d, sm, score, el_g, i0, i_is_end, k_per_rebal=10, hold_days=hd, rt_bps=25.0, allow_buy=ab_g, force_exit=fex_g, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode=md, ride_zt=True)
            r_val = simulate_basket_mtm(d, sm, score, el_g, i0, i_val_end, k_per_rebal=10, hold_days=hd, rt_bps=25.0, allow_buy=ab_g, force_exit=fex_g, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode=md, ride_zt=True)
            r_val50 = simulate_basket_mtm(d, sm, score, el_g, i0, i_val_end, k_per_rebal=10, hold_days=hd, rt_bps=50.0, allow_buy=ab_g, force_exit=fex_g, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode=md, ride_zt=True)
            sis = summarize_daily_returns(r_is["dates"], r_is["dr"], d["csi300_c"][i0 : i_is_end + 1], ("IS_20_23",), r_is["daily_to"])["IS_20_23"]
            sval = summarize_daily_returns(r_val["dates"], r_val["dr"], d["csi300_c"][i0 : i_val_end + 1], ("VAL_EX924", "VAL_ALL"), r_val["daily_to"])
            sval50 = summarize_daily_returns(r_val50["dates"], r_val50["dr"], d["csi300_c"][i0 : i_val_end + 1], ("VAL_EX924",), r_val50["daily_to"])["VAL_EX924"]
            # Jan-Feb 2024 micro-cap stampede window check!
            m_jf24 = (r_val["dates"] >= "2024-01-01") & (r_val["dates"] <= "2024-02-29")
            eq_jf = np.cumprod(1.0 + r_val["dr"][m_jf24])
            pk_jf = np.maximum.accumulate(np.concatenate([[1.0], eq_jf]))[1:]
            ret_jf = round(float((eq_jf[-1] - 1.0) * 100.0), 2)
            mdd_jf = round(float(-np.min(eq_jf / pk_jf - 1.0) * 100.0), 2)
            r6_rows.append({
                "guard": gname, "arch": mtag,
                "is_cagr25": sis["cagr_pct"], "is_mdd25": sis["mdd_pct"], "is_sh25": sis["sharpe"],
                "val_cagr25": sval["VAL_EX924"]["cagr_pct"], "val_mdd25": sval["VAL_EX924"]["mdd_pct"], "val_sh25": sval["VAL_EX924"]["sharpe"],
                "val_cagr50": sval50["cagr_pct"], "jf24_ret%": ret_jf, "jf24_mdd%": mdd_jf,
            })
    df_r6 = pd.DataFrame(r6_rows)
    print("\n=== ROUND 6 (IS + VAL CKPT 2): STAMPEDE & LIQUIDITY CRISIS SWITCHES ===")
    print(df_r6.to_string(index=False))

    # =========================================================
    # ROUND 7: Turnover Reduction Optimization in IS (Rank Buffer & Tranches)
    # =========================================================
    best_guard = dip_base  # G0_NoGuard won IS & VAL Ckpt 2 (check G5 output too)
    r7_rows = []
    r7_grid = [
        ("Tr_H2_K10", "tranche", 2, 10, 0, 2, 2),
        ("Tr_H3_K10", "tranche", 3, 10, 0, 3, 3),
        ("Tr_H3_K8", "tranche", 3, 8, 0, 3, 3),
        ("Buf_K10_R25_m2_M4", "buffer", 4, 10, 25, 2, 4),
        ("Buf_K10_R30_m3_M5", "buffer", 5, 10, 30, 3, 5),
        ("Buf_K10_R40_m3_M5", "buffer", 5, 10, 40, 3, 5),
        ("Buf_K10_R50_m3_M5", "buffer", 5, 10, 50, 3, 5),
        ("Buf_K8_R35_m3_M5", "buffer", 5, 8, 35, 3, 5),
        ("Buf_K10_R40_m3_M6", "buffer", 6, 10, 40, 3, 6),
    ]
    for rname, md, hd, kp, bfr, mnh, mxh in r7_grid:
        res_l = {}
        for bps in (25, 35, 50):
            rr = simulate_basket_mtm(d, sm, score, elig, i0, i_is_end, k_per_rebal=kp, hold_days=hd, rt_bps=float(bps), allow_buy=best_guard, buffer_rank=bfr, min_hold_buf=mnh, max_hold_buf=mxh, mode=md, ride_zt=True, record_trades=(bps == 25))
            ss = summarize_daily_returns(rr["dates"], rr["dr"], d["csi300_c"][i0 : i_is_end + 1], ("IS_20_23", "Y2021", "Y2022", "Y2023"), rr["daily_to"], rr["trades_df"] if bps == 25 else None)
            res_l[bps] = ss
        a25 = res_l[25]["IS_20_23"]
        r7_rows.append({
            "variant": rname, "to_1w%": a25["avg_1w_to_pct"], "n_tr": a25.get("n_trades", 0),
            "cagr25": a25["cagr_pct"], "mdd25": a25["mdd_pct"], "sh25": a25["sharpe"],
            "cagr35": res_l[35]["IS_20_23"]["cagr_pct"], "cagr50": res_l[50]["IS_20_23"]["cagr_pct"], "sh50": res_l[50]["IS_20_23"]["sharpe"],
            "y21": res_l[25]["Y2021"]["cagr_pct"], "y22": res_l[25]["Y2022"]["cagr_pct"], "y23": res_l[25]["Y2023"]["cagr_pct"],
        })
    df_r7 = pd.DataFrame(r7_rows)
    print("\n=== ROUND 7 (IS): TURNOVER REDUCTION (RANK BUFFER vs STAGGERED TRANCHES) ===")
    print(df_r7.to_string(index=False))

    # Update rounds_ledger.json with Rounds 4, 5, 6, 7
    fa = pd.read_csv(WORK_DIR / "factor_atlas_200plus.csv")
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] < 4]
    ledger["rounds"].extend([
        {"round": 4, "name": "All-Dimension 244 PIT Factor Mining (IS Only)", "n_unique_factors": int(len(fa)), "top15_by_abs_ic_t2": fa.head(15).to_dict("records")},
        {"round": 5, "name": "S_MR_14F 0-100 Scorecard, Monotonicity (IS & VAL) & Basket Size K", "scorecard_spec": [{"factor": a1, "pts": b1, "desc": c1} for a1, b1, c1 in S_MR_14F_SPEC], "monotonicity": mono_r5, "k_sweep_is": df_r5_k.to_dict("records")},
        {"round": 6, "name": "Micro-Cap Stampede & Liquidity Crisis Cash Switches (IS + VAL Ckpt 2)", "results": df_r6.to_dict("records")},
        {"round": 7, "name": "Turnover Optimization: Rank Buffer & Staggered Tranches (IS Only)", "results": df_r7.to_dict("records")},
    ])
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R5-R7 Done in {time.time()-t0:.1f}s] -> {LEDGER_PATH}")


if __name__ == "__main__":
    run_rounds_5_to_7()

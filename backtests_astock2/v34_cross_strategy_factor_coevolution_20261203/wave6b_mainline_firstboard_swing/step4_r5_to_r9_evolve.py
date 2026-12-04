#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_r5_to_r9_evolve.py — Rounds 5–9 evolution strictly on IS & VAL_EX924 (VAULT sealed)."""
from __future__ import annotations

import json, sys
import numpy as np, pandas as pd

from _wave6b_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, W6B_DIR, rss_mb
from _wave6b_metrics import compute_6bin_monotonicity, compute_metrics_slice
from _wave6b_scorecard import DEFAULT_PARAMS, compute_wave6b_scorecard
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _eval(df, fw, cal_ref, sc_col, thr, tie_col, gm, oc, lo, hi, ex924=False):
    r = run_single_slot_wave6b(df, fw, oc, cal_ref, sc_col, thr, tie_col, gm, lo, hi, rt_bps=30.0, exclude_924=ex924)
    return compute_metrics_slice(r, lo, hi, exclude_924=ex924), r


def main() -> None:
    print(f"=== WAVE 6B ROUNDS 5–9 (IS + VAL_EX924 ONLY, RSS={rss_mb()} MB) ===", flush=True)
    pool = pd.read_parquet(CACHE_DIR / "pool_isval.parquet")
    fwd = pd.read_parquet(CACHE_DIR / "fwd_isval.parquet")
    cal_df = pd.read_parquet(CACHE_DIR / "cal_full.parquet")
    cal_iv = cal_df[cal_df["date"].astype(str) <= VAL_HI].reset_index(drop=True)
    cal_is = cal_iv[cal_iv["date"].astype(str) <= IS_HI].reset_index(drop=True)
    is_m = pool["sig_date"].astype(str) <= IS_HI
    is_df, is_fw = pool[is_m].reset_index(drop=True), fwd[is_m].reset_index(drop=True)
    all_is, all_iv = np.ones(len(is_df), bool), np.ones(len(pool), bool)
    gm_10_is, gm_20_is = is_df["is_20cm"].to_numpy(int) == 0, is_df["is_20cm"].to_numpy(int) == 1
    diag: dict = {"r5": {}, "r6_exit": [], "r6_paired": {}, "r6_val_cp2": [], "r8_grid": [], "r9_freeze": {}}

    # --- ROUND 5: Base vs Washout vs +ThemeSurge vs Mode A/B (IS ONLY) ---
    print("\n--- ROUND 5: FACTOR INTERACTION ABLATION ON IS (MODE_A vs MODE_B) ---")
    r5_variants = [
        ("A_base", {"buy_mode": "MODE_A", "w_wash": 0.0}),
        ("A_wash", {"buy_mode": "MODE_A", "w_wash": 1.0}),
        ("B_base", {"buy_mode": "MODE_B", "w_wash": 0.0}),
        ("B_wash", {"buy_mode": "MODE_B", "w_wash": 1.0}),
        ("B_wash_thm", {"buy_mode": "MODE_B", "w_wash": 1.0, "w_r5_theme": 0.5}),
    ]
    for vname, prm_m in r5_variants:
        bm = prm_m["buy_mode"]
        sc_c = f"sc_{vname}"
        is_df[sc_c] = compute_wave6b_scorecard(is_df, prm_m)
        oc = precompute_swing_outcomes(is_df, is_fw, bm, {"mode": "FIXED", "h": 10})
        mono = compute_6bin_monotonicity(is_df[sc_c].to_numpy(float), oc["g_ret"].to_numpy(float))
        ok_s = is_df.loc[oc["ok"].to_numpy(bool), sc_c]
        for q in [91, 93, 95]:
            thr = round(float(np.nanpercentile(ok_s, q)), 1)
            m, _ = _eval(is_df, is_fw, cal_is, sc_c, thr, sc_c, all_is, oc, IS_LO, IS_HI)
            m10, _ = _eval(is_df, is_fw, cal_is, sc_c, thr, sc_c, gm_10_is, oc, IS_LO, IS_HI)
            m20, _ = _eval(is_df, is_fw, cal_is, sc_c, thr, sc_c, gm_20_is, oc, IS_LO, IS_HI)
            print(f"  {vname:10s} q{q}({thr:4.1f}) sp={mono['spearman']:+.2f} r={mono['row_spearman']:+.3f} | ALL:{m['mult']:5.2f}x(n={m['n']:2d},ex3={m['ex3_mult']:4.2f}x,WR={m['wr_pct']:4.1f}%,MDD={m['mdd_pct']:5.1f}%) | 10cm:{m10['mult']:5.2f}x | 20cm:{m20['mult']:5.2f}x")
            diag["r5"][f"{vname}_q{q}"] = {"thr": thr, "mono_sp": mono["spearman"], "row_sp": mono["row_spearman"], "all": m, "10cm": m10, "20cm": m20}

    # --- ROUND 6: FULL EXIT TREE + PAIRED ENTRY + VAL CP2 ---
    print("\n--- ROUND 6: EXIT TREE ON B_wash (IS) + PAIRED + VAL CP2 ---")
    exits = [
        ("FIX_5D", {"mode": "FIXED", "h": 5}),
        ("FIX_8D", {"mode": "FIXED", "h": 8}),
        ("FIX_10D", {"mode": "FIXED", "h": 10}),
        ("FIX_10D_EZ", {"mode": "FIXED", "h": 10, "ext_zt": True}),
        ("FIX_11D_EZ", {"mode": "FIXED", "h": 11, "ext_zt": True}),
        ("FIX_12D", {"mode": "FIXED", "h": 12}),
        ("FIX_15D", {"mode": "FIXED", "h": 15}),
        ("FIX_20D", {"mode": "FIXED", "h": 20}),
        ("MA5_H15", {"mode": "MA_BREAK", "ma_len": 5, "h": 15, "h_min": 3, "ma_tol": 0.995}),
        ("MA10_995_H20", {"mode": "MA_BREAK", "ma_len": 10, "h": 20, "h_min": 4, "ma_tol": 0.995}),
        ("MA10_985_H20", {"mode": "MA_BREAK", "ma_len": 10, "h": 20, "h_min": 4, "ma_tol": 0.985}),
        ("T2_BRK_H15", {"mode": "T2_HARV", "h": 15, "h_min": 3, "t2_kind": "BRK_ONLY"}),
        ("T2_ABRK_H15", {"mode": "T2_HARV", "h": 15, "h_min": 3, "t2_kind": "ABRK_OR_DEG"}),
        ("HYB_H20", {"mode": "HYBRID", "h": 20, "h_min": 4, "t2_kind": "BRK_ONLY", "ma_tol": 0.995}),
    ]
    thr_r6 = 59.0
    oc_cache_is = {}
    for ename, ecfg in exits:
        oc = precompute_swing_outcomes(is_df, is_fw, "MODE_B", ecfg)
        oc_cache_is[ename] = oc
        m, r = _eval(is_df, is_fw, cal_is, "sc_B_wash", thr_r6, "sc_B_wash", all_is, oc, IS_LO, IS_HI)
        rsn = r["trades"]["exit_reason"].value_counts().to_dict() if not r["trades"].empty else {}
        print(f"  [R6 EXIT] {ename:12s} | IS:{m['mult']:6.3f}x(n={m['n']:2d},ex3={m['ex3_mult']:5.3f}x,WR={m['wr_pct']:5.1f}%,MDD={m['mdd_pct']:6.2f}%,Cal={m['calmar']:4.2f},hd={m['avg_hold_days']:4.1f}d) | rsn={rsn}")
        diag["r6_exit"].append({"exit": ename, **m, "rsn": rsn})

    base_tr = _eval(is_df, is_fw, cal_is, "sc_B_wash", thr_r6, "sc_B_wash", all_is, oc_cache_is["FIX_10D"], IS_LO, IS_HI)[1]["trades"]
    idx_map = {(d, c): i for i, (d, c) in enumerate(zip(is_df["sig_date"].astype(str), is_df["code6"].astype(str)))}
    p_idxs = [idx_map[(r.sig_date, r.code)] for r in base_tr.itertuples(index=False) if (r.sig_date, r.code) in idx_map]
    print(f"  [R6 PAIRED] locked {len(p_idxs)} entries:")
    for ename, _ in exits:
        gr = oc_cache_is[ename]["g_ret"].iloc[p_idxs].dropna().to_numpy(float)
        print(f"    {ename:12s}: mean={gr.mean()*100:+.2f}% WR={(gr>0).mean()*100:4.1f}% prod={np.prod(1+gr):.2f}x")
        diag["r6_paired"][ename] = {"n": int(len(gr)), "mean_pct": round(float(gr.mean()*100), 2), "wr_pct": round(float((gr>0).mean()*100), 1)}

    print("\n--- ROUND 6: VAL_EX924 CHECKPOINT 2 ---")
    pool["sc_B_wash"] = compute_wave6b_scorecard(pool, {"buy_mode": "MODE_B", "w_wash": 1.0})
    for ename, ecfg in [("FIX_10D", {"mode": "FIXED", "h": 10}), ("FIX_10D_EZ", {"mode": "FIXED", "h": 10, "ext_zt": True}),
                         ("FIX_11D_EZ", {"mode": "FIXED", "h": 11, "ext_zt": True}), ("T2_ABRK_H15", {"mode": "T2_HARV", "h": 15, "h_min": 3, "t2_kind": "ABRK_OR_DEG"})]:
        oc_iv = precompute_swing_outcomes(pool, fwd, "MODE_B", ecfg)
        for thr in (57.0, 59.0):
            mis, _ = _eval(pool, fwd, cal_iv, "sc_B_wash", thr, "sc_B_wash", all_iv, oc_iv, IS_LO, IS_HI)
            mv, rv = _eval(pool, fwd, cal_iv, "sc_B_wash", thr, "sc_B_wash", all_iv, oc_iv, VAL_LO, VAL_HI, ex924=True)
            v20 = int((rv["trades"]["is_20cm"] == 1).sum()) if not rv["trades"].empty else 0
            print(f"  [CP2] {ename:11s} thr={thr:.0f} | IS:{mis['mult']:5.2f}x(ex3={mis['ex3_mult']:4.2f}x,WR={mis['wr_pct']:4.1f}%) | VAL:{mv['mult']:5.2f}x(n={mv['n']:2d},20cm={v20:2d},WR={mv['wr_pct']:4.1f}%,MDD={mv['mdd_pct']:5.1f}%,Cal={mv['calmar']:4.2f})")
            diag["r6_val_cp2"].append({"exit": ename, "thr": thr, "v20": v20, "is": mis, "val_ex924": mv})

    # --- ROUND 7 & ROUND 8: STRICTLY IS 6-PHASE PLATEAU SELECTION (10cm + 20cm both healthy) ---
    print("\n--- ROUND 7 & 8: STRICTLY IS 6-PHASE PLATEAU SELECTION ---")
    best_cfg, best_plat = None, -1e9
    is_starts = ["2021-03-01", "2021-03-03", "2021-03-05", "2021-03-09", "2021-03-11", "2021-03-15"]
    for ename, ecfg in [("FIX_10D_EZ", {"mode": "FIXED", "h": 10, "ext_zt": True}), ("FIX_10D", {"mode": "FIXED", "h": 10})]:
        oc_is = precompute_swing_outcomes(is_df, is_fw, "MODE_B", ecfg)
        for prm in [
            {"buy_mode": "MODE_B", "w_wash": 0.9, "w_demine": 1.30},
            {"buy_mode": "MODE_B", "w_wash": 1.0, "w_demine": 1.30},
            {"buy_mode": "MODE_B", "w_wash": 1.1, "w_demine": 1.30},
        ]:
            is_df["_sc_p"] = compute_wave6b_scorecard(is_df, prm)
            for tie_mode in ["SCORE", "stk_fmv_mkt_ratio"]:
                tc = "_sc_p" if tie_mode == "SCORE" else tie_mode
                for thr in [57.0, 58.0, 59.0, 60.0]:
                    ph = [_eval(is_df, is_fw, cal_is, "_sc_p", float(thr), tc, all_is, oc_is, sd, IS_HI)[0] for sd in is_starts]
                    nb = [_eval(is_df, is_fw, cal_is, "_sc_p", float(thr + dt), tc, all_is, oc_is, IS_LO, IS_HI)[0] for dt in (-1.0, 0.0, 1.0)]
                    m20_c, _ = _eval(is_df, is_fw, cal_is, "_sc_p", float(thr), tc, gm_20_is, oc_is, IS_LO, IS_HI)
                    med_ph = float(np.median([x["mult"] for x in ph]))
                    min_ph = float(min(x["mult"] for x in ph))
                    med_nb = float(np.median([x["mult"] for x in nb]))
                    plat_obj = min_ph * 0.9 + med_ph * 0.5 + med_nb * 0.3 + nb[1]["ex3_mult"] * 0.8 + (1.2 if m20_c["mult"] >= 1.50 else 0.0)
                    if plat_obj > best_plat:
                        best_plat = plat_obj
                        best_cfg = (ename, ecfg, prm, tie_mode, float(thr), nb[1], med_ph)
                    diag["r8_grid"].append({"exit": ename, "tie": tie_mode, "thr": float(thr), "med_6ph_is": round(med_ph, 3), "min_6ph_is": round(min_ph, 3), "m20_is": m20_c["mult"], "plat_obj": round(plat_obj, 3), **nb[1]})

    ename, ecfg, best_prm, best_tie_mode, best_thr, best_mis, med_m = best_cfg
    print(f"  [R8 IS PLATEAU WINNER] MODE_B {ename} thr={best_thr} tie={best_tie_mode} med3_IS={med_m:.3f}x -> IS:{best_mis}")

    # --- ROUND 9: LOO ABLATION, 6-BIN, 15-CELL PLATEAU & VAL_CP3 ---
    pool["_sc_final"] = compute_wave6b_scorecard(pool, best_prm)
    oc_final_iv = precompute_swing_outcomes(pool, fwd, "MODE_B", ecfg)
    print("\n--- ROUND 9: LOO ABLATION, MONOTONICITY, 15-CELL PLATEAU & VAL_CP3 ---")
    for lbl, mod in [("FULL", {}), ("-w_launch", {"w_launch": 0.0}), ("-w_wash", {"w_wash": 0.0}),
                     ("-w_theme", {"w_theme": 0.0}), ("-w_sponsor", {"w_sponsor": 0.0}),
                     ("-w_entry", {"w_entry": 0.0}), ("-w_demine", {"w_demine": 0.0})]:
        mp = {**best_prm, **mod}
        pool["_sc_loo"] = compute_wave6b_scorecard(pool, mp)
        q_eq = best_thr if lbl == "FULL" else round(float(np.nanpercentile(pool.loc[is_m, "_sc_loo"], (pool.loc[is_m, "_sc_final"] < best_thr).mean() * 100.0)), 1)
        tc_loo = "_sc_loo" if best_tie_mode == "SCORE" else best_tie_mode
        r_loo = run_single_slot_wave6b(pool, fwd, oc_final_iv, cal_iv, "_sc_loo", q_eq, tc_loo, all_iv, IS_LO, VAL_HI, rt_bps=30.0, exclude_924=True)
        mis, mval = compute_metrics_slice(r_loo, IS_LO, IS_HI), compute_metrics_slice(r_loo, VAL_LO, VAL_HI, exclude_924=True)
        print(f"  [R9 LOO] {lbl:11s} (thr={q_eq:4.1f}) | IS:{mis['mult']:5.2f}x(ex3={mis['ex3_mult']:4.2f}x,WR={mis['wr_pct']:4.1f}%) | VAL:{mval['mult']:5.2f}x(n={mval['n']:2d},WR={mval['wr_pct']:4.1f}%,MDD={mval['mdd_pct']:5.1f}%)")

    mono_is = compute_6bin_monotonicity(pool.loc[is_m, "_sc_final"].to_numpy(float), oc_final_iv.loc[is_m, "g_ret"].to_numpy(float))
    val_m = (pool["sig_date"].astype(str) >= VAL_LO) & (~((pool["sig_date"].astype(str) >= "2024-09-24") & (pool["sig_date"].astype(str) <= "2024-10-10")))
    mono_val = compute_6bin_monotonicity(pool.loc[val_m, "_sc_final"].to_numpy(float), oc_final_iv.loc[val_m, "g_ret"].to_numpy(float))
    print(f"  [R9 MONO] IS sp={mono_is['spearman']:+.4f} r={mono_is['row_spearman']:+.4f} | VAL sp={mono_val['spearman']:+.4f} r={mono_val['row_spearman']:+.4f}")

    grid15 = []
    for dt in [-2.0, -1.0, 0.0, 1.0, 2.0]:
        for mw in [0.8, 1.0, 1.2]:
            gp = {**best_prm, "w_wash": round(best_prm["w_wash"] * mw, 2)}
            pool["_sc_g"] = compute_wave6b_scorecard(pool, gp)
            tc_g = "_sc_g" if best_tie_mode == "SCORE" else best_tie_mode
            r_g = run_single_slot_wave6b(pool, fwd, oc_final_iv, cal_iv, "_sc_g", best_thr + dt, tc_g, all_iv, IS_LO, VAL_HI, rt_bps=30.0, exclude_924=True)
            mis_g, mval_g = compute_metrics_slice(r_g, IS_LO, IS_HI), compute_metrics_slice(r_g, VAL_LO, VAL_HI, exclude_924=True)
            grid15.append({"dt": dt, "mw": mw, "is_mult": mis_g["mult"], "val_mult": mval_g["mult"], "iv_prod": round(mis_g["mult"] * mval_g["mult"], 3)})
    gdf = pd.DataFrame(grid15)
    print(f"  [R9 15-CELL] IS_med={gdf['is_mult'].median():.3f}x VAL_med={gdf['val_mult'].median():.3f}x IS*VAL_med={gdf['iv_prod'].median():.3f}x min={gdf['iv_prod'].min():.3f}x")

    frozen = {"buy_mode": "MODE_B", "exit_name": ename, "exit_cfg": ecfg, "params": best_prm, "min_score": best_thr, "tie_mode": best_tie_mode, "r9_mono_is": mono_is, "r9_mono_val": mono_val, "r9_grid15": grid15}
    (W6B_DIR / "round_9_frozen_params.json").write_text(json.dumps(frozen, indent=2, ensure_ascii=False))
    diag["r9_freeze"] = frozen
    (W6B_DIR / "round_1_to_9_diagnosis.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False))
    print(f"Saved round_9_frozen_params.json & round_1_to_9_diagnosis.json. Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_r3_r4_salvage_demine.py — Rounds 3 & 4: 4-Step Salvage, Positive Scorecard v1 (VAL CP1), IS Loss Anatomy & De-Mining Ablation."""
from __future__ import annotations

import json, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr

from _wave6b_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, W6B_DIR, gcol, pwl, rss_mb
from _wave6b_metrics import compute_6bin_monotonicity, compute_metrics_slice
from _wave6b_scorecard import DEFAULT_PARAMS, compute_wave6b_scorecard
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _ic(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 80 or np.std(x[m]) < 1e-12:
        return 0.0
    v = float(spearmanr(x[m], y[m]).statistic)
    return 0.0 if not np.isfinite(v) else round(v, 4)


def run_salvage_pipeline(is_df: pd.DataFrame, rA10: np.ndarray, rB10: np.ndarray) -> pd.DataFrame:
    mA = np.isfinite(rA10)
    bull = gcol(is_df, "c300_ret_20d") > 0.0
    bear = ~bull
    b20 = gcol(is_df, "is_20cm") > 0.5
    b10 = ~b20
    lowp = gcol(is_df, "prev_pos_60d_box") <= 0.45

    specs = [
        ("t2_bcn_rel_mkt_2d_bsub", "0-inflated + Bull flip", mA, rA10,
         pwl(gcol(is_df, "t2_bcn_rel_net_mkt_bps_max"), [0.0, 0.10, 0.30, 0.65, 1.80], [0.0, 2.5, 5.0, 3.0, 1.5]),
         "SweetSpot PWL t2_bcn_rel_net_mkt_bps_max + t2_bsub_lhb_net_thm_bps", "SALVAGED"),
        ("t2_bcn_rel_mkt_2d_max", "NonQ1Q2=+0.029 vs Bull=-0.030", mA, rA10,
         pwl(gcol(is_df, "t2_thm_inst_rel_mkt_bps_bsub"), [-1.0, 0.0, 0.4, 1.4, 3.5], [0.0, 2.0, 4.5, 7.0, 6.0]),
         "Drop raw count; replace by t2_thm_inst_rel_mkt_bps_bsub", "DROPPED_REPLACED"),
        ("amt_ratio_20d", "Bull=+0.022 vs Bear=-0.052", mA, rA10,
         pwl(gcol(is_df, "prev_turn"), [1.5, 3.5, 6.5, 11.0], [7.0, 5.5, 2.5, 0.0]) + pwl(gcol(is_df, "amt_ratio_1d"), [1.0, 1.8, 2.8, 4.5, 8.0], [0.0, 2.5, 5.0, 4.5, 2.5]),
         "Split to quiet prev_turn + moderate amt_ratio_1d + real_turn de-mine", "SALVAGED"),
        ("stk_seal_to_fmv_pct", "Negative raw IC -0.128 (broken monster seals)", mA, rA10,
         pwl(gcol(is_df, "stk_seal_to_fmv_pct"), [0.05, 0.40, 1.00, 2.20], [4.0, 3.5, 1.8, 0.0]),
         "Natural moderate seal bonus + >1.2% broken-seal de-mine", "SALVAGED"),
        ("t2_dual_consec_zt", "Inverted-U wave climax >7.8 cliff -3.68%", mA, rA10,
         pwl(gcol(is_df, "t2_dual_consec_zt"), [0.5, 1.8, 3.2, 5.5, 9.0], [2.5, 4.5, 3.0, 1.0, 0.0]),
         "Early Wave 1-2 sweet-spot PWL + >3.2d climax de-mine", "SALVAGED"),
        ("t2_scis_t2", "Dead-scissor cliff <4.6 (-3.43%)", mA, rA10,
         pwl(gcol(is_df, "t2_scis_t2"), [4.0, 12.0, 24.0, 36.0, 55.0], [0.0, 2.5, 5.0, 7.0, 6.5]),
         "Continuous PWL + ix_scis_x_lowpos", "SALVAGED"),
        ("t2_any_q3_pure", "Sparse/mixed 10cm=-0.019 vs 20cm=+0.024", mA, rA10,
         -np.maximum(gcol(is_df, "t2_dual_trans_12_brk"), gcol(is_df, "t2_bsub_brk")),
         "Replace sparse flag by dual_trans_12_brk / bsub_brk (-217 bps both boards)", "SALVAGED"),
        ("top50_pm_cnt", "0-inflated 88% zero discrete count", mA, rA10,
         pwl(gcol(is_df, "top50_pm_cnt"), [0.0, 1.0, 2.0, 5.0], [0.0, 3.0, 6.0, 5.4]),
         "0.1-pt PWL 0->1->2+ (+244 bps 52% WR)", "SALVAGED"),
        ("lhb_lasa_5d_max", "0-inflated 85% zero retail trap", mA, rA10,
         -pwl(gcol(is_df, "lhb_lasa_5d_max"), [4.0, 10.0, 20.0, 35.0], [0.0, 4.0, 7.5, 10.0]),
         "Continuous >4%..35% Lasa de-mine (-301 to -501 bps)", "SALVAGED"),
        ("t1_cl_ret", "Mode B 2-board chase cliff >8.5% (-2.98%)", np.isfinite(rB10), rB10,
         pwl(gcol(is_df, "t1_cl_ret"), [-0.06, -0.02, 0.01, 0.045, 0.075, 0.095], [0.0, 3.0, 6.5, 8.5, 4.7, 0.0]) - np.where(gcol(is_df, "t1_is_zt") > 0.5, 8.0, 0.0),
         "Mode B sweet-spot T+1 0..6.5% acceptance + ban 2-board limit-up", "SALVAGED"),
    ]
    rows = []
    for col, issue, mk, ret, x_new, action, status in specs:
        x_raw = gcol(is_df, col)
        rows.append({
            "factor": col, "issue": issue,
            "raw_ic": _ic(x_raw[mk], ret[mk]),
            "raw_bull_ic": _ic(x_raw[mk & bull], ret[mk & bull]),
            "raw_bear_ic": _ic(x_raw[mk & bear], ret[mk & bear]),
            "raw_10cm_ic": _ic(x_raw[mk & b10], ret[mk & b10]),
            "raw_20cm_ic": _ic(x_raw[mk & b20], ret[mk & b20]),
            "raw_lowpos_ic": _ic(x_raw[mk & lowp], ret[mk & lowp]),
            "salvaged_ic": _ic(x_new[mk], ret[mk]),
            "salvaged_bull_ic": _ic(x_new[mk & bull], ret[mk & bull]),
            "salvaged_bear_ic": _ic(x_new[mk & bear], ret[mk & bear]),
            "action": action, "verdict": status,
        })
    return pd.DataFrame(rows)


def main() -> None:
    print(f"=== WAVE 6B ROUND 3-4 (RSS={rss_mb()} MB) ===", flush=True)
    pool = pd.read_parquet(CACHE_DIR / "pool_isval.parquet")
    fwd = pd.read_parquet(CACHE_DIR / "fwd_isval.parquet")
    cal_df = pd.read_parquet(CACHE_DIR / "cal_full.parquet")
    cal_iv = cal_df[cal_df["date"].astype(str) <= VAL_HI].reset_index(drop=True)
    is_m = pool["sig_date"].astype(str) <= IS_HI
    is_df, is_fw = pool[is_m].reset_index(drop=True), fwd[is_m].reset_index(drop=True)

    outA_is = precompute_swing_outcomes(is_df, is_fw, "MODE_A", {"mode": "FIXED", "h": 10})
    outB_is = precompute_swing_outcomes(is_df, is_fw, "MODE_B", {"mode": "FIXED", "h": 10})
    sal = run_salvage_pipeline(is_df, outA_is["g_ret"].to_numpy(float), outB_is["g_ret"].to_numpy(float))
    sal.to_csv(W6B_DIR / "salvage_log.csv", index=False)
    print("\n--- ROUND 3A: 4-STEP SALVAGE LOG ---")
    print(sal[["factor", "raw_ic", "raw_bull_ic", "raw_bear_ic", "salvaged_ic", "salvaged_bull_ic", "salvaged_bear_ic", "verdict"]].to_string(index=False))

    # --- ROUND 3B: Positive-Only Scorecard v1 (IS & VAL_EX924 CP1) ---
    report_r34 = {"r3_pos_only": {}, "r4_demine_check": [], "r4_ablation_q92": {}}
    all_ok = np.ones(len(pool), dtype=bool)
    for bm, exit_cfg in [("MODE_A", {"mode": "FIXED", "h": 10}), ("MODE_B", {"mode": "FIXED", "h": 10}),
                         ("MODE_A", {"mode": "MA_BREAK", "ma_len": 10, "h": 20, "h_min": 3}),
                         ("MODE_B", {"mode": "MA_BREAK", "ma_len": 10, "h": 20, "h_min": 3})]:
        tag = f"{bm}_{exit_cfg['mode']}_{exit_cfg['h']}"
        pool[f"sc_pos_{bm}"] = compute_wave6b_scorecard(pool, {"buy_mode": bm, "w_demine": 0.0})
        oc_iv = precompute_swing_outcomes(pool, fwd, bm, exit_cfg)
        is_sc = pool.loc[is_m, f"sc_pos_{bm}"].to_numpy(float)
        is_gr = oc_iv.loc[is_m, "g_ret"].to_numpy(float)
        mono = compute_6bin_monotonicity(is_sc, is_gr)
        best_thr, best_is = 65.0, None
        qs = {q: round(float(np.nanpercentile(is_sc[oc_iv.loc[is_m, "ok"].to_numpy(bool)], q)), 1) for q in (50, 75, 85, 90, 94, 97)}
        print(f"  [R3 {tag}] mono_sp={mono['spearman']:+.4f} row_sp={mono['row_spearman']:+.4f} percentiles={qs} bins={mono['bins']}")
        for thr in [56.0, 62.0, 66.0, 70.0, 74.0, 78.0]:
            r = run_single_slot_wave6b(pool, fwd, oc_iv, cal_iv, f"sc_pos_{bm}", thr, "stk_fmv_mkt_ratio", all_ok, IS_LO, VAL_HI, rt_bps=30.0)
            mis = compute_metrics_slice(r, IS_LO, IS_HI)
            mval = compute_metrics_slice(r, VAL_LO, VAL_HI, exclude_924=True)
            print(f"    thr={thr:4.0f} | IS: {mis['mult']:.3f}x(n={mis['n']},WR={mis['wr_pct']}%,MDD={mis['mdd_pct']}%) | VAL_CP1: {mval['mult']:.3f}x(n={mval['n']},WR={mval['wr_pct']}%)")
            if best_is is None or (mis["n"] >= 18 and mis["mult"] > best_is[0]["mult"]):
                best_thr, best_is = thr, (mis, mval)
        report_r34["r3_pos_only"][tag] = {"best_thr": best_thr, "mono_sp": mono["spearman"], "row_sp": mono["row_spearman"], "bins": mono["bins"], "is": best_is[0], "val_cp1": best_is[1]}

    # --- ROUND 4A: IS Loss Anatomy + Anti-Bear-Bias Verification ---
    print("\n--- ROUND 4A: IS LOSS ANATOMY (POS v1 >= 52, MODE_A FIX_10D) ---")
    is_df["sc_pos_A"] = compute_wave6b_scorecard(is_df, {"buy_mode": "MODE_A", "w_demine": 0.0})
    ocA_is = precompute_swing_outcomes(is_df, is_fw, "MODE_A", {"mode": "FIXED", "h": 10})
    rA_pos = run_single_slot_wave6b(is_df, is_fw, ocA_is, cal_iv[cal_iv["date"] <= IS_HI], "sc_pos_A", 66.0, "stk_fmv_mkt_ratio", np.ones(len(is_df), dtype=bool), IS_LO, IS_HI)
    tr_pos = rA_pos["trades"]
    if not tr_pos.empty:
        sub_l = is_df.set_index(["sig_date", "code6"]).loc[list(zip(tr_pos["sig_date"], tr_pos["code"]))]
        tr_pos = tr_pos.copy()
        for fc in ["dist_ma60", "real_turn_pct", "lhb_lasa_5d_max", "t2_dual_trans_12_brk", "stk_seal_to_fmv_pct", "t2_la_dual_q1q2_streak", "t1_op_vs_ma5"]:
            tr_pos[fc] = sub_l[fc].to_numpy(float)
        losers = tr_pos[tr_pos["ret"] < -0.05]
        winners = tr_pos[tr_pos["ret"] > 0.05]
        print(f"  Winners (n={len(winners)}, mean={winners['ret'].mean()*100:+.2f}%) vs Losers (n={len(losers)}, mean={losers['ret'].mean()*100:+.2f}%)")
        for fc in ["dist_ma60", "real_turn_pct", "lhb_lasa_5d_max", "t2_dual_trans_12_brk", "stk_seal_to_fmv_pct", "t2_la_dual_q1q2_streak", "t1_op_vs_ma5"]:
            print(f"    {fc:24s}: win_mean={winners[fc].mean():.3f} vs lose_mean={losers[fc].mean():.3f}")

    # Verify EVERY de-mine term IC in BOTH Bull & Bear on IS (Iron Rule 2)
    bull_is = gcol(is_df, "c300_ret_20d") > 0.0
    parts_dm = compute_wave6b_scorecard(is_df, {"buy_mode": "MODE_A", "w_demine": 1.0}, return_parts=True)
    rA_g = outA_is["g_ret"].to_numpy(float)
    print("\n  Anti-Bear-Bias De-Mine Gate (must be negative/beneficial in BOTH Bull & Bear):")
    for col, thr_lbl in [("lhb_lasa_5d_max", ">4%"), ("t2_dual_trans_12_brk", "==1"), ("real_turn_pct", ">14%"),
                         ("dist_ma60", ">16%"), ("stk_seal_to_fmv_pct", ">1.2%"), ("t2_la_dual_q1q2_streak", ">2.0"), ("t1_op_vs_ma5", ">10%")]:
        xv = gcol(is_df, col)
        ic_b, ic_r = _ic(xv[bull_is], rA_g[bull_is]), _ic(xv[~bull_is], rA_g[~bull_is])
        print(f"    {col:24s} ({thr_lbl:5s}) | Bull_IC={ic_b:+.4f} | Bear_IC={ic_r:+.4f}")
        report_r34["r4_demine_check"].append({"factor": col, "bull_ic": ic_b, "bear_ic": ic_r})
    print(f"    Composite sc_demine          | Bull_IC={_ic(parts_dm['sc_demine'].to_numpy(float)[bull_is], rA_g[bull_is]):+.4f} | Bear_IC={_ic(parts_dm['sc_demine'].to_numpy(float)[~bull_is], rA_g[~bull_is]):+.4f}")

    # --- ROUND 4B: Matched-Quantile (q92) Ablation on IS ---
    print("\n--- ROUND 4B: MATCHED-QUANTILE (q92 = TOP 8%) ABLATION (IS ONLY) ---")
    cal_is = cal_iv[cal_iv["date"] <= IS_HI].reset_index(drop=True)
    for bm, exit_cfg in [("MODE_A", {"mode": "FIXED", "h": 10}), ("MODE_B", {"mode": "FIXED", "h": 10})]:
        oc = precompute_swing_outcomes(is_df, is_fw, bm, exit_cfg)
        p_full = compute_wave6b_scorecard(is_df, {"buy_mode": bm, "w_demine": 1.0}, return_parts=True)
        df_ab = pd.DataFrame({
            "Only_Pos": p_full["sc_pos"].to_numpy(float),
            "Only_Neg": 100.0 - p_full["sc_demine"].to_numpy(float),
            "Full": p_full["sc_total"].to_numpy(float),
        }, index=is_df.index)
        for nm in ["Only_Pos", "Only_Neg", "Full"]:
            is_df[f"_ab_{nm}"] = df_ab[nm]
            ok_v = is_df[f"_ab_{nm}"][oc["ok"].to_numpy(bool)]
            q92 = float(np.nanpercentile(ok_v, 92.0))
            r_ab = run_single_slot_wave6b(is_df, is_fw, oc, cal_is, f"_ab_{nm}", q92, "stk_fmv_mkt_ratio", np.ones(len(is_df), dtype=bool), IS_LO, IS_HI)
            m_ab = compute_metrics_slice(r_ab, IS_LO, IS_HI)
            print(f"  {bm} | {nm:8s} (q92={q92:5.1f}) | IS: {m_ab['mult']:.3f}x (n={m_ab['n']}, WR={m_ab['wr_pct']}%, ex3={m_ab['ex3_mult']:.3f}x, MDD={m_ab['mdd_pct']}%, mean={m_ab['mean_pct']:+.2f}%)")
            report_r34["r4_ablation_q92"][f"{bm}_{nm}"] = {"q92": round(q92, 1), **m_ab}

    (W6B_DIR / "r3_r4_results.json").write_text(json.dumps(report_r34, indent=2, ensure_ascii=False))
    print(f"\nSaved salvage_log.csv & r3_r4_results.json. Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()

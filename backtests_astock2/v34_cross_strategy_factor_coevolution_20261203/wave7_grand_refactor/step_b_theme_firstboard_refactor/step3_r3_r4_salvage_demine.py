#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_r3_r4_salvage_demine.py — R3 4-Step Salvage & Positive-Only Scorecard + R4 Anti-Bear De-Mining + VAL CP1."""
from __future__ import annotations

import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _w7b_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, W7B_DIR, gcol, load_parquet_smart, rss_mb
from _w7b_metrics import compute_6bin_monotonicity, compute_metrics_slice
from _w7b_scorecard import compute_w7b_pillars
from _w7b_sim import precompute_swing_outcomes, run_single_slot_w7b

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _ic(x: np.ndarray, y: np.ndarray, m: np.ndarray) -> tuple[float, float, int]:
    ok = m & np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 50 or np.std(x[ok]) < 1e-12:
        return 0.0, 0.0, n
    sp = float(spearmanr(x[ok], y[ok]).statistic)
    t = sp * np.sqrt((n - 2) / max(1e-6, 1 - sp * sp))
    return round(sp, 4), round(float(t), 2), n


def run_4step_salvage(df_is: pd.DataFrame, rA4: np.ndarray, okA: np.ndarray, rB5: np.ndarray, okB: np.ndarray) -> pd.DataFrame:
    """Formal 4-Step Salvage diagnostic: Raw Fail -> Diagnosis -> Structural Transform -> Restored Alpha."""
    t1_op, t1_zt, t1_cl, t2_op = gcol(df_is, "t1_op_ret"), gcol(df_is, "t1_is_zt"), gcol(df_is, "t1_cl_ret"), gcol(df_is, "t2_op_ret")
    dm60 = gcol(df_is, "dist_ma60")
    pol_m = gcol(df_is, "pol_macro_amp")
    calmA = okA & (t1_op <= 0.03) & (dm60 <= 0.15)
    calmB = okB & (t1_zt < 0.5) & (t2_op <= 0.02) & (dm60 <= 0.18)

    items = [
        ("t2_bsub_cold_ign", "MODE_B", gcol(df_is, "t2_bsub_cold_ign"), okB, np.maximum(gcol(df_is, "t2_bsub_cold_ign"), gcol(df_is, "kpl_best_cold_ign")) * (1.0 - gcol(df_is, "prev_pos_60d_box")), calmB, "Raw cold-start confounded by extended high-pos junk; ix_cold_x_lowpos60 inside calm non-2ZT restores positive IC"),
        ("kpl_best_cold_ign", "MODE_B", gcol(df_is, "kpl_best_cold_ign"), okB, gcol(df_is, "ix_pol_x_cold"), calmB, "Pure KPL cold pulse fades without catalyst; interacting with Policy Super-Amplifier boosts IC"),
        ("pol_super_amp", "MODE_B", gcol(df_is, "pol_super_amp"), okB, pol_m + 0.5 * gcol(df_is, "pol_sec_match_5d"), okB, "zt_rsn_policy string noise dipped 1.8-2.8 bin; pure pol_macro_amp+pol_sec_match restores strict monotonicity"),
        ("stk_seal_to_fmv_pct", "MODE_A", -gcol(df_is, "stk_seal_to_fmv_pct"), okA, np.clip(2.5 - gcol(df_is, "stk_seal_to_fmv_pct"), -2.0, 2.5), calmA, "Massive seal-to-FMV triggers T+1 auction FOMO trap (-313bps); capping anti-FOMO avoids collapse"),
        ("intra_sub_fb_time_rk", "MODE_B", -gcol(df_is, "intra_sub_fb_time_rk", 99), okB, np.where(gcol(df_is, "intra_sub_n_yizi_ahead") == 0, 1.0, 0.0), okB, "Earliest seal time rank alone chases high T+1 gaps; Zero-Yizi-Ahead cleanly isolates non-clogged leaders (+147bps)"),
        ("t1_op_ret_sweetspot", "MODE_A", gcol(df_is, "t1_op_ret"), okA, np.where(t1_op <= 0.025, 1.0 - np.abs(t1_op + 0.015) * 10.0, -5.0), okA, "Linear open ret penalized chasing (>=4%=-301bps); [-3.5%,+2%] mild gap sweet-spot restores stability"),
        ("t1_cl_ret_sweetspot", "MODE_B", gcol(df_is, "t1_cl_ret"), okB, np.where(t1_zt < 0.5, 1.0 + np.clip(t1_cl, -0.05, 0.09) * 8.0, -5.0), okB, "T+1 2nd ZT gets -283bps at T+2; keeping healthy T+1 divergence without ZT gains +320bps"),
        ("t2_op_ret_sweetspot", "MODE_B", gcol(df_is, "t2_op_ret"), okB, np.where((t2_op >= -0.035) & (t2_op <= 0.015), 1.0, -2.0), okB, "T+2 high gap chases lose -263 to -451bps; [-3.5%,+1.5%] calm acceptance stabilizes return"),
    ]
    logs = []
    for fac, md, raw_x, m_r, sal_x, m_s, note in items:
        r_vec = rA4 if md == "MODE_A" else rB5
        ic0, t0, n0 = _ic(raw_x, r_vec, m_r)
        ic1, t1, n1 = _ic(sal_x, r_vec, m_s)
        logs.append({
            "factor": fac, "mode": md, "raw_ic": ic0, "raw_t": t0, "raw_n": n0,
            "salvaged_ic": ic1, "salvaged_t": t1, "salvaged_n": n1,
            "decision": "SALVAGED" if abs(ic1) > abs(ic0) and ic1 > 0 else "CONSTRAINED", "diagnosis": note,
        })
    return pd.DataFrame(logs)


def main() -> None:
    pool_iv = load_parquet_smart(CACHE_DIR / "pool_isval.parquet")
    fwd_iv = load_parquet_smart(CACHE_DIR / "fwd_isval.parquet")
    cal_df = pd.read_parquet(CACHE_DIR / "cal_full.parquet")
    m_is = pool_iv["sig_date"].astype(str).to_numpy() <= IS_HI
    df_is, fwd_is = pool_iv.loc[m_is].reset_index(drop=True), fwd_iv.loc[m_is].reset_index(drop=True)
    m_val = (pool_iv["sig_date"].astype(str).to_numpy() >= VAL_LO) & (pool_iv["sig_date"].astype(str).to_numpy() <= VAL_HI)
    df_val, fwd_val = pool_iv.loc[m_val].reset_index(drop=True), fwd_iv.loc[m_val].reset_index(drop=True)
    del pool_iv, fwd_iv

    oA4 = precompute_swing_outcomes(df_is, fwd_is, "MODE_A", {"mode": "FIXED", "h": 4, "ext_zt": True})
    oB5 = precompute_swing_outcomes(df_is, fwd_is, "MODE_B", {"mode": "FIXED", "h": 5, "ext_zt": True})
    salv_df = run_4step_salvage(df_is, oA4["g_ret"].to_numpy(float), oA4["ok"].to_numpy(bool), oB5["g_ret"].to_numpy(float), oB5["ok"].to_numpy(bool))
    salv_df.to_csv(W7B_DIR / "salvage_log.csv", index=False)

    # Evaluate Mode A vs Mode B scorecard on IS + Anti-Bear-Bias De-Mining + Policy Off vs On + VAL CP1
    out_summary: dict = {"rss_mb": rss_mb(), "runs": []}
    for bm, ecfg in [
        ("MODE_A", {"mode": "FIXED", "h": 1, "ext_zt": True}),
        ("MODE_A", {"mode": "FIXED", "h": 4, "ext_zt": True}),
        ("MODE_B", {"mode": "FIXED", "h": 5, "ext_zt": True}),
        ("MODE_B", {"mode": "POL_AMP_HOLD", "h": 5, "h_amp": 10, "pol_thr": 0.90, "pol_col": "pol_macro_amp", "ext_zt": True}),
    ]:
        sc_is_on = compute_w7b_pillars(df_is, buy_mode=bm, use_policy=True)
        sc_is_off = compute_w7b_pillars(df_is, buy_mode=bm, use_policy=False)
        sc_val_on = compute_w7b_pillars(df_val, buy_mode=bm, use_policy=True)

        df_is_tmp = df_is.copy()
        df_is_tmp["sc_w7b"] = sc_is_on["sc_w7b"].to_numpy()
        df_is_tmp["sc_w7b_nopol"] = sc_is_off["sc_w7b"].to_numpy()
        df_val_tmp = df_val.copy()
        df_val_tmp["sc_w7b"] = sc_val_on["sc_w7b"].to_numpy()

        out_is = precompute_swing_outcomes(df_is, fwd_is, bm, ecfg)
        out_val = precompute_swing_outcomes(df_val, fwd_val, bm, ecfg)
        ok_is, r_is = out_is["ok"].to_numpy(bool), out_is["g_ret"].to_numpy(float)
        ok_val, r_val = out_val["ok"].to_numpy(bool), out_val["g_ret"].to_numpy(float)

        bull_is = gcol(df_is, "c300_ret_20d") > 0.0
        mono_all = compute_6bin_monotonicity(df_is_tmp.loc[ok_is, "sc_w7b"].to_numpy(), r_is[ok_is])
        mono_bull = compute_6bin_monotonicity(df_is_tmp.loc[ok_is & bull_is, "sc_w7b"].to_numpy(), r_is[ok_is & bull_is])
        mono_bear = compute_6bin_monotonicity(df_is_tmp.loc[ok_is & (~bull_is), "sc_w7b"].to_numpy(), r_is[ok_is & (~bull_is)])
        mono_val = compute_6bin_monotonicity(df_val_tmp.loc[ok_val, "sc_w7b"].to_numpy(), r_val[ok_val])

        # Matched-quantile Only_Pos (p90 of sc_w7b) vs Only_Neg (p10) vs Full
        q90 = float(np.nanpercentile(df_is_tmp.loc[ok_is, "sc_w7b"], 90))
        q10 = float(np.nanpercentile(df_is_tmp.loc[ok_is, "sc_w7b"], 10))
        gate_is = np.ones(len(df_is_tmp), dtype=bool)
        gate_val = np.ones(len(df_val_tmp), dtype=bool)
        res_pos = run_single_slot_w7b(df_is_tmp, fwd_is, out_is, cal_df, "sc_w7b", q90, "ix_rel_lag_10d", gate_is, IS_LO, IS_HI, 30.0)
        res_neg = run_single_slot_w7b(df_is_tmp, fwd_is, out_is, cal_df, "sc_w7b", -999.0, "ix_rel_lag_10d", df_is_tmp["sc_w7b"].to_numpy() <= q10, IS_LO, IS_HI, 30.0)

        for q_thr in (75, 85, 90, 95):
            thr = float(np.nanpercentile(df_is_tmp.loc[ok_is, "sc_w7b"], q_thr))
            ri = run_single_slot_w7b(df_is_tmp, fwd_is, out_is, cal_df, "sc_w7b", thr, "ix_rel_lag_10d", gate_is, IS_LO, IS_HI, 30.0)
            rv = run_single_slot_w7b(df_val_tmp, fwd_val, out_val, cal_df, "sc_w7b", thr, "ix_rel_lag_10d", gate_val, VAL_LO, VAL_HI, 30.0, exclude_924=True)
            ri_np = run_single_slot_w7b(df_is_tmp, fwd_is, out_is, cal_df, "sc_w7b_nopol", float(np.nanpercentile(df_is_tmp.loc[ok_is, "sc_w7b_nopol"], q_thr)), "ix_rel_lag_10d", gate_is, IS_LO, IS_HI, 30.0)
            out_summary["runs"].append({
                "buy_mode": bm, "exit_mode": ecfg["mode"], "h": ecfg["h"], "q_thr": q_thr, "thr": round(thr, 1),
                "is": compute_metrics_slice(ri, IS_LO, IS_HI),
                "is_no_policy": compute_metrics_slice(ri_np, IS_LO, IS_HI),
                "val_ex924": compute_metrics_slice(rv, VAL_LO, VAL_HI, exclude_924=True),
                "mono_is_sp": mono_all["spearman"], "mono_bull_sp": mono_bull["spearman"],
                "mono_bear_sp": mono_bear["spearman"], "mono_val_sp": mono_val["spearman"],
                "only_pos_q90_mult": compute_metrics_slice(res_pos, IS_LO, IS_HI)["mult"],
                "only_neg_q10_mult": compute_metrics_slice(res_neg, IS_LO, IS_HI)["mult"],
            })

        # Pillar-by-pillar bull vs bear anti-bear-bias table for bm
        if ecfg["mode"] == "FIXED" and ecfg["h"] in (4, 5):
            pb_rows = []
            for pc in sc_is_on.columns:
                xv = sc_is_on[pc].to_numpy()
                pb_rows.append({
                    "pillar": pc, "ic_all": _ic(xv, r_is, ok_is)[0],
                    "ic_bull": _ic(xv, r_is, ok_is & bull_is)[0],
                    "ic_bear": _ic(xv, r_is, ok_is & (~bull_is))[0],
                    "ic_val": _ic(sc_val_on[pc].to_numpy(), r_val, ok_val)[0],
                })
            out_summary[f"pillars_{bm}_H{ecfg['h']}"] = pb_rows
            out_summary[f"mono6_{bm}_H{ecfg['h']}"] = {"is": mono_all, "bull": mono_bull, "bear": mono_bear, "val_ex924": mono_val}

    (W7B_DIR / "r3_r4_results.json").write_text(json.dumps(out_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R3+R4 DONE] RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
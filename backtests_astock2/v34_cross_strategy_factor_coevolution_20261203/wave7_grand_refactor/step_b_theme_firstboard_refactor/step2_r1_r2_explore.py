#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_r1_r2_explore.py — Wave 7B R1 (IS Baseline & Theme/Leader/Policy Anatomy) + R2 (250+ Atlas, Collinearity, Slicing)."""
from __future__ import annotations

import json
import sys
import numpy as np
import pandas as pd

from _w7b_atlas import build_is_factor_atlas, run_is_structure_slicing
from _w7b_common import CACHE_DIR, IS_HI, IS_LO, W7B_DIR, gcol, load_parquet_smart, rss_mb
from _w7b_metrics import compute_metrics_slice, greedy_ortho_prune
from _w7b_sim import precompute_swing_outcomes, run_single_slot_w7b

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _slice_stats(df: pd.DataFrame, ok: np.ndarray, ret: np.ndarray, name: str, cond: np.ndarray) -> dict:
    m = ok & cond
    n = int(m.sum())
    if n < 20:
        return {"slice": name, "n": n, "wr_pct": 0.0, "mean_bps": 0.0, "med_bps": 0.0, "p90_bps": 0.0}
    rv = ret[m]
    return {
        "slice": name, "n": n,
        "wr_pct": round(float((rv > 0).mean() * 100.0), 2),
        "mean_bps": round(float(rv.mean() * 1e4), 1),
        "med_bps": round(float(np.median(rv) * 1e4), 1),
        "p90_bps": round(float(np.percentile(rv, 90) * 1e4), 1),
    }


def main() -> None:
    pool_iv = load_parquet_smart(CACHE_DIR / "pool_isval.parquet")
    fwd_iv = load_parquet_smart(CACHE_DIR / "fwd_isval.parquet")
    cal_df = pd.read_parquet(CACHE_DIR / "cal_full.parquet")
    m_is = pool_iv["sig_date"].astype(str).to_numpy() <= IS_HI
    df_is = pool_iv.loc[m_is].reset_index(drop=True)
    fwd_is = fwd_iv.loc[m_is].reset_index(drop=True)
    del pool_iv, fwd_iv

    df_is["_base_sc"] = 50.0 + np.clip(gcol(df_is, "t2_bsub_t4_nb") - 50.0, -20.0, 40.0)
    gate_all = np.ones(len(df_is), dtype=bool)
    r1_table = []
    for bm, cfgs in [
        ("MODE_A", [{"mode": "FIXED", "h": h, "ext_zt": True} for h in (2, 3, 4, 5, 7, 10)] +
                   [{"mode": "POL_AMP_HOLD", "h": 3, "h_amp": 7, "pol_thr": 1.5, "ext_zt": True},
                    {"mode": "STAG_OR_TRAIL", "h": 4, "h_amp": 9, "pol_thr": 1.5, "ext_zt": True},
                    {"mode": "T2_HARV", "h": 4, "h_min": 2, "ext_zt": True}]),
        ("MODE_B", [{"mode": "FIXED", "h": h, "ext_zt": True} for h in (2, 3, 4, 5, 7, 10)] +
                   [{"mode": "POL_AMP_HOLD", "h": 4, "h_amp": 8, "pol_thr": 1.5, "ext_zt": True},
                    {"mode": "STAG_OR_TRAIL", "h": 5, "h_amp": 10, "pol_thr": 1.5, "ext_zt": True}]),
    ]:
        for cfg in cfgs:
            out = precompute_swing_outcomes(df_is, fwd_is, buy_mode=bm, exit_cfg=cfg)
            res = run_single_slot_w7b(df_is, fwd_is, out, cal_df, "_base_sc", 0.0, "t2_bsub_t4_nb", gate_all, IS_LO, IS_HI, 30.0)
            mt = compute_metrics_slice(res, IS_LO, IS_HI)
            ok = out["ok"].to_numpy(bool)
            r = out["g_ret"].to_numpy(float)
            r1_table.append({
                "buy_mode": bm, "exit_mode": cfg["mode"], "h": cfg["h"], "h_amp": cfg.get("h_amp", cfg["h"]),
                "raw_n": int(ok.sum()), "raw_mean_bps": round(float(r[ok].mean() * 1e4), 1), "raw_wr_pct": round(float((r[ok] > 0).mean() * 100.0), 2),
                **mt,
            })

    oA3 = precompute_swing_outcomes(df_is, fwd_is, "MODE_A", {"mode": "FIXED", "h": 3, "ext_zt": True})
    oA4 = precompute_swing_outcomes(df_is, fwd_is, "MODE_A", {"mode": "FIXED", "h": 4, "ext_zt": True})
    oA5 = precompute_swing_outcomes(df_is, fwd_is, "MODE_A", {"mode": "FIXED", "h": 5, "ext_zt": True})
    oA8 = precompute_swing_outcomes(df_is, fwd_is, "MODE_A", {"mode": "FIXED", "h": 8, "ext_zt": True})
    oB4 = precompute_swing_outcomes(df_is, fwd_is, "MODE_B", {"mode": "FIXED", "h": 4, "ext_zt": True})
    oB5 = precompute_swing_outcomes(df_is, fwd_is, "MODE_B", {"mode": "FIXED", "h": 5, "ext_zt": True})
    oB10 = precompute_swing_outcomes(df_is, fwd_is, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})

    okA4, rA4 = oA4["ok"].to_numpy(bool), oA4["g_ret"].to_numpy(float)
    okA8, rA8 = oA8["ok"].to_numpy(bool), oA8["g_ret"].to_numpy(float)
    okB5, rB5 = oB5["ok"].to_numpy(bool), oB5["g_ret"].to_numpy(float)
    pol_s = gcol(df_is, "pol_super_amp")
    cold_t2 = gcol(df_is, "t2_bsub_cold_ign")
    cold_kpl = gcol(df_is, "kpl_best_cold_ign")
    rk_sub = gcol(df_is, "intra_sub_fb_time_rk", 99)
    rk_kpl = gcol(df_is, "intra_kpl_fb_time_rk", 99)
    yz_ah = np.minimum(gcol(df_is, "intra_sub_n_yizi_ahead", 0), gcol(df_is, "intra_kpl_n_yizi_ahead", 0))
    t1_op = gcol(df_is, "t1_op_ret", 0.0)
    b20 = gcol(df_is, "is_20cm") > 0.5

    hyp_conds = [
        ("ALL_MODE_A_H4", gate_all), ("BOARD_10cm", ~b20), ("BOARD_20cm", b20),
        ("T2_ColdIgn>=3", cold_t2 >= 3.0), ("T2_ColdIgn>=5", cold_t2 >= 5.0),
        ("KPL_ColdIgn>=3", cold_kpl >= 3.0), ("KPL_Dormant>=20_ZT>=3", (gcol(df_is, "kpl_best_dormant") >= 20) & (gcol(df_is, "kpl_best_zt_cnt") >= 3)),
        ("T2_Crowded_ZT20>=15", gcol(df_is, "t2_bsub_zt1_prev20") >= 15.0),
        ("Sub_FB_TimeRk==1", rk_sub == 1), ("Sub_FB_TimeRk>=3", rk_sub >= 3),
        ("KPL_FB_TimeRk==1", rk_kpl == 1), ("KPL_FB_TimeRk>=3", rk_kpl >= 3),
        ("Sole_20cm_Sub_or_KPL", (gcol(df_is, "intra_sub_is_sole_20cm") == 1) | (gcol(df_is, "intra_kpl_is_sole_20cm") == 1)),
        ("Zero_Yizi_Ahead", (gcol(df_is, "intra_sub_n_yizi_ahead") == 0) & (gcol(df_is, "intra_kpl_n_yizi_ahead") == 0)),
        ("Has_Yizi_Ahead", yz_ah >= 1), ("Clean_Seal_SubRk1", (gcol(df_is, "stk_clean_seal") == 1) & (rk_sub == 1)),
        ("Pol_SuperAmp==0", pol_s < 0.2), ("Pol_SuperAmp>=1.2", pol_s >= 1.2), ("Pol_SuperAmp>=2.5", pol_s >= 2.5),
        ("Cold>=3_AND_Pol>=1.2", ((cold_t2 >= 3.0) | (cold_kpl >= 3.0)) & (pol_s >= 1.2)),
        ("Leader1_AND_Pol>=1.2", ((rk_sub == 1) | (rk_kpl == 1)) & (pol_s >= 1.2)),
        ("T1Op<-2%", t1_op < -0.02), ("T1Op_-2..1%", (t1_op >= -0.02) & (t1_op < 0.01)),
        ("T1Op_1..4%", (t1_op >= 0.01) & (t1_op < 0.04)), ("T1Op_4..7%", (t1_op >= 0.04) & (t1_op < 0.07)),
        ("T1Op>=7%", t1_op >= 0.07), ("Pol>=1.5_vs_H8_A", pol_s >= 1.5),
    ]
    hyp_rows = [_slice_stats(df_is, okA8 if nm == "Pol>=1.5_vs_H8_A" else okA4, rA8 if nm == "Pol>=1.5_vs_H8_A" else rA4, nm, cnd) for nm, cnd in hyp_conds]
    hyp_rows.append(_slice_stats(df_is, okA8, rA8, "Pol<0.5_H8_A", pol_s < 0.5))
    hyp_rows.append(_slice_stats(df_is, okB5, rB5, "ALL_MODE_B_H5", gate_all))
    hyp_rows.append(_slice_stats(df_is, okB5, rB5, "Pol>=1.2_MODE_B_H5", pol_s >= 1.2))
    hyp_rows.append(_slice_stats(df_is, okB5, rB5, "Cold>=3_Leader1_MODE_B_H5", ((cold_t2 >= 3.0) | (cold_kpl >= 3.0)) & ((rk_sub == 1) | (rk_kpl == 1))))

    df_is = df_is.drop(columns=["_base_sc"])
    atlas = build_is_factor_atlas(df_is, oA3["g_ret"].to_numpy(float), rA4, oA5["g_ret"].to_numpy(float), oB4["g_ret"].to_numpy(float), rB5, oB10["g_ret"].to_numpy(float))
    assert len(atlas) >= 200, f"Atlas < 200 factors: {len(atlas)}"
    atlas.to_csv(W7B_DIR / "factor_atlas_200plus.csv", index=False)

    kept, prune_log = greedy_ortho_prune(atlas, df_is, max_corr=0.65, max_keep=95)
    prune_log.to_csv(W7B_DIR / "collinearity_pruned.csv", index=False)

    top_sl = kept[:30] + [c for c in ("pol_super_amp", "pol_sec_match_5d", "t2_bsub_cold_ign", "kpl_best_cold_ign", "intra_sub_fb_time_rk", "intra_kpl_fb_time_rk") if c not in kept[:30]]
    sl_df = run_is_structure_slicing(df_is, top_sl, rA4)
    sl_df.to_csv(W7B_DIR / "structure_slicing_is.csv", index=False)

    summary = {
        "n_is_rows": int(len(df_is)), "n_atlas_factors": int(len(atlas)), "n_ortho_kept": int(len(kept)),
        "rss_mb": rss_mb(), "r1_baselines": r1_table, "r1_hypotheses": hyp_rows,
        "top35_factors": atlas.head(35).to_dict(orient="records"),
        "dim_counts": atlas["dim"].value_counts().to_dict(),
    }
    (W7B_DIR / "r1_r2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R1+R2 DONE] n_is={len(df_is):,} atlas={len(atlas)} ortho_kept={len(kept)} RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
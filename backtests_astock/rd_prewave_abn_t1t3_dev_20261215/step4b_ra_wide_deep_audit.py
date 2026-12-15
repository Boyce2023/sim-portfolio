#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4b_ra_wide_deep_audit.py — Deep audit of RA_Wide vs RA_Core & RB_Core: 57 perturbations, PIT, PBO & 200x MC."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
for _p in (CUR, SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic",
           SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402
from _lib_ra_audit import run_ra_wide_perturbations_and_ablation  # noqa: E402
from _v3_redteam_lib import audit_raw_pit_and_a14  # noqa: E402
from _w4d_eval_engine import compute_perf_stats, eval_subaccount_dr  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402


def main() -> None:
    t0 = time.time()
    bms, c3_px, c3_ret, d2prev = lp.load_indices()
    cal = sorted(c3_px.keys())
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal], dtype=np.float64) for k in ("60", "00")}
    pool = pd.read_parquet(lp.CACHE_DIR / "prewave_mother_pool.parquet")
    ohlc = pd.read_parquet(lp.CACHE_DIR / "prewave_cand_ohlc.parquet")
    stk_map = ls.build_stk_dict(ohlc, cal)
    del ohlc

    # 1. 57 perturbations & LOOCV ablation for RA_Wide
    p_df, a_df = run_ra_wide_perturbations_and_ablation(pool, stk_map, imaps, cal, c3_px, c3_ret, d2prev)
    p_df.to_csv(CUR / "stage4_ra_wide_perturbations.csv", index=False)
    a_df.to_csv(CUR / "stage4_ra_wide_ablation.csv", index=False)

    # Compute PBO (DEV top-50% configs vs OOS median) across Stage 1-2 dev finalists + perturbations
    med_oos = float(p_df["nav80_26"].median())
    top_dev = p_df[p_df["nav80_dev21_25"] >= p_df["nav80_dev21_25"].median()]
    pbo_pert = float((top_dev["nav80_26"] < med_oos).mean())
    pass80_2526 = float((p_df["nav80_25_26"] > 1.0).mean())
    pass120_2526 = float((p_df["nav120_25_26"] > 1.0).mean())
    pass80_26 = float((p_df["nav80_26"] > 1.0).mean())

    # 2. Independent raw PIT & 4-index A1..A4 audit on all 4 finalist ledgers
    pit_res = {}
    for nm in ("RA_Wide_PWAll_3_5B_1.3T_WC5", "RA_Core_PW12_3_5B_1.3T_WC5", "RB_Core_PW12_3_5B_1.3T_WC5", "RB_Wide_PWAll_3_5B_1.3T_WC5"):
        tdf = pd.read_parquet(lp.CACHE_DIR / f"trades_{nm}.parquet").copy()
        tdf["sig_date"] = tdf["orig_sig_date"].astype(str).str[:10]
        pit_res[nm] = audit_raw_pit_and_a14(tdf, cal, check_a14=True, allow_intraday_exit_tol=False)

    # 3. 200x MC shuffle on 2号独立副仓 (120bps & 150bps) comparing Sub5 vs Sub6+10% RA_Wide
    v3_rd = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
    ra_w = pd.read_parquet(lp.CACHE_DIR / "trades_RA_Wide_PWAll_3_5B_1.3T_WC5.parquet").copy()
    ra_w["sig_date"] = ra_w["orig_sig_date"].astype(str).str[:10]
    ra_w["score"] = ra_w["t_amt_yi"].astype(float)
    legs = {
        "V3_Abn_1s": (_norm_tr(v3_rd / "track2_abn_m5b/abn_combo/opt_trades.parquet"), 1),
        "V3_Y5_2s": (_norm_tr(v3_rd / "track1_y4a_y5/y5/opt_trades.parquet"), 2),
        "V3_Y4a_1s": (_norm_tr(v3_rd / "track1_y4a_y5/y4a/opt_trades.parquet"), 1),
        "V3_M5b_1s": (_norm_tr(v3_rd / "track2_abn_m5b/m5b/opt_trades.parquet"), 1),
        "V3_C1_2s": (_norm_tr(v3_rd / "track3_20cm_4b/c1_deepdip/opt_trades.parquet"), 2),
        "PW_RA_Wide_1s": (ra_w, 1),
    }
    sub5_w = [("V3_Abn_1s", 0.25), ("V3_Y5_2s", 0.20), ("V3_Y4a_1s", 0.20), ("V3_M5b_1s", 0.15), ("V3_C1_2s", 0.20)]
    sub6_w = [(k, w * 0.90) for k, w in sub5_w] + [("PW_RA_Wide_1s", 0.10)]
    cal_e25 = [d for d in cal if "2025-01-01" <= d <= "2026-12-11"]
    c3_arr = np.array([c3_ret.get(d, 0.0) for d in cal_e25], dtype=float)
    mc_out = {}
    for pname, pwts in [("Sub5_V3_Base", sub5_w), ("Sub6_Plus10_RA_Wide", sub6_w), ("RA_Wide_1s_Only", [("PW_RA_Wide_1s", 1.0)])]:
        navs150, mdds120 = [], []
        for s_i in range(200):
            dr150 = eval_subaccount_dr(legs, pwts, cal_e25, 150.0, rand_seed=8000 + s_i)
            dr120 = eval_subaccount_dr(legs, pwts, cal_e25, 120.0, rand_seed=8000 + s_i)
            navs150.append(compute_perf_stats(cal_e25, dr150, c3_arr, cal_e25[0], cal_e25[-1])["nav"])
            mdds120.append(compute_perf_stats(cal_e25, dr120, c3_arr, cal_e25[0], cal_e25[-1])["mdd%"])
        mc_out[pname] = {
            "mc150_p10": round(float(np.percentile(navs150, 10)), 3),
            "mc150_med": round(float(np.median(navs150)), 3),
            "mc150_win%": round(float((np.array(navs150) > 1.0).mean() * 100.0), 1),
            "mc120_mdd_p10": round(float(np.percentile(mdds120, 10)), 2),
        }

    # Check consecutive losses & full Sharpe/Calmar on RA_Wide up to 2026-12-14
    ra_seq = (ra_w[ra_w["buy_date"] >= "2025-01-01"]["net_ret_080"].to_numpy(float) > 0).tolist()
    max_consec_loss = cur_l = 0
    for win_b in ra_seq:
        cur_l = 0 if win_b else cur_l + 1
        max_consec_loss = max(max_consec_loss, cur_l)

    out_json = {
        "pbo_pert": round(pbo_pert, 4), "pert_n": len(p_df),
        "pass80_2526": round(pass80_2526, 4), "pass120_2526": round(pass120_2526, 4), "pass80_26": round(pass80_26, 4),
        "pit_audit": pit_res, "mc_subaccount_200x": mc_out, "ra_wide_2526_max_consec_loss": max_consec_loss,
    }
    (CUR / "stage4_ra_wide_audit.json").write_text(json.dumps(out_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out_json, indent=2, ensure_ascii=False))
    print(f"[DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()

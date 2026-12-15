#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4a_build_20cm_deltas.py — Build exact S6.0 20cm deltas across all cj rows & new L1 elig_b rows."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import step3_eval_20cm as st3  # noqa: E402

CJ_PKL = QUAR / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit/_cache/_cache_joint.pkl"


def main() -> None:
    t0 = time.time()
    print("[Step4a-Deltas] Loading cj L4/L2/L1 keys, W2B & panel20...", flush=True)
    for p in (SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb", SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import _jw_common  # noqa: F401
    cj = pickle.load(open(CJ_PKL, "rb"))
    c20 = pd.concat([cj["d21_80"], cj["d25_80"]], ignore_index=True)
    l4_cj = c20[c20["sid"] == "s_20cm_l4_v11"][["buy_date", "code6"]].copy().reset_index(drop=True)
    l4_cj["dt"] = l4_cj["buy_date"].astype(str).str[:10]
    l4_cj["c6"] = l4_cj["code6"].astype(str).str.zfill(6)
    l4_cj = l4_cj[["dt", "c6"]].drop_duplicates().reset_index(drop=True)
    cj_l1_keys = set(zip(c20.loc[c20["sid"] == "s_20cm_l1_lowopen", "buy_date"].astype(str).str[:10], c20.loc[c20["sid"] == "s_20cm_l1_lowopen", "code6"].astype(str).str.zfill(6)))
    del cj, c20
    gc.collect()

    base = st3.s7p.build_base_assets_5y()
    w2b = pickle.load(open(st3.W2B_PKL, "rb"))
    l2_base = st3._drop_old_new_cols(w2b["l2"], {"old_ov", "old_score_uni", "old_d_p1", "old_d_p2", "score_l2_old_full"})
    l1_keep_cols = ["dt", "c6", "sw2_max_stk", "v11_4b_exit_date", "v11_4b_ret_030", "simp_exit_date", "simp_ret_030", "old_score_uni", "old_elig_a", "old_elig_b",
                    "space_10d100_t1", "space_30d200_t1", "zdjk_active", "reg_letter_10d", "mkt_ice_3d_max", "z_role", "z_w1", "z_w_ov"]
    l1_w2b = w2b["l1"][[c for c in l1_keep_cols if c in w2b["l1"].columns]].copy()
    del w2b
    gc.collect()

    p20_cols = [
        "dt", "c6", "name", "ret", "open_ret", "adj_open", "adj_c", "ret_5d", "is_st",
        "prev_dt", "prev_ret", "prev_ret_3d", "prev_amt_yi", "prev_real_free_mcap_yi",
        "prev_float_mv_yi", "prev_seal_ratio", "prev_lhb_inst_net_yi", "prev_zt_cnt_60d",
        "prev_zt_cnt_120d", "prev_zt_cnt_20d", "prev_is_zt", "prev_is_yizi", "prev_streak",
        "prev_is_st", "prev_listed_days", "is_yizi_open", "prev_zdjk_active", "prev_halt_10d",
        "prev_reg_letter_10d", "reg_pre", "prev_tox_90d", "tox_pre", "prev_mkt10_zt",
        "prev_mkt20_zt", "mkt20_yz0925", "prev_mkt_amt_yi", "stk_amt_mkt_bps",
        "stk_amt20_mkt_bps", "stk_amt_vs_ma20", "d10_open_ret", "d10_lead_lag_5d",
        "hygiene_std", "kpl180_hit", "d10_plate", "cli_plate",
    ]
    p20 = pd.read_parquet(st3.PANEL20_PQ, columns=p20_cols)
    cal_5y = sorted(p20["dt"].unique().tolist())
    df10_slim = base["df_all_slim"][~base["df_all_slim"]["is_20cm"]].copy()
    p20_slim = p20[~p20["is_st"].eq(True)][["dt", "c6", "ret_5d"]].copy()
    p20_ret_df = p20[["dt", "c6", "ret"]].copy()
    p20_hyg = p20[p20["hygiene_std"].eq(True)].copy().reset_index(drop=True)
    del p20
    gc.collect()

    l1_base, _ = st3._prepare_l1_base(p20_hyg, l1_w2b, base, cal_5y)
    del p20_hyg, l1_w2b
    bw_slim = pd.read_parquet(st3.POOL_BW_PQ, columns=["dt", "c6", "prev_amt_yi"])
    bw_slim["dt"], bw_slim["c6"] = bw_slim["dt"].astype(str).str[:10], bw_slim["c6"].astype(str).str.zfill(6)
    mp_base, dts_mp = st3._load_mp_base()
    us_df = st3.utl.build_us_tech_for_ashare(cal_5y)
    s3_pools = pickle.load(open(OUT_DIR / "_cache/s3_20cm_pools.pkl", "rb"))
    gc.collect()

    base_l4_p1 = base_l2_pre = base_l1_sc = None
    l2_old_full = None
    out: dict[str, dict[str, Any]] = {}

    for arm_name, jpath in st3.ARMS:
        ta = time.time()
        tx = st3._build_tax_bundle(jpath, base, df10_slim, p20_slim, p20_ret_df, cal_5y, us_df, mp_base, dts_mp)

        # L4 p1_d on all 1,839 cj rows
        l4_a = st3.s7c._attach_kpl_and_w1(l4_cj, tx["p180_df"], tx["p1_map"], tx["cb_map"], tx["w1_ts"], tx["corr_map"], tx["yest_top3"], "arm")
        p1_arr = st3.s7c._p1_delta(l4_a["arm_act5"].to_numpy(), l4_a["arm_mon5"].to_numpy(), mult=0.5)
        if arm_name == "0_Baseline_KPL":
            base_l4_p1 = p1_arr.copy()
        d_l4 = p1_arr - base_l4_p1
        l4_delta_map = {(r.dt, r.c6): (float(d_l4[i]), str(r.arm_kp_eff)) for i, r in enumerate(l4_a[["dt", "c6", "arm_kp_eff"]].itertuples(index=False))}

        # L2 pre_c2 delta on all 418 w2b rows (covers 100% of cj L2)
        l2_a = st3.s7c._attach_kpl_and_w1(l2_base, tx["p180_df"], tx["p1_map"], tx["cb_map"], tx["w1_ts"], tx["corr_map"], tx["yest_top3"], "arm")
        arm_rk = st3._attach_l2_amt_rk(l2_a, bw_slim, tx["p180_df"])
        tmp2 = l2_a.copy()
        tmp2["plate_prev_zt_cnt"] = l2_a["arm_plate_prev_zt_cnt"]
        tmp2["plate_amt_rank_20cm"] = arm_rk
        tmp2["kpl_ind_money_confirm_5d"] = l2_a["arm_w1_mon5"]
        tmp2["kpl_flaky_ratio_5d"] = l2_a["arm_w1_flk5"]
        tmp2["kpl_spiral_break_flag"] = l2_a["arm_w1_spb"]
        tmp2["kpl_msg_20d_sum"] = l2_a["arm_w1_msg20"]
        tmp2["theme_us_corr_60d"] = l2_a["arm_us_corr"]
        tmp2["theme_csi_corr_20d"] = l2_a["arm_csi_corr"]
        sc_l2_arm_full = st3.bs.compute_buwen_scores(tmp2)["total"]
        if arm_name == "0_Baseline_KPL":
            l2_old_full = sc_l2_arm_full.copy()
        arm_dp1 = st3.s7c._p1_delta(l2_a["arm_act5"].to_numpy(), l2_a["arm_mon5"].to_numpy(), mult=1.0)
        arm_dp2 = st3.s7c._l2_p2(l2_a["arm_c2p"].to_numpy(), l2_a["arm_seal"].to_numpy())
        rk_old_w = np.where(arm_rk == 1, 1.0, np.where(arm_rk == 2, 0.4, 0.0))
        rk_new_w = np.where(arm_rk == 1, 1.0, np.where(arm_rk == 2, 0.6, 0.3))
        pz_arm = l2_a["arm_plate_prev_zt_cnt"].fillna(0.0).to_numpy(float)
        d_rk_s6 = 3.0 * st3.s7p.pwl(pz_arm, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new_w - rk_old_w) / st3.SD_L2 * 10.0
        l2_pre = (sc_l2_arm_full - l2_old_full) / st3.SD_L2 * 10.0 - (l2_base["old_d_p1"].to_numpy(float) + l2_base["old_d_p2"].to_numpy(float)) + (arm_dp1 + arm_dp2) + d_rk_s6
        if arm_name == "0_Baseline_KPL":
            base_l2_pre = l2_pre.copy()
        d_l2 = l2_pre - base_l2_pre
        l2_delta_map = {(str(r.dt)[:10], str(r.c6).zfill(6)): (float(d_l2[i]), str(r.arm_kp_eff)) for i, r in enumerate(l2_a[["dt", "c6", "arm_kp_eff"]].itertuples(index=False))}

        # L1 S6 score (no spb) & elig_a / elig_b on all cj L1 keys + brand-new elig_b>=70 from s3
        arm_pwl = st3.s7c._compute_l1_pwl_cols(l1_base, tx["p180_df"])
        el_a, el_b = arm_pwl["elig_a"].to_numpy(bool), arm_pwl["elig_b"].to_numpy(bool)
        in_cj_l1 = np.array([(str(d)[:10], str(c).zfill(6)) in cj_l1_keys for d, c in zip(l1_base["dt"], l1_base["c6"])], dtype=bool)
        el_u = el_a | el_b | in_cj_l1
        l1_sub = l1_base.loc[el_u].copy().reset_index(drop=True)
        l1_sub["pwl_elig_a"] = el_a[el_u]
        l1_sub["pwl_elig_b"] = el_b[el_u]
        l1_sub["pwl_raw_b"] = arm_pwl["raw_b"].to_numpy(float)[el_u]
        l1_sub = st3.s7c._attach_kpl_and_w1(l1_sub, tx["p180_df"], tx["p1_map"], tx["cb_map"], tx["w1_ts"], tx["corr_map"], tx["yest_top3"], "arm")
        km20 = tx["kmap_20d"].rename(columns={"kpl_plate": "arm_kp20"})
        l1_sub = l1_sub.merge(km20, on=["dt", "c6"], how="left")
        w1_sub = tx["w1_ts"][["dt", "industry", "solid_ewma_7d", "ind_money_confirm_5d", "flaky_ratio_5d", "spiral_break_flag"]].rename(
            columns={"industry": "arm_kp20", "solid_ewma_7d": "kpl_solid_ewma_7d", "ind_money_confirm_5d": "kpl_ind_money_confirm_5d",
                     "flaky_ratio_5d": "kpl_flaky_ratio_5d", "spiral_break_flag": "kpl_spiral_break_flag"}
        ).drop_duplicates(["dt", "arm_kp20"])
        l1_sub = l1_sub.merge(w1_sub, on=["dt", "arm_kp20"], how="left")
        sc_no_a2 = st3.score_20cm_continuous(l1_sub, use_kpl=True, use_a2=False)
        a2_adj = np.where((l1_sub["dt"] >= "2025-02-13").to_numpy(bool), st3.compute_a2_continuous_adj(l1_sub), 0.0)
        l1_dp1 = st3.s7c._p1_delta(l1_sub["arm_act5"].to_numpy(), l1_sub["arm_mon5"].to_numpy(), mult=1.0)
        l1_dp2 = st3.s7c._l1_p2_siph(l1_sub["arm_yz09"].to_numpy())
        sc_l1_w2b = 70.0 + (sc_no_a2 + a2_adj - st3.THR_L1) / st3.SD_L1 * 10.0 + l1_dp1 + l1_dp2
        spb_hit = l1_sub["kpl_solid_ewma_7d"].notna().to_numpy(bool) & l1_sub["kpl_spiral_break_flag"].fillna(False).to_numpy(bool)
        sc_l1_s6 = sc_l1_w2b + np.where(spb_hit, 4.0, 0.0) / st3.SD_L1 * 10.0

        cur_l1_map = {(str(r.dt)[:10], str(r.c6).zfill(6)): (float(sc_l1_s6[i]), bool(r.pwl_elig_a), bool(r.pwl_elig_b), str(r.arm_kp_eff))
                      for i, r in enumerate(l1_sub[["dt", "c6", "pwl_elig_a", "pwl_elig_b", "arm_kp_eff"]].itertuples(index=False))}
        if arm_name == "0_Baseline_KPL":
            base_l1_sc = {k: v[0] for k, v in cur_l1_map.items()}
        l1_delta_map = {
            k: (cur_l1_map[k][0] - base_l1_sc.get(k, 0.0), cur_l1_map[k][1], cur_l1_map[k][2], cur_l1_map[k][3])
            for k in cj_l1_keys if k in cur_l1_map
        }

        # Brand-new L1 elig_b >= 70.0 outside cj
        s3_l1 = s3_pools[arm_name]["L1"]
        if not s3_l1.empty:
            m_new = [(str(d)[:10], str(c).zfill(6)) not in cj_l1_keys for d, c in zip(s3_l1["dt"], s3_l1["c6"])]
            l1_new = s3_l1.loc[np.array(m_new, bool) & (s3_l1["sc_s6"] >= 70.0)].copy().reset_index(drop=True)
        else:
            l1_new = pd.DataFrame()

        out[arm_name] = {"l4_delta": l4_delta_map, "l2_delta": l2_delta_map, "l1_delta": l1_delta_map, "l1_new": l1_new}
        print(f"  {arm_name:20s} | l4_d!=0:{sum(abs(v[0])>1e-9 for v in l4_delta_map.values()):3d} | l2_d!=0:{sum(abs(v[0])>1e-9 for v in l2_delta_map.values()):3d} | l1_lost_elig:{sum(not (v[1] or v[2]) for v in l1_delta_map.values()):3d} | l1_new:{len(l1_new):2d} ({time.time()-ta:.1f}s)", flush=True)
        del tx, l4_a, l2_a, l1_sub, arm_pwl
        gc.collect()

    with open(OUT_DIR / "_cache/s4_20cm_deltas.pkl", "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step4a DONE in {time.time()-t0:.1f}s] Saved _cache/s4_20cm_deltas.pkl", flush=True)


if __name__ == "__main__":
    main()

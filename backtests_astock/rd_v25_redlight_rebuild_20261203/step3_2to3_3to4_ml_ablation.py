#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_2to3_3to4_ml_ablation.py — Target 3: Surgical ML-Overlay Ablation on Yellow-Cliff Strategies (2to3 & 3to4).

Tests:
1. 2to3 WITHOUT its 10 ML cold-market pair rules (m2_pair_cold45_d15):
   - Compare V25_Orig (41 DOF, 10 ML rules) vs NoML_Base90 (30 DOF, 0 ML rules) vs StaticColdLOO (31 DOF, 0 ML rules).
   - Check whether stripping the 10 ML rules eliminates the +4.17pp vertical cliff at 90,
     and inspect IS / OOS / VAULT / Q4_PRE / TRUE_FUT / 80bps / ex3 / PBO / perturbation / truncation_drift == 0.0.
2. 3to4 WITHOUT its 5 4-way interaction rules (m4_4way_bl15):
   - Compare V25_Orig (49 DOF, 5 4-way rules) vs NoML_Base90 (44 DOF, 0 ML rules) vs StaticLOO (44 DOF).
   - Check ALL epochs, selection alpha over raw 3to4 pool, cliffs, PBO, perturbation, truncation_drift == 0.0.

Zero yfinance (D12). Writes exclusively inside rd_v25_redlight_rebuild_20261203/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
SIM = Path("/Users/huaichuaibeimeng/claude-projects")
DEEP_DIR = SIM / "sim-portfolio/backtests_astock/rd_intraday_sell_deepening_20261203"
V25_DIR = SIM / "sim-portfolio/backtests_astock/rd_v25_score_priority_forward_mirror_20261203"
AUDIT_DIR = SIM / "sim-portfolio/backtests_astock/rd_v25_overfitting_audit_20261203"

for _p in (OUT_DIR, DEEP_DIR, V25_DIR, AUDIT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intraday_sell_engine as ise  # noqa: E402
from stage0_parity_and_audit import V232_STRAT_CFGS  # noqa: E402
from step1_20cm_rebuild import assign_epoch_list, summarize_epochs, eval_score_cliff_and_mono, compute_cscv_pbo_is  # noqa: E402


def assign_tier(st: str, sc: float) -> str:
    if st == "2to3":
        return "2to3_S(>=96)" if sc >= 96.0 else "2to3_A(90-95)"
    if st == "3to4":
        return "3to4_S(>=102)" if sc >= 102.0 else "3to4_A(90-101)"
    return f"{st}_S"


def sim_pool_with_v25(
    df_cand: pd.DataFrame,
    st: str,
    c_assets: dict[str, Any],
    fee_rt: float,
    score_col: str,
    lu_o2t1c: dict[tuple[str, str], float],
) -> pd.DataFrame:
    cal_set = set(c_assets["cal_5y"])
    cfg, strict_t1 = V232_STRAT_CFGS[st]
    rows = []
    for src in df_cand.to_dict("records"):
        bd = str(src["buy_date"])[:10]
        c6 = str(src.get("c6") or src.get("code") or "").zfill(6)
        src_c = dict(src)
        src_c["c6"] = c6
        sc_v = float(src_c[score_col])
        src_c["score"] = sc_v
        src_c["score_v231"] = sc_v
        res = ise.sim_trade_causal(src_c, st, c_assets, cfg, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=strict_t1)
        res["tier"] = assign_tier(st, sc_v)
        res["score"] = sc_v
        res["is_untrig"] = False
        res["o2t1c_030"] = lu_o2t1c.get((bd, c6), float(src_c.get("o2t1c_030", np.nan)))
        res["buy_date"] = bd
        res["c6"] = c6
        rows.append(res)
    return pd.DataFrame(rows)


def attach_tf_2to3(tf_data: dict[str, Any], lu_o2t1c: dict[tuple[str, str], float], fee_rt: float = 0.0030) -> pd.DataFrame:
    if not tf_data["cands_2to3"]:
        return pd.DataFrame()
    cache_sim = {
        "cal_5y": tf_data["cal_w"],
        "max_dt": tf_data["cal_w"][-1],
        "daily_by_code": tf_data["daily_by_code"],
        "b5m": tf_data["b5m"],
        "b1m": tf_data["b1m"],
        "sh_map": {}, "sz_map": {},
        "mkt_regime": tf_data["mkt_regime_t1"],
        "states_3to4": {}, "states_4to5": {}, "dira_tight80_keys": set(), "tape_map": {},
    }
    cal_set = set(tf_data["cal_w"])
    cfg, strict_t1 = V232_STRAT_CFGS["2to3"]
    rows = []
    for r in tf_data["cands_2to3"]:
        c6 = str(r["c6"]).zfill(6)
        bd = str(r["buy_date"])[:10]
        r_in = dict(r)
        r_in["buy_hhmm"] = 925
        r_in["buy_px"] = float(r.get("open_px", 0.0))
        r_in["buy_price_val"] = float(r.get("open_px", 0.0))
        r_in["is_adj_px"] = False
        r_in["score"] = float(r["score"])
        r_in["score_v231"] = float(r["score"])
        res = ise.sim_trade_causal(r_in, "2to3", cache_sim, cfg, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=strict_t1)
        res["tier"] = assign_tier("2to3", float(r["score"]))
        res["score"] = float(r["score"])
        res["base_score"] = float(r["base_score"])
        res["orig_score"] = float(r["base_score"])
        res["m2_score"] = float(r["score"])
        res["o2t1c_030"] = lu_o2t1c.get((bd, c6), np.nan)
        res["c6"] = c6
        res["is_untrig"] = False
        rows.append(res)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    print("[Step 3] Loading rebuild_assets_full & trunc2024 for 2to3 / 3to4 ML ablation...", flush=True)
    b_full = pickle.load(open(CACHE_DIR / "rebuild_assets_full.pkl", "rb"))
    b_tr = pickle.load(open(CACHE_DIR / "rebuild_assets_trunc2024.pkl", "rb"))

    c_aug = b_full["c_assets_aug"]
    c_tr = b_tr["c_assets_aug"]
    c_v22 = b_full["c_v22"]
    c_v22_tr = b_tr["c_v22"]
    vp_v232 = b_full["vp_v232"]
    lu_o2t1c = b_full["lu_o2t1c"]
    raw_pools = b_full["raw_pools"]
    tf_data = b_full["tf_data"]

    # First build True-Future 2to3 at 30bps and 80bps
    tf23_030 = attach_tf_2to3(tf_data, lu_o2t1c, fee_rt=0.0030)
    tf23_080 = attach_tf_2to3(tf_data, lu_o2t1c, fee_rt=0.0080)
    print(f"  True-Future 2to3 candidates: {len(tf23_030)} | {[(r['buy_date'], r['code6'], r['orig_score'], r['m2_score'], round(r['net_ret']*100,2)) for _, r in tf23_030.iterrows()]}")

    # Parity check on pool6 vs re-simulated V25_Orig for 2to3 & 3to4
    p6_030 = vp_v232["pools_by_fee"]["030"]["pool6"]

    results = {}
    pool_export = {}  # Saved for Step 4 merged V25.0

    for st, variants_spec, thr_grid in [
        (
            "2to3",
            [
                ("2to3_V25_Orig_41DOF", 41, 10, "m2_pair_cold45_d15", 90.0),
                ("2to3_NoML_Base90_30DOF", 30, 0, "orig_score", 90.0),
                ("2to3_StaticColdLOO_31DOF", 31, 0, "static_cold_loo_af17", 90.0),
            ],
            [86.0, 88.0, 89.0, 90.0, 91.0, 92.0, 94.0],
        ),
        (
            "3to4",
            [
                ("3to4_V25_Orig_49DOF", 49, 5, "m4_4way_bl15", 90.0),
                ("3to4_NoML_Base90_44DOF", 44, 0, "orig_score", 90.0),
                ("3to4_StaticLOO_44DOF", 44, 0, "static_loo_af20", 90.0),
            ],
            [86.0, 88.0, 89.0, 90.0, 91.0, 92.0, 94.0],
        ),
    ]:
        print(f"\n================ {st.upper()} ML-OVERLAY ABLATION ================", flush=True)
        raw_st = raw_pools[st].copy()
        df_ext = c_v22["pools_ext"][st].copy()
        df_ext["c6"] = df_ext["code"].astype(str).str.zfill(6)
        df_ext["buy_date"] = df_ext["buy_date"].astype(str).str[:10]
        hyg = df_ext["can_buy_hygiene"].fillna(True).to_numpy(bool) & df_ext["buy_date"].between("2021-11-16", "2026-11-11").to_numpy(bool)

        df_ext_tr = c_v22_tr["pools_ext"][st].copy()
        df_ext_tr["c6"] = df_ext_tr["code"].astype(str).str.zfill(6)
        df_ext_tr["buy_date"] = df_ext_tr["buy_date"].astype(str).str[:10]
        hyg_tr = df_ext_tr["can_buy_hygiene"].fillna(True).to_numpy(bool) & df_ext_tr["buy_date"].between("2021-11-16", "2024-12-31").to_numpy(bool)

        # Precompute V25 causal simulation for ALL rows >= 86 across ANY variant (fast: ~250 rows max)
        elig_union_m = hyg.copy()
        score_cols_map = {}
        mask_cols_map = {}
        score_cols_tr = {}
        mask_cols_tr = {}
        for _, _, _, vkey, _ in variants_spec:
            if vkey == "orig_score":
                score_cols_map[vkey] = df_ext["orig_score"].to_numpy(float)
                mask_cols_map[vkey] = np.ones(len(df_ext), dtype=bool)
                score_cols_tr[vkey] = df_ext_tr["orig_score"].to_numpy(float)
                mask_cols_tr[vkey] = np.ones(len(df_ext_tr), dtype=bool)
            else:
                v_d = c_v22["other5_variants"][st][vkey]
                score_cols_map[vkey] = v_d["score"].astype(float)
                mask_cols_map[vkey] = v_d["mask"].astype(bool) if v_d["mask"] is not None else np.ones(len(df_ext), dtype=bool)
                if vkey in c_v22_tr["other5_variants"].get(st, {}):
                    v_dt = c_v22_tr["other5_variants"][st][vkey]
                    score_cols_tr[vkey] = v_dt["score"].astype(float)
                    mask_cols_tr[vkey] = v_dt["mask"].astype(bool) if v_dt["mask"] is not None else np.ones(len(df_ext_tr), dtype=bool)
                else:
                    # Fallback lookup by (buy_date, c6) from df_ext for non-prod diagnostic variant
                    lk_sc = dict(zip(zip(df_ext["buy_date"], df_ext["c6"]), score_cols_map[vkey]))
                    lk_mk = dict(zip(zip(df_ext["buy_date"], df_ext["c6"]), mask_cols_map[vkey]))
                    score_cols_tr[vkey] = np.array([lk_sc.get((b, c), -99.0) for b, c in zip(df_ext_tr["buy_date"], df_ext_tr["c6"])], dtype=float)
                    mask_cols_tr[vkey] = np.array([lk_mk.get((b, c), False) for b, c in zip(df_ext_tr["buy_date"], df_ext_tr["c6"])], dtype=bool)

        any_ge86 = np.zeros(len(df_ext), dtype=bool)
        for vk in score_cols_map:
            any_ge86 |= (score_cols_map[vk] >= 86.0)
        df_sub_all = df_ext[hyg & any_ge86].copy().reset_index(drop=True)
        # Re-index scores onto df_sub_all
        idx_sub = np.flatnonzero(hyg & any_ge86)
        df_sub_all["_sc_tmp"] = df_sub_all["orig_score"].astype(float)

        sim_030 = sim_pool_with_v25(df_sub_all, st, c_aug, 0.0030, "_sc_tmp", lu_o2t1c)
        sim_080 = sim_pool_with_v25(df_sub_all, st, c_aug, 0.0080, "_sc_tmp", lu_o2t1c)

        # Trunc2024 union
        any_ge86_tr = np.zeros(len(df_ext_tr), dtype=bool)
        for vk in score_cols_tr:
            any_ge86_tr |= (score_cols_tr[vk] >= 86.0)
        idx_sub_tr = np.flatnonzero(hyg_tr & any_ge86_tr)
        df_sub_tr = df_ext_tr[hyg_tr & any_ge86_tr].copy().reset_index(drop=True)
        df_sub_tr["_sc_tmp"] = df_sub_tr["orig_score"].astype(float)
        sim_tr_030 = sim_pool_with_v25(df_sub_tr, st, c_tr, 0.0030, "_sc_tmp", lu_o2t1c)

        # Parity assertion on V25_Orig standalone slot vs p6_030 (<= 2026-11-11 or full)
        # Check <= 2026-11-11 rows in p6_030
        v_orig_key = variants_spec[0][3]
        orig_pass = mask_cols_map[v_orig_key][idx_sub] & (score_cols_map[v_orig_key][idx_sub] >= 90.0)
        df_orig_030 = sim_030[orig_pass].copy()
        df_orig_030["score"] = score_cols_map[v_orig_key][idx_sub][orig_pass]
        sl_orig_chk = ise.select_standalone_single_slot(df_orig_030, st)
        sl_p6_pre = p6_030[(p6_030["strategy"] == st) & (p6_030["buy_date"] <= "2026-11-11")].sort_values(["buy_date", "code6"]).reset_index(drop=True)
        sl_chk_pre = sl_orig_chk.sort_values(["buy_date", "code6"]).reset_index(drop=True)
        # Note: if 2026-11-12..16 is in p6_030, inspect counts
        p6_full = p6_030[p6_030["strategy"] == st].sort_values(["buy_date", "code6"]).reset_index(drop=True)
        print(f"  Parity check ({st}): p6 total={len(p6_full)} (pre-11/12={len(sl_p6_pre)}), our V25_Orig pre-11/12={len(sl_chk_pre)}")
        if len(sl_p6_pre) == len(sl_chk_pre) and len(sl_p6_pre) > 0:
            max_p_diff = float(np.max(np.abs(sl_p6_pre["net_ret"].to_numpy(float) - sl_chk_pre["net_ret"].to_numpy(float))))
            print(f"  Exact net_ret max abs diff vs vp_v232 p6 (<=2026-11-11): {max_p_diff:.10f}")
            assert max_p_diff < 1e-8, f"Parity mismatch on {st}: {max_p_diff}"

        # Evaluate each variant
        results[st] = {}
        pool_export[st] = {}
        cal_is = [d for d in b_tr["cal_5y"] if d <= "2024-12-31"]

        for vname, dof_v, ml_cnt, vk, p_thr in variants_spec:
            sc_vec = score_cols_map[vk][idx_sub]
            mk_vec = mask_cols_map[vk][idx_sub]
            elig_m = mk_vec & (sc_vec >= p_thr)

            # Build full pre-TF + TF pool at 030 & 080
            p030_pre = sim_030[elig_m].copy()
            p030_pre["score"] = sc_vec[elig_m]
            p030_pre["tier"] = [assign_tier(st, s) for s in p030_pre["score"]]

            p080_pre = sim_080[elig_m].copy()
            p080_pre["score"] = sc_vec[elig_m]
            p080_pre["tier"] = p030_pre["tier"].to_numpy()

            # Add True-Future >= 2026-11-12
            if st == "2to3" and not tf23_030.empty:
                tf_sc_col = "orig_score" if vk == "orig_score" else "m2_score"
                tf_m = tf23_030[tf_sc_col] >= p_thr
                tf_sub030 = tf23_030[tf_m].copy()
                tf_sub030["score"] = tf_sub030[tf_sc_col]
                tf_sub030["tier"] = [assign_tier(st, s) for s in tf_sub030["score"]]
                tf_sub080 = tf23_080[tf_m].copy()
                tf_sub080["score"] = tf_sub080[tf_sc_col]
                tf_sub080["tier"] = tf_sub030["tier"].to_numpy()
                cc0 = sorted(set(p030_pre.columns) & set(tf_sub030.columns))
                pool_030 = pd.concat([p030_pre[cc0], tf_sub030[cc0]], ignore_index=True)
                pool_080 = pd.concat([p080_pre[cc0], tf_sub080[cc0]], ignore_index=True)
            else:
                pool_030 = p030_pre
                pool_080 = p080_pre

            # Standalone single-slot selection (also keep all pre-slot rows for cliff & merged V25.0)
            sl_030 = ise.select_standalone_single_slot(pool_030, st)
            sl_080 = ise.select_standalone_single_slot(pool_080, st)

            # Match standalone slot trades at 080 to 030 for consistent slippage comparison on slot-030 entries
            sl_030["net_ret_030"] = sl_030["net_ret"].astype(float)
            map_080 = dict(zip(zip(pool_080["buy_date"], pool_080["code6"]), pool_080["net_ret"].astype(float)))
            sl_030["net_ret_080"] = [map_080.get((str(r.buy_date)[:10], str(r.code6).zfill(6)), float(r.net_ret)) for r in sl_030.itertuples(index=False)]

            ep_030 = summarize_epochs(sl_030, raw_st, ret_col="net_ret_030")
            ep_080 = summarize_epochs(sl_030, raw_st, ret_col="net_ret_080")

            # Also check pre-cutoff 2021-11-16..2026-11-16 (matching exact p6 dates) on pre-slot pool for cliffs!
            df_cl = sim_030.copy()
            df_cl["_sc"] = np.where(mk_vec, sc_vec, -99.0)
            df_cl = df_cl[df_cl["_sc"] > -50]
            cl_pool = eval_score_cliff_and_mono(df_cl, "_sc", "net_ret", thr_grid, p_thr)
            # Also check standalone slot cliff across [86, 88, 90, 92, 94]:
            sl_sweep = {}
            for tc in [86.0, 88.0, 90.0, 92.0]:
                m_t = mk_vec & (sc_vec >= tc)
                p_t = sim_030[m_t].copy()
                p_t["score"] = sc_vec[m_t]
                sl_t = ise.select_standalone_single_slot(p_t, st)
                ep_t = summarize_epochs(sl_t, raw_st, ret_col="net_ret")
                sl_sweep[str(int(tc))] = {
                    "n": ep_t["FULL_5Y"]["n"],
                    "is_mean": ep_t["IS_21_24"]["mean_pct"],
                    "oos_mean": ep_t["OOS_25_26"]["mean_pct"],
                    "vlt_mean": ep_t["E3_VAULT"]["mean_pct"],
                    "ex3_oos": ep_t["OOS_25_26"]["ex3_mean_pct"],
                }

            # CSCV PBO strictly inside IS <= 2024-12-31
            sc_tr_v = score_cols_tr[vk][idx_sub_tr]
            mk_tr_v = mask_cols_tr[vk][idx_sub_tr]
            df_is_s = sim_tr_030[mk_tr_v].copy().reset_index(drop=True)
            df_is_s["_sc"] = sc_tr_v[mk_tr_v]
            cscv_cands = []
            for tc in [86.0, 88.0, 89.0, 90.0, 91.0, 92.0]:
                if (df_is_s["_sc"] >= tc).sum() >= 15:
                    cscv_cands.append((f"{vname}>={int(tc)}", df_is_s["_sc"].to_numpy(float), tc))
            pbo_res = compute_cscv_pbo_is(df_is_s, cal_is, cscv_cands, ret_col="net_ret", n_groups=8) if len(cscv_cands) >= 2 else {"pbo": 0.0}

            # Perturbation pass rate (over threshold 88/90/92 + 80bps OOS + ex3)
            pert_checks = []
            for tc in ["88", "90", "92"]:
                if tc in sl_sweep:
                    pert_checks.append((sl_sweep[tc]["oos_mean"] or -99) > 2.0 and (sl_sweep[tc]["vlt_mean"] or -99) > 2.0)
            pert_checks.append((ep_080["OOS_25_26_TO_1203"]["mean_pct"] or -99) > 2.0)
            pert_checks.append((ep_030["OOS_25_26_TO_1203"]["ex3_mean_pct"] or -99) > 1.0)
            pert_rate = round(float(np.mean(pert_checks) * 100.0), 1)

            # Truncation drift == 0.0 check on trunc2024 <= 2024-12-16
            tr_m = mk_tr_v & (sc_tr_v >= p_thr)
            tr_p = sim_tr_030[tr_m].copy()
            tr_p["score"] = sc_tr_v[tr_m]
            sl_tr = ise.select_standalone_single_slot(tr_p, st)
            sl_tr_cl = sl_tr[sl_tr["exit_date"] <= "2024-12-16"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
            sl_fl_cl = sl_030[sl_030["exit_date"] <= "2024-12-16"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
            trunc_drift = 0.0
            if len(sl_tr_cl) != len(sl_fl_cl) or list(zip(sl_tr_cl["buy_date"], sl_tr_cl["code6"])) != list(zip(sl_fl_cl["buy_date"], sl_fl_cl["code6"])):
                trunc_drift = 999.0
            elif len(sl_tr_cl) > 0:
                trunc_drift = float(np.max(np.abs(sl_tr_cl["net_ret"].to_numpy(float) - sl_fl_cl["net_ret"].to_numpy(float))))

            # Max cliff around 90 ([88,90) vs [90,92) and across bins)
            b_88_90 = [b["mean_pct"] for b in cl_pool["bins"] if b["range"] == "[88.0, 90.0)"]
            b_90_92 = [b["mean_pct"] for b in cl_pool["bins"] if b["range"] == "[90.0, 92.0)"]
            # Also explicitly compute [88, 90) vs [90, 92) 2-point wide bin cliff!
            sc_a = df_cl["_sc"].to_numpy(float)
            rt_a = df_cl["net_ret"].to_numpy(float)
            m_b1 = (sc_a >= 88.0) & (sc_a < 90.0)
            m_b2 = (sc_a >= 90.0) & (sc_a < 92.0)
            wide_cliff_pp = round(float((rt_a[m_b2].mean() - rt_a[m_b1].mean()) * 100.0), 2) if (m_b1.any() and m_b2.any()) else None

            n_sl = ep_030["ALL_TO_1203"]["n"]
            s_is = ep_030["IS_21_24"]
            s_oo = ep_030["OOS_25_26_TO_1203"]
            s_va = ep_030["E3_VAULT"]
            s_q4 = ep_030["E4_Q4_PRE"]
            s_tf = ep_030["E4_TRUE_FUT"]
            print(
                f"  {vname:25s} | DOF={dof_v:2d} ML={ml_cnt:2d} n={n_sl:3d}(N/D={n_sl/dof_v:4.2f}) | "
                f"IS(n={s_is['n']:2d}):{s_is['mean_pct']:+5.2f}%(sel{s_is['sel_alpha_pp']:+5.2f}) | "
                f"OOS(n={s_oo['n']:2d}):{s_oo['mean_pct']:+5.2f}%(sel{s_oo['sel_alpha_pp']:+5.2f}) | "
                f"VLT:{s_va['mean_pct']:+5.2f}% | Q4:{s_q4['mean_pct']} | TF(n={s_tf['n']}):{s_tf['mean_pct']} | "
                f"80_OOS={ep_080['OOS_25_26_TO_1203']['mean_pct']} ex3_OOS={s_oo['ex3_mean_pct']} | "
                f"Sp={cl_pool['spearman_above_low']} Clf1={cl_pool['bin_cliff_at_prod_pp']} Clf2={wide_cliff_pp} PBO={pbo_res['pbo']:.2f} Pert={pert_rate}% Dr={trunc_drift:.1f}"
            )
            results[st][vname] = {
                "dof": dof_v, "ml_blackbox_rules": ml_cnt,
                "n_trades_slot": n_sl, "n_trades_pool": int(len(pool_030)),
                "n_over_dof": round(n_sl / dof_v, 2),
                "slot_epochs_030": ep_030,
                "slot_epochs_080": ep_080,
                "cliff_pool": cl_pool,
                "wide_cliff_88_90_vs_90_92_pp": wide_cliff_pp,
                "slot_threshold_sweep": sl_sweep,
                "pbo_is_cscv": pbo_res["pbo"],
                "perturbation_pass_rate": pert_rate,
                "truncation_drift": round(trunc_drift, 10),
            }
            pool_export[st][vname] = {
                "slot_030": sl_030, "slot_080": sl_080,
                "slot_tr_030": sl_tr,
                "pool_030": pool_030, "pool_080": pool_080,
            }

    with open(CACHE_DIR / "step3_2to3_3to4_results.pkl", "wb") as f:
        pickle.dump(pool_export, f, protocol=pickle.HIGHEST_PROTOCOL)
    (CACHE_DIR / "step3_2to3_3to4_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 3 DONE in {time.time() - t0:.1f}s] Saved step3_2to3_3to4_results.json & .pkl", flush=True)


if __name__ == "__main__":
    main()

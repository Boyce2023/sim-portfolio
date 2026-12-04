#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_atomic_ablation.py — Step 1: 103-Rule Atomic Decomposition & LOO Ablation
Strictly evaluates V25.0 consecutive-board family (1to2, 2to3, 3to4_NoML, 4to5)
on IS (<= 2023-12-31) and VAL / VAL_EX924 (2024-01-01..2024-12-31, excl. 2024-09-24..2024-10-10).
ZERO 2025+ data loaded or inspected. Zero yfinance (D12). Read-only SQLite (?mode=ro).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
TRIB_DIR = SIM / "backtests_astock/rd_v25_all7_human_factor_tribunal_20261203"
REBUILD_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"

for _p in (TRIB_DIR, REBUILD_DIR, DEEP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import tribunal_adapters_a as ta  # noqa: E402
import tribunal_lib as tl  # noqa: E402
import tribunal_engine as te  # noqa: E402

EX924_LO = "2024-09-24"
EX924_HI = "2024-10-10"

# Physical atom family mapping for all 103 rules across 1to2/2to3/3to4/4to5
ATOM_CLUSTER_MAP = {
    # 1. Liquidity & Scale (MUST normalize vs market!)
    "1T_15_mcap": ("SIZE_LIQUIDITY", "SHARED_OR_NORM"),
    "1T_16_amt": ("SIZE_LIQUIDITY", "SHARED_OR_NORM"),
    "1T_42_cap90": ("SIZE_LIQUIDITY", "COLLINEAR_REDUNDANT"),
    "3T_01_px20": ("SIZE_LIQUIDITY", "TIER_SPECIFIC"),
    "4T_14_px_gt20": ("SIZE_LIQUIDITY", "TIER_SPECIFIC"),
    "3T_14_lk_fm_bad": ("CHIP_LOCK_TURN", "SHARED_OR_NORM"),
    "4T_01_f49_chip": ("CHIP_LOCK_TURN", "SHARED_OR_NORM"),
    "2T_12_lockturn": ("CHIP_LOCK_TURN", "SHARED_OR_NORM"),
    # 2. Pre-Start Position / Runup / Drawdown
    "1T_17_dd20": ("PRE_POSITION_DD", "COLLINEAR_REDUNDANT"),
    "1T_18_dd60": ("PRE_POSITION_DD", "COLLINEAR_REDUNDANT"),
    "1T_19_nshape": ("PRE_POSITION_DD", "COLLINEAR_REDUNDANT"),
    "1T_20_pos20": ("PRE_POSITION_DD", "SHARED_CORE"),
    "1T_21_clean_brk60": ("PRE_POSITION_DD", "TIER_SPECIFIC"),
    "1T_22_d0_pct": ("PRE_POSITION_DD", "TIER_SPECIFIC"),
    "1T_23_ret_pre10": ("PRE_POSITION_DD", "LOAD_BEARING_WALL"),
    "1T_37_d_ov": ("PRE_POSITION_DD", "COLLINEAR_REDUNDANT"),
    "2T_11_pos20": ("PRE_POSITION_DD", "SHARED_CORE"),
    "3T_21_pos20": ("PRE_POSITION_DD", "SHARED_CORE"),
    # 3. Board Turnover, Micro-Tape & Seal Quality
    "1T_24_to": ("SEAL_TURNOVER", "SHARED_CORE"),
    "1T_25_vol_ratio": ("SEAL_TURNOVER", "COLLINEAR_REDUNDANT"),
    "1T_38_is_ht": ("SEAL_TURNOVER", "COLLINEAR_REDUNDANT"),
    "2T_09_deepwash": ("SEAL_TURNOVER", "TIER_SPECIFIC"),
    "2T_10_weakseal": ("SEAL_TURNOVER", "LOAD_BEARING_WALL"),
    "2T_17_u4_late": ("SEAL_TURNOVER", "SHARED_CORE"),
    "2T_18_u5_yizi": ("SEAL_TURNOVER", "SHARED_CORE"),
    "3T_08_to_band": ("SEAL_TURNOVER", "LOAD_BEARING_WALL"),
    "3T_09_seal_am": ("SEAL_TURNOVER", "SHARED_CORE"),
    "3T_15_to_oob": ("SEAL_TURNOVER", "COLLINEAR_REDUNDANT"),
    "4T_08_left_obc_turn": ("SEAL_TURNOVER", "TIER_SPECIFIC"),
    "4T_07_left_yz_sw": ("SEAL_TURNOVER", "TIER_SPECIFIC"),
    # 4. Buy-Day Auction Open Sweet-Spot & Rival Ranking
    "1T_29_true_buy_rk": ("AUCTION_OPEN_RANK", "LOAD_BEARING_WALL"),
    "1T_30_mkt_open_rk": ("AUCTION_OPEN_RANK", "COLLINEAR_REDUNDANT"),
    "1T_31_open_lead": ("AUCTION_OPEN_RANK", "SHARED_CORE"),
    "1T_33_open_sweet": ("AUCTION_OPEN_RANK", "SHARED_CORE"),
    "1T_36_q_pen": ("AUCTION_OPEN_RANK", "TIER_SPECIFIC"),
    "2T_13_green": ("AUCTION_OPEN_RANK", "LOAD_BEARING_WALL"),
    "3T_12_not_top1": ("AUCTION_OPEN_RANK", "SHARED_CORE"),
    "4T_04_rival_open": ("AUCTION_OPEN_RANK", "LOAD_BEARING_WALL"),
    "4T_05_left_v34_sole": ("LEFT_GENE", "COLLINEAR_REDUNDANT"),
    "4T_06_left_held34": ("LEFT_GENE", "COLLINEAR_REDUNDANT"),
    # 5. Theme Breadth, Mainline Heat & Peer Echelon
    "1T_01_rk_theme": ("THEME_ECHELON", "SHARED_CORE"),
    "1T_02_p_sz": ("THEME_ECHELON", "SHARED_CORE"),
    "1T_03_has_new_term": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "1T_04_own_new_term": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "1T_05_spark_bonus": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "1T_08_is_tech": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "1T_09_theme_gap20": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "1T_10_t_score_sc": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "1T_11_s_elo_sc": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "1T_12_is_gran": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "1T_13_s_elo_tier": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "1T_32_plate_yizi": ("THEME_ECHELON", "SHARED_CORE"),
    "1T_34_outsider": ("THEME_ECHELON", "TIER_SPECIFIC"),
    "1T_35_y_v17": ("THEME_ECHELON", "SHARED_CORE"),
    "1T_43_dom_t3": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "2T_01_hhi_lo": ("THEME_ECHELON", "SHARED_CORE"),
    "2T_04_midwarm": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "2T_05_elo_ice": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "2T_06_3b_press": ("THEME_ECHELON", "REGIME_GUARDRAIL"),
    "2T_14_u1_tech": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "2T_15_u2_new": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "2T_16_u3_pulse": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "3T_04_fb_peers": ("THEME_ECHELON", "LOAD_BEARING_WALL"),
    "3T_06_elo115": ("THEME_ECHELON", "COLLINEAR_REDUNDANT"),
    "3T_13_peer_dn": ("THEME_ECHELON", "SHARED_CORE"),
    "3T_17_fb_yizi": ("THEME_ECHELON", "SHARED_CORE"),
    "4T_13_plate_3b": ("THEME_ECHELON", "REGIME_GUARDRAIL"),
    # 6. Notice / Event Catalyst
    "1T_06_notice_hard": ("CATALYST_NOTICE", "COLLINEAR_REDUNDANT"),
    "1T_07_is_ma": ("CATALYST_NOTICE", "TIER_SPECIFIC"),
    # 7. LHB & Social Crowd & IR
    "2T_07_xq_hot": ("CROWD_LHB_XUEQIU", "LOAD_BEARING_WALL"),
    "2T_08_ir20": ("CROWD_LHB_XUEQIU", "TIER_SPECIFIC"),
    "1T_39_has_ir": ("CROWD_LHB_XUEQIU", "COLLINEAR_REDUNDANT"),
    "3T_05_zero_lh": ("CROWD_LHB_XUEQIU", "SHARED_CORE"),
    "3T_11_surf_yz": ("CROWD_LHB_XUEQIU", "SHARED_CORE"),
    "3T_18_lh3": ("CROWD_LHB_XUEQIU", "COLLINEAR_REDUNDANT"),
    "3T_22_xq4": ("CROWD_LHB_XUEQIU", "SHARED_CORE"),
    "4T_09_lhb_quant": ("CROWD_LHB_XUEQIU", "REGIME_GUARDRAIL"),
    "4T_10_lhb_inst": ("CROWD_LHB_XUEQIU", "COLLINEAR_REDUNDANT"),
    "4T_11_lhb_topyz": ("CROWD_LHB_XUEQIU", "COLLINEAR_REDUNDANT"),
    "4T_12_lhb_lh3": ("CROWD_LHB_XUEQIU", "SHARED_CORE"),
    # 8. Market Regime / Height / Calendar / Headroom
    "1T_14_wk_mask": ("REGIME_HEIGHT_CAL", "COLLINEAR_REDUNDANT"),
    "1T_26_mkt_seal": ("REGIME_HEIGHT_CAL", "SHARED_CORE"),
    "1T_27_mkt_dt": ("REGIME_HEIGHT_CAL", "COLLINEAR_REDUNDANT"),
    "1T_28_mkt_zt": ("REGIME_HEIGHT_CAL", "SHARED_CORE"),
    "1T_40_climax95": ("REGIME_HEIGHT_CAL", "REGIME_GUARDRAIL"),
    "1T_41_seal80": ("REGIME_HEIGHT_CAL", "REGIME_GUARDRAIL"),
    "1T_44_v20_fb20": ("REGIME_HEIGHT_CAL", "LOAD_BEARING_WALL"),
    "2T_02_promo_lo": ("REGIME_HEIGHT_CAL", "SHARED_CORE"),
    "2T_03_maxb3": ("REGIME_HEIGHT_CAL", "SHARED_CORE"),
    "3T_02_maxb4": ("REGIME_HEIGHT_CAL", "SHARED_CORE"),
    "3T_03_zt_warm": ("REGIME_HEIGHT_CAL", "SHARED_CORE"),
    "3T_07_3b_dt0": ("REGIME_HEIGHT_CAL", "COLLINEAR_REDUNDANT"),
    "3T_10_ex_reg": ("HYGIENE_OR_REG", "SHARED_HYGIENE"),
    "3T_16_csi_dn": ("REGIME_HEIGHT_CAL", "SHARED_CORE"),
    "3T_19_3b_dt2": ("REGIME_HEIGHT_CAL", "COLLINEAR_REDUNDANT"),
    "3T_20_jan_may": ("REGIME_HEIGHT_CAL", "COLLINEAR_REDUNDANT"),
    "4T_02_f58_headroom": ("HYGIENE_OR_REG", "LOAD_BEARING_WALL"),
    "4T_03_status_lead": ("REGIME_HEIGHT_CAL", "SHARED_CORE"),
    "4T_15_mkt_nuke": ("REGIME_HEIGHT_CAL", "COLLINEAR_REDUNDANT"),
    "4T_16_f47_reb": ("REGIME_HEIGHT_CAL", "TIER_SPECIFIC"),
    "4T_17_dow_mon": ("REGIME_HEIGHT_CAL", "COLLINEAR_REDUNDANT"),
    "4T_18_dow_thufri": ("REGIME_HEIGHT_CAL", "REGIME_GUARDRAIL"),
    "4T_19_jan_may": ("REGIME_HEIGHT_CAL", "COLLINEAR_REDUNDANT"),
}


def _slice_eval(sl: pd.DataFrame, lo: str, hi: str, ex924: bool = False) -> tuple[int, float, float]:
    if sl.empty:
        return 0, 0.0, 0.0
    bd = sl["buy_date"].astype(str).str[:10]
    m = (bd >= lo) & (bd <= hi)
    if ex924:
        m = m & (~((bd >= EX924_LO) & (bd <= EX924_HI)))
    sub = sl[m]
    if sub.empty:
        return 0, 0.0, 0.0
    r = sub["net_ret_030"].to_numpy(float)
    ew = float(sub.groupby(bd[m])["net_ret_030"].mean().mean() * 100.0)
    return int(len(sub)), float(r.mean() * 100.0), ew


def main() -> None:
    t0 = time.time()
    print("[Step 1] Loading strictly truncated <= 2024-12-31 assets (ZERO 2025+ exposure)...", flush=True)
    ra_tr = pickle.load(open(REBUILD_DIR / "_cache/rebuild_assets_trunc2024.pkl", "rb"))
    P = pickle.load(open(TRIB_DIR / "_cache/tribunal_precomp.pkl", "rb"))

    lu1 = P["mc_raw"]["o2t1c_lu"]
    reg_tr = ra_tr["reg_idx"]
    bundles_tr = {
        "1to2": ta.build_1to2_side(ra_tr["c_v22"], P["u12_trunc"], lu1, reg_tr),
        "2to3": ta.build_2to3_side(ra_tr["c_v22"], P["sim23_34"]["trunc2024"]["2to3"], lu1, reg_tr),
        "3to4": ta.build_3to4_side(ra_tr["c_v22"], P["sim23_34"]["trunc2024"]["3to4"], lu1, reg_tr),
        "4to5": ta.build_4to5_side(P["df45_trunc"], lu1, reg_tr),
    }
    del ra_tr, P
    gc.collect()

    rows = []
    base_summary = {}

    for sk in ("1to2", "2to3", "3to4", "4to5"):
        df = bundles_tr[sk].copy()
        df = df[df["buy_date"] <= "2024-12-31"].copy().reset_index(drop=True)
        dates = df["buy_date"].astype(str).str[:10].to_numpy()
        ret_col = "o2t1c_030" if sk == "2to3" else "net_ret_030"
        rets = df[ret_col].to_numpy(float)
        cold_m = df["mkt_cold"].to_numpy(bool)

        m_is = dates <= "2023-12-31"
        m_v24 = (dates >= "2024-01-01") & (dates <= "2024-12-31")
        m_v24_ex = m_v24 & (~((dates >= EX924_LO) & (dates <= EX924_HI)))

        if sk == "1to2":
            _, _, orig_sl = te.eval_variant_mask_and_slot(df, sk, df["rec_orig_score"].to_numpy(float), 0.0, is_orig_1to2_gate=True)
        elif sk == "2to3":
            pm0 = df["gate_ok"].to_numpy(bool) & df["mask_m2"].to_numpy(bool) & (df["score_v25"].to_numpy(float) >= 90.0)
            _, _, orig_sl = te.eval_variant_mask_and_slot(df, sk, df["score_v25"].to_numpy(float), 90.0, pass_mask_override=pm0)
        else:
            thr0 = te.STRAT_META[sk]["thr_orig"]
            _, _, orig_sl = te.eval_variant_mask_and_slot(df, sk, df["score_v25"].to_numpy(float), thr0)

        n_is0, m_is0, ew_is0 = _slice_eval(orig_sl, "2021-01-01", "2023-12-31", False)
        n_v240, m_v240, ew_v240 = _slice_eval(orig_sl, "2024-01-01", "2024-12-31", False)
        n_ex0, m_ex0, ew_ex0 = _slice_eval(orig_sl, "2024-01-01", "2024-12-31", True)
        base_summary[sk] = {
            "IS_21_23": {"n": n_is0, "slot_mean_pct": round(m_is0, 2), "ew_pct": round(ew_is0, 2)},
            "VAL_2024": {"n": n_v240, "slot_mean_pct": round(m_v240, 2), "ew_pct": round(ew_v240, 2)},
            "VAL_EX924": {"n": n_ex0, "slot_mean_pct": round(m_ex0, 2), "ew_pct": round(ew_ex0, 2)},
        }

        for fid, col, kind, wdesc, lcn in tl.ALL_CATALOGS[sk]:
            vals = df[col].to_numpy(float)
            sp_is = tl.compute_marginal_spread_slice(dates[m_is], vals[m_is], rets[m_is], kind)
            sp_24 = tl.compute_marginal_spread_slice(dates[m_v24], vals[m_v24], rets[m_v24], kind)
            sp_ex = tl.compute_marginal_spread_slice(dates[m_v24_ex], vals[m_v24_ex], rets[m_v24_ex], kind)
            sp_cold = tl.compute_marginal_spread_slice(dates[(m_is | m_v24_ex) & cold_m], vals[(m_is | m_v24_ex) & cold_m], rets[(m_is | m_v24_ex) & cold_m], kind)
            sp_warm = tl.compute_marginal_spread_slice(dates[(m_is | m_v24_ex) & (~cold_m)], vals[(m_is | m_v24_ex) & (~cold_m)], rets[(m_is | m_v24_ex) & (~cold_m)], kind)

            if sk == "1to2":
                sc_l = df["rec_orig_score"].to_numpy(float) - vals
                sp_a = -vals if col in ta.PRIOR_COLS_12 else None
                _, _, sl_l = te.eval_variant_mask_and_slot(df, sk, sc_l, 0.0, is_orig_1to2_gate=True, sp_adj_1to2=sp_a)
            elif sk == "2to3":
                sc_l = df["score_v25"].to_numpy(float) - vals
                pm_l = df["gate_ok"].to_numpy(bool) & df["mask_m2"].to_numpy(bool) & (sc_l >= 90.0)
                _, _, sl_l = te.eval_variant_mask_and_slot(df, sk, sc_l, 90.0, pass_mask_override=pm_l)
            else:
                sc_l = df["score_v25"].to_numpy(float) - vals
                _, _, sl_l = te.eval_variant_mask_and_slot(df, sk, sc_l, te.STRAT_META[sk]["thr_orig"])

            _, m_isl, ew_isl = _slice_eval(sl_l, "2021-01-01", "2023-12-31", False)
            _, m_24l, ew_24l = _slice_eval(sl_l, "2024-01-01", "2024-12-31", False)
            _, m_exl, ew_exl = _slice_eval(sl_l, "2024-01-01", "2024-12-31", True)

            fam, role = ATOM_CLUSTER_MAP.get(fid, ("OTHER", "UNCLASSIFIED"))
            rows.append({
                "strategy": sk,
                "factor_id": fid,
                "col": col,
                "kind": kind,
                "weight": wdesc,
                "label_cn": lcn,
                "atom_family": fam,
                "atom_role": role,
                "is21_23_ew_sp": sp_is["ew_sp"],
                "val24_ew_sp": sp_24["ew_sp"],
                "val24_ex924_ew_sp": sp_ex["ew_sp"],
                "cold_ew_sp": sp_cold["ew_sp"],
                "warm_ew_sp": sp_warm["ew_sp"],
                "loo_d_is21_23_slot_pp": round(m_isl - m_is0, 2),
                "loo_d_val24_slot_pp": round(m_24l - m_v240, 2),
                "loo_d_val24_ex924_slot_pp": round(m_exl - m_ex0, 2),
                "loo_d_is21_23_ew_pp": round(ew_isl - ew_is0, 2),
                "loo_d_val24_ex924_ew_pp": round(ew_exl - ew_ex0, 2),
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "step1_ablation_103rules.csv", index=False)

    # Summarize clusters
    clust = (
        df_out.groupby(["atom_family", "atom_role"], as_index=False)
        .agg(
            n_rules=("factor_id", "count"),
            strats=("strategy", lambda s: ",".join(sorted(set(s)))),
            med_is_ew_sp=("is21_23_ew_sp", "median"),
            med_ex924_ew_sp=("val24_ex924_ew_sp", "median"),
            min_loo_ex924_pp=("loo_d_val24_ex924_slot_pp", "min"),
        )
    )
    summary_obj = {
        "baseline_trunc2024": base_summary,
        "n_rules_audited": int(len(df_out)),
        "atom_role_counts": df_out["atom_role"].value_counts().to_dict(),
        "clusters": clust.to_dict(orient="records"),
    }
    (OUT_DIR / "step1_atom_clusters.json").write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Step 1 Base Summary (IS <= 2023-12-31 vs VAL_2024 vs VAL_EX924) ===")
    print(json.dumps(base_summary, indent=2))
    print("\n=== Step 1 Atom Role Counts ===", summary_obj["atom_role_counts"])
    print("\n=== Top Load-Bearing Walls & Cross-Regime Guardrails (hurt IS or VAL_EX924 on LOO) ===")
    sub_w = df_out[
        (df_out["atom_role"].isin(["LOAD_BEARING_WALL", "REGIME_GUARDRAIL"]))
        | (df_out["loo_d_is21_23_slot_pp"] <= -1.0)
        | (df_out["loo_d_val24_ex924_slot_pp"] <= -1.0)
    ]
    print(sub_w[["strategy", "factor_id", "atom_role", "is21_23_ew_sp", "val24_ex924_ew_sp", "cold_ew_sp", "warm_ew_sp", "loo_d_is21_23_slot_pp", "loo_d_val24_ex924_slot_pp", "label_cn"]].to_string(index=False))
    print(f"\n[Step 1 DONE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Task 4A: L4.5 (S3_C2_Rot) + ZSXQ Fine Enhancements — IS-Refined & Blind OOS Unbox."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parent
L45_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l45_unified_synthesis_20261204")
for _p in (str(WORK_DIR), str(L45_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fusion_common as fc  # noqa: E402
import step1_bull_sector_early_catch as s1  # noqa: E402
from l45_common import build_l45_bundle, slice_d15_metrics  # noqa: E402
from l45_schemes import apply_l45_scheme  # noqa: E402
from l45_queue_ops import build_l45_queue, build_paired_inputs_l45, build_row_maps  # noqa: E402
from l43_sim_engine import eval_single_signal_l43, run_l43_sim  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def attach_zsxq_to_l45_bundle(b: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Attach strictly causal (<= cutoff) ZSXQ stock & theme signals aligned to b['df']."""
    df = b["df"]
    st_z = pd.read_parquet(
        fc.FS_DIR / "zsxq_stock_pit_features.parquet",
        columns=[
            "trade_date", "code6", "eod_avail_flag", "eod_focused_indep_cnt",
            "eod_price_hike_first_surge", "eod_minutes_z60", "eod_broker_z60",
            "eod_order_cat_z60", "risk_alert_5d_cnt",
        ],
        filters=[("trade_date", ">=", "2025-02-13"), ("trade_date", "<=", cutoff)],
    )
    st_z = st_z[st_z["eod_avail_flag"] == 1].reset_index(drop=True)
    key_st = {(str(r.trade_date), str(r.code6)): r for r in st_z.itertuples(index=False)}

    th_sm = s1.compute_sector_state_machine(fc.load_theme_panel(cutoff))
    th_sm["is_solid"] = (
        (th_sm["Z_Q1_Resonance"] == 1)
        | (
            (th_sm["eod_all_z60"] >= 0.8) & (th_sm["eod_indep_cnt"] >= 4)
            & ((th_sm["eod_price_hike_z60"] >= 0.8) | (th_sm["eod_order_cat_z60"] >= 0.8) | (th_sm["eod_digit_ratio"] >= 0.78))
            & (th_sm["t2_score_money"] >= 45.0)
            & ((th_sm["t2_amt_share_2d_chg"] > 0) | (th_sm["t2_rel_spread_2d"] >= 0.12))
        )
    ) & (th_sm["Z_Q3_FakeNoise"] == 0) & (th_sm["Z_Q4_SpiralBreak"] == 0)
    th_sm["is_zq3"] = th_sm["Z_Q3_FakeNoise"] == 1

    sw_lut = {
        (str(r.trade_date), str(r.theme_id)): (int(r.is_solid), int(r.is_zq3), float(r.sm_early_score))
        for r in th_sm[th_sm["theme_layer"] == "SW2"].itertuples(index=False)
    }
    npz = np.load(
        fc.SIM / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache/stock_theme_pit_20261202.npz",
        allow_pickle=True,
    )
    sub_names_44 = [str(x) for x in npz["sub_names"]]
    npz.close()
    sb_lut = {
        (str(r.trade_date), str(r.theme_name)): (int(r.is_solid), int(r.is_zq3), float(r.sm_early_score))
        for r in th_sm[th_sm["theme_layer"] == "SUB_THEME"].itertuples(index=False)
    }

    # Load Agent 1's strictly PIT zsxq_v2_event_state_pit (Stage 2/3 vs Stage 5 break + super-mainline fatigue exemption)
    v2_df = pd.read_parquet(
        fc.FS_DIR / "zsxq_v2_event_state_pit.parquet",
        columns=[
            "trade_date", "theme_layer", "theme_id", "theme_name", "eod_avail_flag",
            "lifecycle_state", "F4_21_is_state5_break", "F2_03_resp_confirm_5d_sum",
        ],
        filters=[("trade_date", ">=", "2025-02-13"), ("trade_date", "<=", cutoff)],
    )
    v2_df = v2_df[v2_df["eod_avail_flag"] == 1]
    t2_sp = th_sm[["trade_date", "theme_layer", "theme_id", "t2_rel_spread_2d"]].copy()
    v2_df = v2_df.merge(t2_sp, on=["trade_date", "theme_layer", "theme_id"], how="left")
    v2_df["v2_st23"] = v2_df["lifecycle_state"].isin(["2_首波扎实爆发", "3_多波强主线中继"]).astype(int)
    v2_df["v2_st5"] = (v2_df["F4_21_is_state5_break"].fillna(0) == 1).astype(int)
    # Normal theme day 4-30 fatigue (4_信息疲劳拥挤) EXCEPT super-mainlines with 5d money confirmation & positive rel spread
    is_super_exempt = (v2_df["F2_03_resp_confirm_5d_sum"].fillna(0) >= 2) & (v2_df["t2_rel_spread_2d"].fillna(0) > 0) & (v2_df["v2_st5"] == 0)
    v2_df["v2_norm_fatigue"] = ((v2_df["lifecycle_state"] == "4_信息疲劳拥挤") & (~is_super_exempt)).astype(int)

    v2_sw_lut = {
        (str(r.trade_date), str(r.theme_id)): (int(r.v2_st23), int(r.v2_st5), int(r.v2_norm_fatigue))
        for r in v2_df[v2_df["theme_layer"] == "SW2"].itertuples(index=False)
    }
    v2_sb_lut = {
        (str(r.trade_date), str(r.theme_name)): (int(r.v2_st23), int(r.v2_st5), int(r.v2_norm_fatigue))
        for r in v2_df[v2_df["theme_layer"] == "SUB_THEME"].itertuples(index=False)
    }

    M = len(df)
    dates_df = df["date"].astype(str).to_numpy()
    codes_df = df["code6"].astype(str).str.zfill(6).to_numpy()
    sw2_names = b["ctx43"]["sw2_list"]
    has_sub, b_idx, sw_k, has_sw2 = b["proj"]["has_sub"], b["proj"]["b_idx"], b["proj"]["sw_k"], b["proj"]["has_sw2"]

    z_risk5 = np.zeros(M, dtype=np.int32)
    z_cat_hi = np.zeros(M, dtype=bool)
    z_th_solid = np.zeros(M, dtype=bool)
    z_th_q3 = np.zeros(M, dtype=bool)
    z_th_sm = np.full(M, 0.5, dtype=np.float32)
    z_v2_st23 = np.zeros(M, dtype=bool)
    z_v2_st5 = np.zeros(M, dtype=bool)
    z_v2_fatigue = np.zeros(M, dtype=bool)

    for i in range(M):
        d_s = dates_df[i]
        if d_s < "2025-02-13" or d_s > cutoff:
            continue
        r = key_st.get((d_s, codes_df[i]))
        if r is not None:
            z_risk5[i] = int(r.risk_alert_5d_cnt)
            z_cat_hi[i] = (
                (r.eod_price_hike_first_surge == 1)
                or ((r.eod_minutes_z60 >= 1.5) and (r.eod_broker_z60 >= 1.5))
            ) and (r.eod_focused_indep_cnt >= 1)
        sw_nm = str(sw2_names[sw_k[i]]) if has_sw2[i] else ""
        sb_nm = sub_names_44[b_idx[i]] if has_sub[i] else ""
        sw_v = sw_lut.get((d_s, sw_nm)) if has_sw2[i] else None
        sb_v = sb_lut.get((d_s, sb_nm)) if has_sub[i] else None
        sol = bool((sw_v and sw_v[0]) or (sb_v and sb_v[0]))
        q3 = bool((sb_r := sb_v) and sb_r[1] or ((not has_sub[i]) and sw_v and sw_v[1]))
        z_th_solid[i] = sol
        z_th_q3[i] = q3 and (not sol)
        z_th_sm[i] = max(sw_v[2] if sw_v else 0.5, sb_v[2] if sb_v else 0.5)

        v2w = v2_sw_lut.get((d_s, sw_nm)) if has_sw2[i] else None
        v2b = v2_sb_lut.get((d_s, sb_nm)) if has_sub[i] else None
        z_v2_st23[i] = bool((v2w and v2w[0]) or (v2b and v2b[0]))
        z_v2_st5[i] = bool((v2b and v2b[1]) or ((not has_sub[i]) and v2w and v2w[1]))
        z_v2_fatigue[i] = bool((v2b and v2b[2]) or ((not has_sub[i]) and v2w and v2w[2])) and (not z_v2_st23[i])

    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj_df = df["j"].to_numpy(np.int32)
    q3_set = {(int(sig_ti[i]), int(jj_df[i])) for i in np.flatnonzero(z_th_q3)}
    return {
        "z_risk5": z_risk5, "z_cat_hi": z_cat_hi,
        "z_th_solid": z_th_solid, "z_th_q3": z_th_q3,
        "z_th_sm": z_th_sm, "q3_set": q3_set,
        "z_v2_st23": z_v2_st23, "z_v2_st5": z_v2_st5, "z_v2_fatigue": z_v2_fatigue,
    }


def apply_q3_close_tie_swap(
    qd_in: dict[int, list[dict[str, Any]]], q3_set: set[tuple[int, int]], gap_max: float = 5.0,
) -> dict[int, list[dict[str, Any]]]:
    """Swap Non-POL top candidate out of Z_Q3_FakeNoise if same-tier clean candidate is within gap_max."""
    out: dict[int, list[dict[str, Any]]] = {}
    for et, cands in qd_in.items():
        lst = list(cands)
        if len(lst) >= 2:
            c0 = lst[0]
            if str(c0["branch"]) != "POL" and (int(c0["sig_t"]), int(c0["m"])) in q3_set:
                for j in range(1, len(lst)):
                    cj = lst[j]
                    if (
                        int(cj["tier"]) == int(c0["tier"])
                        and float(c0["score"]) - float(cj["score"]) <= gap_max
                        and (int(cj["sig_t"]), int(cj["m"])) not in q3_set
                    ):
                        lst[0], lst[j] = lst[j], lst[0]
                        break
        out[et] = lst
    return out


def eval_paired_slice(
    b: dict[str, Any], sp_exit: dict[str, Any],
    sc_base: np.ndarray, qd_base: dict[int, list[dict[str, Any]]],
    sc_new: np.ndarray, qd_new: dict[int, list[dict[str, Any]]],
    lo: str, hi: str,
) -> dict[str, Any]:
    """Compute paired diff over [lo, hi] for DAILY_TOP1 and ALL_SIGNALS."""
    pi = build_paired_inputs_l45(b, sc_base, qd_base, sc_new, qd_new, 95.0, -2.0, 4.5)
    out = {}
    for tag, d_key, e_o, j_o, h_o, e_n, j_n, h_n in [
        ("top1", "ds_1", "ent_1o", "jj_1o", "hd_1o", "ent_1n", "jj_1n", "hd_1n"),
        ("all", "ds_a", "ent_ao", "jj_ao", "hd_ao", "ent_an", "jj_an", "hd_an"),
    ]:
        md = (pi[d_key] >= lo) & (pi[d_key] <= hi)
        if not md.any():
            out[tag] = {"n": 0, "n_chg": 0, "better": 0, "worse": 0, "chg_wr_pct": 0.0, "d_mean_pp": 0.0, "d_ex1_pp": 0.0}
            continue
        ro, _, _ = eval_single_signal_l43(b["px"], b["ma5"], b["ctx43"], b["max_sc"], pi[e_o][md], pi[j_o][md], pi[h_o][md], sp_exit)
        rn, _, _ = eval_single_signal_l43(b["px"], b["ma5"], b["ctx43"], b["max_sc"], pi[e_n][md], pi[j_n][md], pi[h_n][md], sp_exit)
        ok = np.isfinite(ro) & np.isfinite(rn)
        diff = rn[ok] - ro[ok]
        chg = np.abs(diff) > 1e-6
        n_chg = int(chg.sum())
        better = int((diff[chg] > 0).sum()) if n_chg else 0
        worse = int((diff[chg] < 0).sum()) if n_chg else 0
        ex1 = float(np.mean(np.sort(diff)[:-1])) if len(diff) > 1 else float(np.mean(diff))
        out[tag] = {
            "n": int(ok.sum()), "n_chg": n_chg, "better": better, "worse": worse,
            "chg_wr_pct": round(better / max(n_chg, 1) * 100.0, 1),
            "d_mean_pp": round(float(np.mean(diff) * 100.0), 3),
            "d_ex1_pp": round(ex1 * 100.0, 3),
        }
    return out


def build_frozen_l45_variants(
    b: dict[str, Any], sc_s3: np.ndarray, tier_s3: np.ndarray, zf: dict[str, Any],
) -> list[tuple[str, np.ndarray, np.ndarray, bool]]:
    """Build IS-frozen single modules, V1 naive, V2 refined, V3 minimal & LOO ablations."""
    is_nonpol = b["br0"] != "POL"
    rk5 = zf["z_risk5"] >= 1
    sol = zf["z_th_solid"]
    q3 = zf["z_th_q3"]
    cat = zf["z_cat_hi"]
    sm = zf["z_th_sm"]

    def _nudge(sc_in: np.ndarray, delta: np.ndarray) -> np.ndarray:
        return np.where(sc_in >= 95.0, np.maximum(sc_in + delta, 95.01), sc_in)

    sc_rk_all = np.where(rk5, -1e9, sc_s3)
    sc_rk_np = np.where(rk5 & is_nonpol, -1e9, sc_s3)
    sc_sm = _nudge(sc_s3, np.where(is_nonpol, 6.0 * (sm - 0.5), 0.0))
    sc_q3_np = _nudge(sc_s3, np.where(is_nonpol, -2.5 * q3, 0.0))
    sc_cat_np = _nudge(sc_s3, np.where(is_nonpol, 2.0 * cat, 0.0))

    # V1 Naive (broken round 1: unconditional solid tier + unguarded cat)
    sc_v1 = _nudge(sc_rk_all, 2.0 * cat - 3.0 * q3)
    tier_v1 = tier_s3 * 2 + sol.astype(np.int32)

    # V2 Refined (round 2): RiskShield_All + NonPOL SM(6.0) + NonPOL AntiQ3 + NonPOL CatBoost(2.0)
    sc_v2 = _nudge(sc_rk_all, np.where(is_nonpol, 6.0 * (sm - 0.5) - 2.5 * q3 + 2.0 * cat, 0.0))
    # V3 Minimal: RiskShield_All + NonPOL SM(6.0)
    sc_v3 = _nudge(sc_rk_all, np.where(is_nonpol, 6.0 * (sm - 0.5), 0.0))

    # Leave-one-out ablations of V2
    sc_v2_no_rk = _nudge(sc_s3, np.where(is_nonpol, 6.0 * (sm - 0.5) - 2.5 * q3 + 2.0 * cat, 0.0))
    sc_v2_no_sm = _nudge(sc_rk_all, np.where(is_nonpol, -2.5 * q3 + 2.0 * cat, 0.0))
    sc_v2_no_q3 = _nudge(sc_rk_all, np.where(is_nonpol, 6.0 * (sm - 0.5) + 2.0 * cat, 0.0))
    sc_v2_no_cat = _nudge(sc_rk_all, np.where(is_nonpol, 6.0 * (sm - 0.5) - 2.5 * q3, 0.0))

    # V2 lifecycle (Stage 2/3 boost, avoid Stage 5 break, normal fatigue penalized while super-mainline exempt)
    v2_st23 = zf["z_v2_st23"]
    v2_st5 = zf["z_v2_st5"]
    v2_fat = zf["z_v2_fatigue"]
    sc_m5_v2 = _nudge(sc_s3, np.where(is_nonpol, 2.0 * v2_st23 - 3.0 * v2_st5 - 1.5 * v2_fat, 0.0))
    sc_v4_v2 = _nudge(sc_rk_all, np.where(is_nonpol, 6.0 * (sm - 0.5) - 2.5 * q3 + 2.0 * cat + 2.0 * v2_st23 - 3.0 * v2_st5 - 1.5 * v2_fat, 0.0))

    return [
        ("L45_Base", sc_s3, tier_s3, False),
        ("M1_RiskShield_All", sc_rk_all, tier_s3, False),
        ("M1b_RiskShield_NonPOL", sc_rk_np, tier_s3, False),
        ("M2_SolidSM_Nudge6_NP", sc_sm, tier_s3, False),
        ("M3_AntiQ3_NonPOL", sc_q3_np, tier_s3, True),
        ("M4_CatBoost2_NonPOL", sc_cat_np, tier_s3, False),
        ("M5_V2_State23_NoSt5_NP", sc_m5_v2, tier_s3, False),
        ("V1_Naive_All_Broken", sc_v1, tier_v1, False),
        ("V2_Fusion_Refined", sc_v2, tier_s3, True),
        ("V3_Fusion_Minimal", sc_v3, tier_s3, False),
        ("V4_L45_V2State_FatigueExempt", sc_v4_v2, tier_s3, True),
        ("LOO_V2_minus_Risk", sc_v2_no_rk, tier_s3, True),
        ("LOO_V2_minus_SM", sc_v2_no_sm, tier_s3, True),
        ("LOO_V2_minus_Q3", sc_v2_no_q3, tier_s3, False),
        ("LOO_V2_minus_Cat", sc_v2_no_cat, tier_s3, True),
    ]


def run_step4a(cutoff: str = "2026-12-02", save_outputs: bool = True) -> dict[str, Any]:
    t0 = time.time()
    end_sim = "2026-02-28" if cutoff <= "2026-02-28" else "2026-12-02"
    frozen = json.loads((L45_DIR / "_cache/l45_frozen_specs.json").read_text())
    sp_s3 = frozen["specs"]["S3_C2_Rot"]

    b = build_l45_bundle("2026-12-02", "full")
    sc_s3, tier_s3, tk_s3 = apply_l45_scheme(b, sp_s3)
    rmaps = build_row_maps(b, b["sc0"] >= 90.0)
    zf = attach_zsxq_to_l45_bundle(b, cutoff)

    qd_base = build_l45_queue(b, sc_s3, tier_s3, tk_s3, sp_s3, rmaps, end_sim)
    variants = build_frozen_l45_variants(b, sc_s3, tier_s3, zf)

    rows = []
    trades_by_vid: dict[str, pd.DataFrame] = {}
    daily_base_df = None

    for vid, sc_v, tier_v, q3_sw in variants:
        qd = build_l45_queue(b, sc_v, tier_v, tk_s3, sp_s3, rmaps, end_sim)
        if q3_sw:
            qd = apply_q3_close_tie_swap(qd, zf["q3_set"], 5.0)
        r_full = run_l43_sim(b["px"], qd, b["ma5"], b["ctx43"], b["max_sc"], fc.IS_LO, end_sim, 30.0, 95.0, sp_s3["exit"], True, -2.0, 4.5)
        r_is = run_l43_sim(b["px"], qd, b["ma5"], b["ctx43"], b["max_sc"], fc.IS_LO, fc.IS_HI, 30.0, 95.0, sp_s3["exit"], True, -2.0, 4.5)
        m_full = slice_d15_metrics(r_full, fc.IS_LO, end_sim, True)
        m_is = slice_d15_metrics(r_is, fc.IS_LO, fc.IS_HI, True)
        pd_is = eval_paired_slice(b, sp_s3["exit"], sc_s3, qd_base, sc_v, qd, fc.IS_LO, fc.IS_HI)

        if vid == "L45_Base":
            daily_base_df = pd.DataFrame({
                "trade_date": [str(x) for x in r_full["dates"]],
                "l45_daily_ret": r_full["daily_ret"],
                "l45_held": r_full["held_frac"],
            })

        trades_by_vid[vid] = r_full["trades"]
        row_d: dict[str, Any] = {
            "vid": vid,
            "is_mult": m_is["mult"], "is_n": m_is["n"], "is_mdd_pct": m_is["mdd_pct"],
            "is_wr_pct": m_is["wr_pct"], "is_c300_exc_pct": m_is["csi300_excess_pct"],
            "is_t1_chg": pd_is["top1"]["n_chg"], "is_t1_win": pd_is["top1"]["better"],
            "is_t1_d_pp": pd_is["top1"]["d_mean_pp"],
        }
        if end_sim > fc.IS_HI:
            r_oos = run_l43_sim(b["px"], qd, b["ma5"], b["ctx43"], b["max_sc"], "2026-03-01", end_sim, 30.0, 95.0, sp_s3["exit"], True, -2.0, 4.5)
            m_oos = slice_d15_metrics(r_oos, "2026-03-01", end_sim, True)
            pd_oos = eval_paired_slice(b, sp_s3["exit"], sc_s3, qd_base, sc_v, qd, "2026-03-01", end_sim)
            row_d.update({
                "oos_mult": m_oos["mult"], "oos_n": m_oos["n"], "oos_mdd_pct": m_oos["mdd_pct"],
                "oos_calmar": m_oos["calmar"], "oos_wr_pct": m_oos["wr_pct"],
                "oos_pnl_ratio": m_oos["pnl_ratio"], "oos_c300_exc_pct": m_oos["csi300_excess_pct"],
                "oos_t1_n": pd_oos["top1"]["n"], "oos_t1_chg": pd_oos["top1"]["n_chg"],
                "oos_t1_win": pd_oos["top1"]["better"], "oos_t1_d_pp": pd_oos["top1"]["d_mean_pp"],
                "oos_t1_ex1_pp": pd_oos["top1"]["d_ex1_pp"],
                "oos_all_chg": pd_oos["all"]["n_chg"], "oos_all_d_pp": pd_oos["all"]["d_mean_pp"],
                "full_mult": m_full["mult"], "full_n": m_full["n"], "full_mdd_pct": m_full["mdd_pct"],
                "full_calmar": m_full["calmar"], "full_c300_exc_pct": m_full["csi300_excess_pct"],
            })
        rows.append(row_d)

    df_show = pd.DataFrame(rows)
    if save_outputs:
        df_show.to_csv(WORK_DIR / "l45_fusion_showdown.csv", index=False)
        if daily_base_df is not None:
            tag = cutoff.replace("-", "")
            daily_base_df.to_parquet(fc.CACHE_DIR / f"l45_base_daily_{tag}.parquet", index=False)
        # Save trade diffs vs L45_Base
        base_tr = trades_by_vid["L45_Base"]
        diff_rows = []
        for vid in ("M1_RiskShield_All", "V1_Naive_All_Broken", "V2_Fusion_Refined", "V3_Fusion_Minimal"):
            tr = trades_by_vid[vid]
            b_m = {str(r.entry_date): r for r in base_tr.itertuples(index=False)}
            n_m = {str(r.entry_date): r for r in tr.itertuples(index=False)}
            for dt in sorted(set(b_m) | set(n_m)):
                rb, rn = b_m.get(dt), n_m.get(dt)
                if rb is not None and rn is not None and str(rb.code) == str(rn.code) and abs(float(rb.ret_pct) - float(rn.ret_pct)) < 1e-6:
                    continue
                diff_rows.append({
                    "vid": vid, "entry_date": dt,
                    "base_code": str(rb.code) if rb else "", "base_name": str(rb.name) if rb else "",
                    "base_ret_pct": float(rb.ret_pct) if rb else np.nan,
                    "new_code": str(rn.code) if rn else "", "new_name": str(rn.name) if rn else "",
                    "new_ret_pct": float(rn.ret_pct) if rn else np.nan,
                })
        pd.DataFrame(diff_rows).to_csv(fc.CACHE_DIR / "l45_fusion_trade_diffs.csv", index=False)

    return {"showdown_df": df_show, "trades_by_vid": trades_by_vid, "elapsed": round(time.time() - t0, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-12-02")
    args = ap.parse_args()
    res = run_step4a(args.cutoff, save_outputs=True)
    df = res["showdown_df"]
    print(f"=== TASK 4A L4.5 + ZSXQ SHOWDOWN ({res['elapsed']}s) ===")
    print(df.to_string(index=False))
    tdiff = pd.read_csv(fc.CACHE_DIR / "l45_fusion_trade_diffs.csv")
    if not tdiff.empty:
        print("\n=== TRADE DIFFS VS L45_BASE ===")
        print(tdiff.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

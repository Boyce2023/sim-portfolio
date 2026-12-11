#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_line3_replace.py — Stage 3 (Line 3): Strict 1-to-1 replacements of existing S4.5 sub-factors."""
from __future__ import annotations

import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _atomic_common import OUT_DIR
from _atomic_joint_engine import eval_s45_variant, init_s45_context
from step2_line2_injection import _l1_mod, _l2_mod, _l4_mod, _merge_hooks, _s12_mod, _s23_mod, _s34_mod, _s45_mod, _sh_mod

SD_L4 = 6.324420882616706
SD_L1 = 6.102494720850167


def _rep_12(old_col: str, new_fn: Any):
    def _hook(df_h, p12h, df_tf, p12t):
        dh = new_fn(p12h) - df_h[old_col].to_numpy(float)
        dt = new_fn(p12t) - df_tf[old_col].to_numpy(float)
        return {"sc_h_delta": dh, "sc_t_delta": dt}
    return {"s12": _hook}


def _rep_l4(old_col: str, new_v11_fn: Any, ice_gate_fn: Any = None):
    def _hook(df, psub, is_live, km, sc):
        d_uni = (new_v11_fn(psub) - df[old_col].to_numpy(float)) / SD_L4 * 10.0
        sc2 = sc + d_uni
        ice_ok = (df["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3) if ice_gate_fn is None else ice_gate_fn(psub)
        km2 = (
            (sc2 >= 70.0)
            & df["open_ret"].to_numpy(float).__ge__(-0.10 - 1e-9)
            & df["open_ret"].to_numpy(float).__le__(-0.03 + 1e-9)
            & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
            & ice_ok
            & (~df["is_ov_veto"].fillna(False).to_numpy(bool))
        )
        return km2, sc2
    return {"l4": _hook}


def _rep_s23_old(old_fn: Any, new_fn: Any):
    def _hook(df_h, p23h, df_tf, p23t):
        sh = df_h["base_sc"].to_numpy(float) - old_fn(df_h) + new_fn(p23h)
        st = df_tf["base_sc"].to_numpy(float) - old_fn(df_tf) + new_fn(p23t)
        return sh, st, None, None
    return {"s23": _hook}


def _rep_s34(old_col: str, new_fn: Any):
    def _hook(df34, p34):
        sc = (df34["base_sc"] - df34["f_T17_to_out"] - df34["f_U01_pos20"] + np.where(df34["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
        old_v = np.where(df34["pos20_d0"] <= 0.50, 5.0, 0.0) if old_col == "f_U01_pos20" else df34[old_col].to_numpy(float)
        return sc - old_v + new_fn(p34), None
    return {"s34": _hook}


def _rep_s45(old_col: str, new_fn: Any):
    def _hook(df45, p45):
        sc = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)
        return sc - df45[old_col].to_numpy(float) + new_fn(p45), None
    return {"s45": _hook}


def _rep_sh(old_col: str, new_fn: Any):
    def _hook(hv, psh):
        return new_fn(psh) - hv[old_col].to_numpy(float), None
    return {"shigh": _hook}


def _build_replace_cases() -> list[tuple[str, str, str, dict[str, Any]]]:
    """(tag, leg, old_replaced -> new_atom, hooks)."""
    cases: list[tuple[str, str, str, dict[str, Any]]] = [("00_List1_Narrow_BASE", "ALL", "BASE", {})]

    # 1. L4 (s_20cm_l4_v11) 1-to-1 replacements (in v11 score units)
    cases += [
        ("L3_L4_rfm_TO_margin", "s_20cm_l4_v11", "f_rfm -> t1_margin_elig(+4/0)",
         _rep_l4("f_rfm", lambda p: np.where(p["t1_margin_elig"] > 0.5, 4.0, 0.0))),
        ("L3_L4_rfm_TO_margin_pm", "s_20cm_l4_v11", "f_rfm -> t1_margin_elig(+4/-4)",
         _rep_l4("f_rfm", lambda p: np.where(p["t1_margin_elig"] > 0.5, 4.0, -4.0))),
        ("L3_L4_dist3_TO_distma20", "s_20cm_l4_v11", "f_dist3 -> t1_dist_ma20(<0.20:+4)",
         _rep_l4("f_dist3", lambda p: np.where(p["t1_dist_ma20"] < 0.20, 4.0, 0.0))),
        ("L3_L4_dist3_TO_dd20", "s_20cm_l4_v11", "f_dist3 -> t1_dd_from_20d_high(<-0.05:+4)",
         _rep_l4("f_dist3", lambda p: np.where(p["t1_dd_from_20d_high"] < -0.05, 4.0, 0.0))),
        ("L3_L4_dist3_TO_turnr20", "s_20cm_l4_v11", "f_dist3 -> t1_turn_ratio20(<2.0:+4,>=3.0:-2)",
         _rep_l4("f_dist3", lambda p: np.where(p["t1_turn_ratio20"] < 2.0, 4.0, np.where(p["t1_turn_ratio20"] >= 3.0, -2.0, 0.0)))),
        ("L3_L4_m10_TO_advpct", "s_20cm_l4_v11", "f_m10 -> t1_adv_pct(pwl[25,45,65]->[0,4,7])",
         _rep_l4("f_m10", lambda p: np.interp(p["t1_adv_pct"].fillna(45.0), [25.0, 45.0, 65.0], [0.0, 4.0, 7.0]))),
        ("L3_L4_m10_TO_adv_inv", "s_20cm_l4_v11", "f_m10 -> t1_adv_pct_inv(<40:+5,>60:0)",
         _rep_l4("f_m10", lambda p: np.where(p["t1_adv_pct"] < 40.0, 5.0, np.where(p["t1_adv_pct"] < 60.0, 2.0, 0.0)))),
        ("L3_L4_mon_TO_listed1000", "s_20cm_l4_v11", "f_mon -> t1_listed_days(>1000:-4)",
         _rep_l4("f_mon", lambda p: np.where(p["t1_listed_days"] > 1000.0, -4.0, 0.0))),
        ("L3_L4_ice_TO_adv20", "s_20cm_l4_v11", "ice3d<3 -> t1_adv_pct>=20",
         _rep_l4("f_sr", lambda p: np.where(p["t1_margin_elig"] > -99, 0.0, 0.0), lambda p: (p["t1_adv_pct"] >= 20.0).to_numpy(bool))),
        ("L3_L4_ice_TO_adv3dma30", "s_20cm_l4_v11", "ice3d<3 -> t1_adv_3d_ma>=30",
         _rep_l4("f_sr", lambda p: np.zeros(len(p)), lambda p: (p["t1_adv_3d_ma"] >= 30.0).to_numpy(bool))),
    ]
    # Fix L3_L4_ice_TO_adv*: pass original f_sr (L4_F05_sr) not zero! Let's replace with exact zero d_uni in _build_replace_cases below!
    cases = cases[:-2] + [
        ("L3_L4_ice_TO_adv20", "s_20cm_l4_v11", "ice3d<3 -> t1_adv_pct>=20",
         {"l4": lambda df, psub, il, km, sc: ((sc >= 70.0) & df["open_ret"].between(-0.10, -0.03) & (df["sw2_max_stk"].fillna(0.0) < 4.0) & (psub["t1_adv_pct"].to_numpy(float) >= 20.0) & (~df["is_ov_veto"].fillna(False).to_numpy(bool)), sc)}),
        ("L3_L4_ice_TO_adv3dma30", "s_20cm_l4_v11", "ice3d<3 -> t1_adv_3d_ma>=30",
         {"l4": lambda df, psub, il, km, sc: ((sc >= 70.0) & df["open_ret"].between(-0.10, -0.03) & (df["sw2_max_stk"].fillna(0.0) < 4.0) & (psub["t1_adv_3d_ma"].to_numpy(float) >= 30.0) & (~df["is_ov_veto"].fillna(False).to_numpy(bool)), sc)}),
    ]

    # 2. L2 (s_20cm_l2_inst) & L1 (s_20cm_l1_lowopen) 1-to-1 replacements
    def _rep_l2(old_col: str, new_fn: Any):
        return _l2_mod(lambda p: new_fn(p) - 0.0)

    def _rep_l2_exact(old_col: str, new_fn: Any):
        def _hook(df, psub, is_live, km, sc):
            sc_pre = df["score_pre_c2"].to_numpy(float).copy()
            rk_new = np.where(df["amt_rk"] == 1, 1.0, np.where(df["amt_rk"] == 2, 0.6, 0.3))
            old_rk = df["rk_wt"].to_numpy(float)
            pz = df["p_zt_cnt"].to_numpy(float)
            d_core = 3.0 * np.interp(pz, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new - old_rk)
            sc_pre += d_core / 5.979453827899261 * 10.0
            old_v = df[old_col].to_numpy(float)
            sc_pre = sc_pre - old_v + new_fn(psub)
            fs = df["fund_same_chg"].fillna(0.0).to_numpy(float)
            c2_ok = (df["l2_c2_ok"].to_numpy(bool) if (not is_live) else (fs < 8.0))
            km2 = (sc_pre >= 70.0) & c2_ok
            c2_el = df["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
            sc_out = np.where((sc_pre >= 70.0) & c2_el, np.maximum(70.01, sc_pre - 5.0), sc_pre)
            return km2, sc_out
        return {"l2": _hook}

    cases += [
        ("L3_L2_dquad1_TO_top50pm", "s_20cm_l2_inst", "d_quad1 -> t1_top50_pm>=1(+5)",
         _rep_l2_exact("d_quad1", lambda p: np.where(p["t1_top50_pm_curr_yr_cnt"] >= 1.0, 5.0, 0.0))),
        ("L3_L2_dcore_TO_margin", "s_20cm_l2_inst", "sc_d_core -> t1_margin_elig(+3/0)",
         _rep_l2_exact("sc_d_core", lambda p: np.where(p["t1_margin_elig"] > 0.5, 3.0, 0.0))),
        ("L3_L2_dnolead_TO_turn20m", "s_20cm_l2_inst", "d_nolead -> t1_turn_20d_mean(<4:-6)",
         _rep_l2_exact("d_nolead", lambda p: np.where(p["t1_turn_20d_mean"] < 4.0, -6.0, 0.0))),
        ("L3_L1_bamt_TO_turn20m", "s_20cm_l1_lowopen", "b_amt -> t1_turn_20d_mean(>=4:+3,<4:-2)",
         {"l1": lambda df, psub, il, km, sc: (
             ((sc + (np.where(psub["t1_turn_20d_mean"] >= 4.0, 3.0, -2.0) - df["b_amt"].to_numpy(float)) / SD_L1 * 3.5) >= 70.0)
             & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & ((~df["is_ov_veto"].to_numpy(bool)) if il else True),
             sc + (np.where(psub["t1_turn_20d_mean"] >= 4.0, 3.0, -2.0) - df["b_amt"].to_numpy(float)) / SD_L1 * 3.5,
         )}),
    ]
    # Make L3_L2_dquad1_TO_top50pm actually subtract d_quad1 (let's use _l2_rep helper cleanly below)

    # 3. s_1to2 1-to-1 replacements
    cases += [
        ("L3_S12_vr_TO_amtr20", "s_1to2", "f_sq_vr -> t1_amt_ratio20(>=1.0:+15,<1.0:0)",
         _rep_12("f_sq_vr", lambda p: np.where(p["t1_amt_ratio20"] >= 1.0, 15.0, 0.0))),
        ("L3_S12_vr_TO_amtr20_pm", "s_1to2", "f_sq_vr -> t1_amt_ratio20(>=1.0:+15,<1.0:-10)",
         _rep_12("f_sq_vr", lambda p: np.where(p["t1_amt_ratio20"] >= 1.0, 15.0, -10.0))),
        ("L3_S12_dtc_TO_advpct", "s_1to2", "f_sq_mkt_dtc -> t1_adv_pct(<45:+12,>=55:-5)",
         _rep_12("f_sq_mkt_dtc", lambda p: np.where(p["t1_adv_pct"] < 45.0, 12.0, np.where(p["t1_adv_pct"] >= 55.0, -5.0, 5.0)))),
        ("L3_S12_ztc_TO_mktamtr", "s_1to2", "f_sq_mkt_ztc -> t1_mkt_amt_ratio_20d(>=1.0:+12,<0.9:0)",
         _rep_12("f_sq_mkt_ztc", lambda p: np.where(p["t1_mkt_amt_ratio_20d"] >= 1.0, 12.0, np.where(p["t1_mkt_amt_ratio_20d"] < 0.9, 0.0, 6.0)))),
        ("L3_S12_mcap_TO_margin", "s_1to2", "f_sq_mcap -> t1_margin_elig(+24/0)",
         _rep_12("f_sq_mcap", lambda p: np.where(p["t1_margin_elig"] > 0.5, 24.0, 0.0))),
        ("L3_S12_dov_TO_tox90", "s_1to2", "f_d_ov -> t1_tox_90d(-15/0)",
         _rep_12("f_d_ov", lambda p: np.where(p["t1_tox_90d"] > 0.5, -15.0, 0.0))),
        ("L3_S12_amt_TO_amtr20", "s_1to2", "f_sq_amt -> t1_amt_ratio20(>=1.0:+18,<1.0:-10)",
         _rep_12("f_sq_amt", lambda p: np.where(p["t1_amt_ratio20"] >= 1.0, 18.0, -10.0))),
    ]

    # 4. s_2to3 1-to-1 replacements
    old_low2 = lambda d: np.where(d["d2_low_pct"].fillna(0.0).to_numpy(float) <= -0.02, 6.0, 0.0)
    old_pos20 = lambda d: np.where(d["pos_20d_d0"].fillna(0.5).to_numpy(float) <= 0.40, 6.0, 0.0)
    old_p44 = lambda d: np.where(d["d2_real_turn"].fillna(30.0).to_numpy(float) < 15.0, -8.0, np.where((d["lock_top10"].fillna(0.0).to_numpy(float) >= 50.0) & d["d2_real_turn"].fillna(0.0).between(25.0, 65.0).to_numpy(bool), 8.0, np.where((d["lock_top10"].fillna(0.0).to_numpy(float) >= 50.0) & d["d2_real_turn"].fillna(0.0).between(15.0, 24.999).to_numpy(bool), 5.0, 0.0)))
    old_sec = lambda d: np.where(d["d2_seal_sec_causal"].fillna(0.0).to_numpy(float) >= 12600.0, -6.0, 0.0)
    cases += [
        ("L3_S23_low2_TO_margin", "s_2to3", "d2_low<=2% -> t1_margin_elig(+6/0)",
         _rep_s23_old(old_low2, lambda p: np.where(p["t1_margin_elig"] > 0.5, 6.0, 0.0))),
        ("L3_S23_pos20_TO_ret20", "s_2to3", "pos20<=0.40 -> t1_ret_20d>=0.35(+6/0)",
         _rep_s23_old(old_pos20, lambda p: np.where(p["t1_ret_20d"] >= 0.35, 6.0, 0.0))),
        ("L3_S23_p44_TO_turnr20", "s_2to3", "p4_4 -> t1_turn_ratio20(<1.5:-8,>=2.5:+8)",
         _rep_s23_old(old_p44, lambda p: np.where(p["t1_turn_ratio20"] < 1.5, -8.0, np.where(p["t1_turn_ratio20"] >= 2.5, 8.0, 2.0)))),
        ("L3_S23_sec_TO_margin_pen", "s_2to3", "seal>=12600(-6) -> margin==0(-6)",
         _rep_s23_old(old_sec, lambda p: np.where(p["t1_margin_elig"] < 0.5, -6.0, 0.0))),
    ]

    # 5. s_3to4 1-to-1 replacements
    cases += [
        ("L3_S34_zt35_TO_advpct", "s_3to4", "f_T03_zt35_85 -> t1_adv_pct([30,65]:+5)",
         _rep_s34("f_T03_zt35_85", lambda p: np.where((p["t1_adv_pct"] >= 30.0) & (p["t1_adv_pct"] <= 65.0), 5.0, 0.0))),
        ("L3_S34_csi_TO_adv3d", "s_3to4", "f_T18_csi_drop -> t1_adv_3d_ma(<30:-8)",
         _rep_s34("f_T18_csi_drop", lambda p: np.where(p["t1_adv_3d_ma"] < 30.0, -8.0, 0.0))),
        ("L3_S34_3bdt_TO_turn12", "s_3to4", "f_T07_no_3bdt -> t1_turn_pct>=12(+3)",
         _rep_s34("f_T07_no_3bdt", lambda p: np.where(p["t1_turn_pct"] >= 12.0, 3.0, 0.0))),
        ("L3_S34_elo_TO_inst5d", "s_3to4", "f_T06_elo115 -> t1_lhb_5d_inst<=0(+3)",
         _rep_s34("f_T06_elo115", lambda p: np.where(p["t1_lhb_5d_inst_yi"] <= 0.0, 3.0, 0.0))),
        ("L3_S34_lh3_TO_lasa15", "s_3to4", "f_T21_lh3 -> t1_lhb_lasa_buy_pct>=15(-5)",
         _rep_s34("f_T21_lh3", lambda p: np.where(p["t1_lhb_lasa_buy_pct"] >= 15.0, -5.0, 0.0))),
        ("L3_S34_lock_TO_t1lock45", "s_3to4", "f_T16_lock_bad -> t1_lock_top10_pct<40(-10)",
         _rep_s34("f_T16_lock_bad", lambda p: np.where(p["t1_lock_top10_pct"] < 40.0, -10.0, 0.0))),
    ]

    # 6. s_4to5 1-to-1 replacements
    cases += [
        ("L3_S45_mktnk_TO_adv35", "s_4to5", "f45_env_mkt_nuke -> t1_adv_pct<35(-6)",
         _rep_s45("f45_env_mkt_nuke", lambda p: np.where(p["t1_adv_pct"] < 35.0, -6.0, 0.0))),
        ("L3_S45_px20_TO_margin", "s_4to5", "f45_env_px_gt20 -> t1_margin_elig==0(-6)",
         _rep_s45("f45_env_px_gt20", lambda p: np.where(p["t1_margin_elig"] < 0.5, -6.0, 0.0))),
        ("L3_S45_chip_TO_lock50", "s_4to5", "f45_f49_chip -> t1_lock_top10_pct(>=50:+8,<30:-8)",
         _rep_s45("f45_f49_chip", lambda p: np.where(p["t1_lock_top10_pct"] >= 50.0, 8.0, np.where(p["t1_lock_top10_pct"] < 30.0, -8.0, 0.0)))),
    ]

    # 7. s_high 1-to-1 replacements
    cases += [
        ("L3_SH_nzt_TO_advpct", "s_high", "f_n_zt -> t1_adv_pct(<45:+10,>=65:-10)",
         _rep_sh("f_n_zt", lambda p: np.where(p["t1_adv_pct"] < 45.0, 10.0, np.where(p["t1_adv_pct"] >= 65.0, -10.0, 0.0)))),
        ("L3_SH_csi5_TO_adv3d", "s_high", "f_csi5 -> t1_adv_3d_ma(>=40:+8,<30:-10)",
         _rep_sh("f_csi5", lambda p: np.where(p["t1_adv_3d_ma"] >= 40.0, 8.0, np.where(p["t1_adv_3d_ma"] < 30.0, -10.0, 0.0)))),
        ("L3_SH_lcfm_TO_margin", "s_high", "f_lock_fmcap -> t1_margin_elig(+6/-6)",
         _rep_sh("f_lock_fmcap", lambda p: np.where(p["t1_margin_elig"] > 0.5, 6.0, -6.0))),
    ]
    return cases


def main() -> None:
    t0 = time.time()
    ctx = init_s45_context()
    cases = _build_replace_cases()
    rows, diffs = [], []
    for tag, leg, desc, hooks in cases:
        r, df_d, _ = eval_s45_variant(ctx, tag, hooks, collect_diffs=True)
        rows.append({"leg": leg, "replacement": desc, **r})
        diffs.extend(df_d)
        print(f"[{tag:26s}] M2={r['m2_80x']:8.2f}x(stC {r['m2_stCasc_80x']:8.2f}|120 {r['m2_120x']:7.2f}) M3={r['m3_80x']:9.2f}x(stC {r['m3_stCasc_80x']:9.2f}) 26OOS={r['oos26_80x']:6.2f}x(stC {r['oos26_stCasc_80x']:6.2f}) IS={r['is21_23_80x']:6.2f} VAL={r['val24_25_80x']:6.2f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT_DIR / "stage3_line3_replace_results.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT_DIR / "stage3_line3_trade_diffs.csv", index=False)
    print(f"[Step 3 DONE in {time.time()-t0:.1f}s] cases={len(rows)} diffs={len(diffs)}")


if __name__ == "__main__":
    main()

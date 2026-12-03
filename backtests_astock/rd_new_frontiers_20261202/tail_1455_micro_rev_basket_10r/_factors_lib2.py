#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""D6-D9 strictly PIT factor library (104 factors: LHB/Youzi, Flash/IR/Tox, Macro/Style, Interactions)."""
from __future__ import annotations

import sys
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from _factors_lib import _pct, _rmean, _rsum, _shift


def compute_d6_to_d9(
    d: dict[str, Any], a: dict[str, Any], p: dict[str, Any], emit: Callable[[str, str, np.ndarray], None]
) -> None:
    T, N = d["T"], d["N"]
    amt, fmv = p["amt"], p["fmv"]
    r1, r2, r3, r5, r10, r20 = p["r1"], p["r2"], p["r3"], p["r5"], p["r10"], p["r20"]

    # D6: LHB & THS Youzi strictly <= t-1 PIT (20 factors)
    lf, li, ll, lq, lt = a["lhb_flag"], a["lhb_inst"], a["lhb_lhasa"], a["lhb_quant"], a["lhb_tot"]
    tf, tc = a["ths_fam"], a["ths_cap"]
    amt_yi = np.maximum(amt / 1e8, 0.05)
    lf_5, lf_20 = _rsum(lf, 5, 1), _rsum(lf, 20, 1)
    li_5, li_20 = _rsum(li, 5, 1), _rsum(li, 20, 1)
    lt_5, lt_20 = _rsum(lt, 5, 1), _rsum(lt, 20, 1)
    lq_5 = _rsum(lq, 5, 1)
    ll_5 = _rsum(ll * lf, 5, 1) / np.maximum(lf_5, 1.0)
    ll_20 = _rsum(ll * lf, 20, 1) / np.maximum(lf_20, 1.0)
    tf_5, tf_20 = _rsum(tf, 5, 1), _rsum(tf, 20, 1)
    tc_5, tc_20 = _rsum(tc, 5, 1), _rsum(tc, 20, 1)
    d6_map = {
        "d6_lhb_flag_lag1": lf, "d6_lhb_cnt_5d": lf_5, "d6_lhb_cnt_20d": lf_20,
        "d6_lhb_inst_net_lag1": li, "d6_lhb_inst_net_5d": li_5, "d6_lhb_inst_net_20d": li_20,
        "d6_lhb_inst_mv_5d": li_5 / np.maximum(fmv, 1.0),
        "d6_lhb_lhasa_lag1": ll, "d6_lhb_lhasa_5d": ll_5, "d6_lhb_lhasa_20d": ll_20,
        "d6_lhb_quant_5d": lq_5, "d6_lhb_tot_net_5d": lt_5, "d6_lhb_tot_net_20d": lt_20,
        "d6_lhb_tot_amt_5d": lt_5 / amt_yi,
        "d6_ths_fam_lag1": tf, "d6_ths_fam_5d": tf_5, "d6_ths_fam_20d": tf_20,
        "d6_ths_cap_5d": tc_5, "d6_ths_cap_20d": tc_20,
        "d6_lhb_inst_minus_lhasa": li_5 - ll_5 * 0.1,
    }
    for k, v in d6_map.items():
        emit(k, "D6_lhb_youzi", v)

    # D7: Flash/IR heat (_t1), KPL, Concept, Regulatory/Toxic (24 factors)
    sw2 = np.clip(a["sw2"], 0, a["sw2_ew"].shape[1] - 1)
    def fsw(col: str) -> np.ndarray:
        return np.take_along_axis(a[f"fs_{col}"], sw2, axis=1)
    fs_share5 = fsw("flash_share_5d_t1")
    fs_hz60 = fsw("heat_z_60d_t1")
    fs_surge = fsw("surge_ratio_5d_vs_60d_t1")
    fs_irz = fsw("ir_surge_z_60d_t1")
    fs_res = fsw("flash_x_ir_resonance_t1")
    fs_inst = fsw("inst_ind_lead_z_t1")
    fs_ret = fsw("retail_lag_z_t1")
    fs_imr = fsw("inst_lead_minus_retail_lag_t1")
    fs_brk = fsw("broker_report_share_z_60d_t1")
    kpl_5 = _rmean(a["kpl_cnt"], 5, 1)
    kpl_top3_5 = _rsum(a["kpl_top3"], 5, 1)
    cn_20 = _rsum(a["cn_5d"] / 5.0, 20, 1)
    d7_map = {
        "d7_tox_7d": a["tox_7d"], "d7_tox_30d": a["tox_30d"], "d7_tox_90d": a["tox_90d"],
        "d7_reg_30d": a["reg_30d"], "d7_cninfo_5d": a["cn_5d"], "d7_cninfo_20d": cn_20,
        "d7_kpl_cnt_t": a["kpl_cnt"], "d7_kpl_cnt_5d": kpl_5,
        "d7_kpl_top3_t": a["kpl_top3"], "d7_kpl_top3_5d": kpl_top3_5,
        "d7_cb_add_90d": a["cb_add_90d"], "d7_cb_ir_30d": a["cb_ir_30d"],
        "d7_fs_share5_t1": fs_share5, "d7_fs_heat_z60_t1": fs_hz60, "d7_fs_surge_5v60_t1": fs_surge,
        "d7_fs_ir_z60_t1": fs_irz, "d7_fs_resonance_t1": fs_res, "d7_fs_inst_lead_t1": fs_inst,
        "d7_fs_retail_lag_t1": fs_ret, "d7_fs_inst_minus_ret_t1": fs_imr, "d7_fs_broker_z60_t1": fs_brk,
        "d7_fs_heat_diff": fs_hz60 - fs_ret,
        "d7_notice_shock": np.log1p(a["cn_5d"]) - np.log1p(cn_20 * 0.25),
        "d7_clean_score": (a["tox_90d"] == 0).astype(np.float32) + (a["reg_30d"] == 0).astype(np.float32) + a["pre_bull_30d"] - a["pre_bear_30d"],
    }
    for k, v in d7_map.items():
        emit(k, "D7_news_ir_tox", v)

    # D8: Market Sentiment Cycle & Micro-Cap Style (24 factors, broadcast T->TxN)
    ht = d["has_trade"] & (~d["is_st"]) & (d["days_listed"] >= 60) & np.isfinite(d["ret1"])
    n_act = np.maximum(1, np.sum(ht, axis=1))
    mkt_ew = np.sum(np.where(ht, d["ret1"], 0.0), axis=1) / n_act
    mkt_up = np.sum(ht & (d["ret1"] > 0), axis=1) / n_act
    mkt_zt = np.sum(ht & d["is_zt"], axis=1).astype(np.float32)
    mkt_dt = np.sum(ht & d["is_dt"], axis=1).astype(np.float32)
    mkt_zhaban = np.sum(ht & d["touched_zt"] & (~d["is_zt"]), axis=1) / np.maximum(np.sum(ht & d["touched_zt"], axis=1), 1)
    mkt_amt = np.sum(np.where(ht, d["amt"], 0.0), axis=1) / 1e12  # 万亿
    mkt_disp = np.sqrt(np.sum(np.where(ht, (np.nan_to_num(d["ret1"]) - mkt_ew[:, None]) ** 2, 0.0), axis=1) / n_act)
    csi300_r1, csi300_r5, csi300_r20 = _pct(d["csi300_c"], 1), _pct(d["csi300_c"], 5), _pct(d["csi300_c"], 20)
    csi1000_r1, csi1000_r5, csi1000_r20 = _pct(d["csi1000_c"], 1), _pct(d["csi1000_c"], 5), _pct(d["csi1000_c"], 20)
    mkt_ew_s = pd.Series(mkt_ew)
    mkt_ew_3 = mkt_ew_s.rolling(3, min_periods=1).sum().to_numpy(np.float32)
    mkt_ew_5 = mkt_ew_s.rolling(5, min_periods=1).sum().to_numpy(np.float32)
    mkt_ew_20 = mkt_ew_s.rolling(20, min_periods=1).sum().to_numpy(np.float32)
    mkt_amt_20 = pd.Series(mkt_amt).rolling(20, min_periods=3).mean().to_numpy(np.float32)
    mkt_up_5 = pd.Series(mkt_up).rolling(5, min_periods=1).mean().to_numpy(np.float32)
    mkt_dt_3 = pd.Series(mkt_dt).rolling(3, min_periods=1).mean().to_numpy(np.float32)
    d8_vecs = {
        "d8_mkt_ew_1d": mkt_ew, "d8_mkt_ew_3d": mkt_ew_3, "d8_mkt_ew_5d": mkt_ew_5, "d8_mkt_ew_20d": mkt_ew_20,
        "d8_mkt_up_ratio": mkt_up, "d8_mkt_up_ma5": mkt_up_5, "d8_mkt_zt_cnt": mkt_zt, "d8_mkt_dt_cnt": mkt_dt,
        "d8_mkt_dt_ma3": mkt_dt_3, "d8_mkt_zhaban_rate": mkt_zhaban, "d8_mkt_amt_wan_yi": mkt_amt,
        "d8_mkt_amt_ratio20": mkt_amt / np.maximum(mkt_amt_20, 0.1), "d8_mkt_disp_1d": mkt_disp,
        "d8_csi300_r1": csi300_r1, "d8_csi300_r5": csi300_r5, "d8_csi1000_r1": csi1000_r1, "d8_csi1000_r5": csi1000_r5,
        "d8_c1000_vs_c300_5d": csi1000_r5 - csi300_r5, "d8_c1000_vs_c300_20d": csi1000_r20 - csi300_r20,
        "d8_ew_vs_c300_5d": mkt_ew_5 - csi300_r5, "d8_fr_hhi_5d": a["fr_heat_hhi_5d_t1"],
        "d8_fr_ent_20d": a["fr_heat_entropy_20d_t1"], "d8_fr_jaccard_5d": a["fr_top3_jaccard_5d_t1"], "d8_fr_top3_z": a["fr_top3_20v120_z_t1"],
    }
    for k, v in d8_vecs.items():
        emit(k, "D8_mkt_regime", np.broadcast_to(np.asarray(v, dtype=np.float32)[:, None], (T, N)))

    # D9: Second-order nonlinear interactions (36 factors!)
    vol_ratio_5 = amt / np.maximum(p["amt_m5"], 1.0)
    vol_ratio_20 = amt / np.maximum(p["amt_m20"], 1.0)
    turn_dry = 1.0 / np.maximum(p["turn"], 0.2)
    small_wt = 1.0 / np.log1p(np.maximum(fmv, 5.0))
    clv, lsh, ush, ogap, oc, amp = p["clv"], p["lsh"], p["ush"], p["ogap"], p["oc"], p["amp"]
    rel_sw1, rel_sw3, rel_sw5 = p["rel_sw2_1d"], p["rel_sw2_3d"], p["rel_sw2_5d"]
    sw_r5, sw_zt5 = p["sw_r5"], p["sw_zt5"]
    dist_ma20, pos60 = p["dist_ma20"], p["pos60"]
    rzjme_rat = np.where(amt > 0, p["rzjme_3d"] * 1e8 / (p["amt_m5"] * 3.0), 0.0).astype(np.float32)

    d9_map = {
        "d9_relsw3_x_drylsh": (-rel_sw3) * np.maximum(lsh, 0.0) / np.maximum(vol_ratio_20, 0.2),
        "d9_relsw1_x_clv": (-rel_sw1) * clv,
        "d9_neg_r2_x_dryvol": (-r2) * np.clip(1.5 - vol_ratio_5, 0.0, 1.5),
        "d9_neg_ogap_x_pos_oc": np.maximum(-ogap, 0.0) * np.maximum(oc, 0.0),
        "d9_neg_ogap_x_clv": (-ogap) * (clv - 0.5),
        "d9_hiopen_drop_x_turn": (-oc) * np.maximum(ogap, 0.0) * np.log1p(np.maximum(p["turn"], 0.0)),
        "d9_sw2hot_x_stockdip": np.maximum(sw_r5, 0.0) * (-r2),
        "d9_sw2zt_x_relsw3": np.log1p(np.maximum(sw_zt5, 0.0)) * (-rel_sw3),
        "d9_uptrend_x_dip2": np.maximum(r20, 0.0) * (-r2),
        "d9_pos60_x_relsw3": pos60 * (-rel_sw3),
        "d9_ma20_pull_x_lowamp": (-dist_ma20) / np.maximum(amp, 0.01),
        "d9_small_x_neg_r3": small_wt * (-r3),
        "d9_small_x_lowturn": small_wt * turn_dry,
        "d9_small_x_lowamp": small_wt / np.maximum(amp, 0.01),
        "d9_small_x_clv_rev": small_wt * (clv - 0.5) * (-r2),
        "d9_small_x_neg_ogap": small_wt * (-ogap),
        "d9_lsh_x_lowturn": lsh * turn_dry,
        "d9_clv_x_dryvol5": (clv - 0.5) / np.maximum(vol_ratio_5, 0.2),
        "d9_neg_r1_x_lowturn": (-r1) * turn_dry,
        "d9_neg_r3_x_inst_lhb": (-r3) * np.tanh(li_5),
        "d9_neg_r3_x_anti_lhasa": (-r3) * (1.0 - ll_5),
        "d9_neg_r3_x_rzjme": (-r3) * np.clip(rzjme_rat, -0.5, 0.5),
        "d9_neg_r2_x_fs_inst": (-r2) * np.nan_to_num(fs_imr, nan=0.0),
        "d9_kpl_x_stockdip": np.log1p(np.maximum(a["kpl_cnt"], 0.0)) * (-r2),
        "d9_prevzt5_x_shrink": (p["prev_zt_5d"] > 0).astype(np.float32) * (-r2) / np.maximum(vol_ratio_5, 0.2),
        "d9_roe_x_neg_r3": np.tanh(np.nan_to_num(a["roe_pit"], nan=0.0) / 15.0) * (-r3),
        "d9_ep_x_lowturn": np.where(d["pe_ttm"] > 0, 1.0 / np.maximum(d["pe_ttm"], 5.0), 0.0) * turn_dry,
        "d9_lowamp_x_lowstd20": 1.0 / (np.maximum(amp, 0.01) * np.maximum(p["std20"], 0.01)),
        "d9_pvcorr_x_neg_r3": (-p["pv_corr10"]) * (-r3),
        "d9_upvol_minus_dnvol_x_dip": (p["up_vol_share5"] - p["dn_vol_share5"]) * (-r2),
        "d9_mkt_pan_x_relsw1": np.maximum(-mkt_ew[:, None], 0.0) * (-rel_sw1),
        "d9_disp_x_neg_r1": mkt_disp[:, None] * (-r1),
        "d9_c1000_x_small_rev": csi1000_r5[:, None] * small_wt * (-r2),
        "d9_ush_x_turn_risk": ush * np.log1p(np.maximum(p["turn"], 0.0)),
        "d9_streak_x_vol": p["dn_str"] * vol_ratio_5,
        "d9_mild_dip_sweet": np.exp(-((r2 + 0.03) / 0.03) ** 2) * (1.0 / np.maximum(amp, 0.015)),
    }
    for k, v in d9_map.items():
        emit(k, "D9_interactions", v.astype(np.float32, copy=False))

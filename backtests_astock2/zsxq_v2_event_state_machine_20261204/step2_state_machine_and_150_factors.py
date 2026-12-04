#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 2: Build causal theme continuous state machine + 168 factors + 2026-02-28 zero-drift audit."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

V2_DIR = Path(__file__).resolve().parent
V1_DIR = V2_DIR.parent / "zsxq_pit_upgrade_20261204"
for _p in (str(V2_DIR), str(V1_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import zsxq_common as zc  # noqa: E402
import step2_build_pit_feature_stores as s2  # noqa: E402
import w0_3_theme_dictionary as td  # noqa: E402
import zsxq_v2_common as zv2  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

LIFECYCLE_LABELS = {
    0: "0_冷门",
    1: "1_潜伏萌芽",
    2: "2_首波扎实爆发",
    3: "3_多波强主线中继",
    4: "4_信息疲劳拥挤",
    5: "5_利好砸盘断裂",
}

T2_CAUSAL_COLS = [
    "amt_surge_20d", "F_amt_share_2d_chg", "F_up_dn_spread_ratio", "F_rel_spread_ratio_2d",
    "F_big_core_net", "F_zt_1d", "F_lhb_inst_net_2d_yi", "F_margin_net_2d_chg",
    "F_rel_strength_1d", "F_rel_strength_2d", "ex_5d_prior", "ex_10d_prior",
    "other_top1_yizi_amt_share", "F_flash_1d_z60", "F_ir_z60", "F_broker_z60",
    "us_ret_1d", "F_us_decouple_signal", "F_rotation_velocity",
    "F_spiral_break_alert", "F_diffusion_relay_5d", "score_track2_money",
]
assert not any(c.startswith("fwd_") for c in T2_CAUSAL_COLS), "FORBIDDEN fwd_* column!"


def _alloc_daily_mats(T: int, K: int) -> dict[str, np.ndarray]:
    f_keys = (
        "raw", "indep", "hard_cnt", "hard_num_cnt", "fluff_cnt", "vague_cnt",
        "hard_score_sum", "hard_score_max", "ord_log_sum", "ord_log_max",
        "ord_5yi_cnt", "ord_20yi_cnt", "ord_contract_cnt",
        "hike_pct_sum", "hike_pct_max", "hike_pct_cnt", "hike_hard_cnt",
        "hike_unit_cnt", "hike_10_cnt", "hike_30_cnt", "hike_grassroots_cnt",
        "cap_util_cnt", "leadtime_cnt", "time_anc_cnt",
        "earn_cnt", "earn_beat_cnt", "earn_miss_cnt", "earn_yoy_sum",
        "earn_yoy_cnt", "earn_yoy_max", "earn_hi30_cnt", "earn_hi100_cnt",
        "giant_cnt", "nv_cnt", "hw_cnt", "app_tsmc_cnt", "tsla_goog_oai_cnt",
        "os_giant_cnt", "giant_plus_ord_cnt", "os_intraday_cnt", "os_postclose_cnt",
        "min_cnt", "brk_cnt", "fl_cnt", "fl_hard_cnt", "fl_fluff_cnt",
        "ocr_hard_cnt", "ocr_nonum_cnt", "file_hard_cnt", "risk_cnt",
        "pre_indep", "pre_hard_score", "pre_os_preopen", "pre_os_nontrade",
        "pre_os_overnight_hard", "pre_min", "pre_brk",
    )
    out = {k: np.zeros((T, K), dtype=np.float32) for k in f_keys}
    out["giant_mask_or"] = np.zeros((T, K), dtype=np.uint16)
    return out
def _populate_daily_mats(
    df_z: pd.DataFrame,
    feats: pd.DataFrame,
    ti_eod: np.ndarray,
    ti_pre: np.ndarray,
    sw2_out: list[tuple[int, ...]],
    sub_out: list[tuple[int, ...]],
    T: int,
    K_sw2: int,
    K_sub: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Accumulate strictly causal daily post & hard-number matrices for SW2 and SUB_THEME."""
    m_sw2 = _alloc_daily_mats(T, K_sw2)
    m_sub = _alloc_daily_mats(T, K_sub)

    is_hd = df_z["is_cluster_head"].to_numpy(bool)
    sb = df_z["clean_session_bucket"].astype(str).tolist()
    is_mn = df_z["is_minutes"].to_numpy(bool)
    is_br = df_z["is_broker_report"].to_numpy(bool)
    is_fl = df_z["is_flash"].to_numpy(bool)
    is_ocr = df_z["is_ocr_dense"].to_numpy(bool)
    has_fr = df_z["has_file_report"].to_numpy(bool)
    is_rk = df_z["is_stock_risk"].to_numpy(bool)

    ord_amt = feats["order_amt_yi"].to_numpy(np.float32)
    ord_tr = feats["order_tier"].to_numpy(np.int8)
    is_ctr = feats["is_contract_order"].to_numpy(bool)
    hk_pct = feats["hike_pct"].to_numpy(np.float32)
    hk_tr = feats["hike_tier"].to_numpy(np.int8)
    hk_unit = feats["hike_unit_flag"].to_numpy(bool)
    ef = feats["earn_post_flag"].to_numpy(bool)
    ey = feats["earn_yoy_pct"].to_numpy(np.float32)
    eb = feats["earn_beat_flag"].to_numpy(bool)
    em = feats["earn_miss_flag"].to_numpy(bool)
    cf = feats["cap_util_flag"].to_numpy(bool)
    lf = feats["lead_time_flag"].to_numpy(bool)
    gm = feats["giant_mask"].to_numpy(np.uint16)
    gc_v = feats["giant_count"].to_numpy(np.int8)
    og = feats["has_overseas_giant"].to_numpy(bool)
    om = feats["is_overseas_map"].to_numpy(bool)
    ta = feats["has_time_anchor"].to_numpy(bool)
    hn = feats["has_hard_num"].to_numpy(bool)
    hf = feats["is_hard_fact"].to_numpy(bool)
    vo = feats["is_vague_only"].to_numpy(bool)
    hsc = feats["hard_score"].to_numpy(np.float32)

    def _upd(m: dict[str, np.ndarray], ks: tuple[int, ...], ti_e: int, ti_p: int, i: int) -> None:
        if not ks:
            return
        hd_i = bool(is_hd[i])
        oa_log = float(np.log1p(ord_amt[i])) if ord_amt[i] > 0 else 0.0
        hp_v = float(hk_pct[i])
        ey_v = float(ey[i]) if np.isfinite(ey[i]) else 0.0
        ey_ok = bool(np.isfinite(ey[i]))
        gm_i = int(gm[i])
        nv_i = 1.0 if (gm_i & 1) else 0.0
        hw_i = 1.0 if (gm_i & 2) else 0.0
        ap_ts_i = 1.0 if (gm_i & 12) else 0.0
        tg_o_i = 1.0 if (gm_i & (16 | 32 | 256)) else 0.0
        sb_i = sb[i]
        for k in ks:
            m["raw"][ti_e, k] += 1.0
            if hd_i:
                m["indep"][ti_e, k] += 1.0
                if hf[i]: m["hard_cnt"][ti_e, k] += 1.0
                else: m["fluff_cnt"][ti_e, k] += 1.0
                if hn[i]: m["hard_num_cnt"][ti_e, k] += 1.0
                if vo[i]: m["vague_cnt"][ti_e, k] += 1.0
                m["hard_score_sum"][ti_e, k] += hsc[i]
                if hsc[i] > m["hard_score_max"][ti_e, k]: m["hard_score_max"][ti_e, k] = hsc[i]
                if oa_log > 0:
                    m["ord_log_sum"][ti_e, k] += oa_log
                    if oa_log > m["ord_log_max"][ti_e, k]: m["ord_log_max"][ti_e, k] = oa_log
                if ord_tr[i] >= 3: m["ord_5yi_cnt"][ti_e, k] += 1.0
                if ord_tr[i] == 4: m["ord_20yi_cnt"][ti_e, k] += 1.0
                if is_ctr[i]: m["ord_contract_cnt"][ti_e, k] += 1.0
                if hp_v > 0:
                    m["hike_pct_sum"][ti_e, k] += hp_v
                    m["hike_pct_cnt"][ti_e, k] += 1.0
                    if hp_v > m["hike_pct_max"][ti_e, k]: m["hike_pct_max"][ti_e, k] = hp_v
                if hk_tr[i] >= 2: m["hike_hard_cnt"][ti_e, k] += 1.0
                if hk_unit[i]: m["hike_unit_cnt"][ti_e, k] += 1.0
                if hp_v >= 10.0: m["hike_10_cnt"][ti_e, k] += 1.0
                if hp_v >= 30.0: m["hike_30_cnt"][ti_e, k] += 1.0
                if (is_mn[i] or is_fl[i]) and hk_tr[i] >= 2: m["hike_grassroots_cnt"][ti_e, k] += 1.0
                if cf[i]: m["cap_util_cnt"][ti_e, k] += 1.0
                if lf[i]: m["leadtime_cnt"][ti_e, k] += 1.0
                if ta[i]: m["time_anc_cnt"][ti_e, k] += 1.0
                if ef[i]: m["earn_cnt"][ti_e, k] += 1.0
                if eb[i]: m["earn_beat_cnt"][ti_e, k] += 1.0
                if em[i]: m["earn_miss_cnt"][ti_e, k] += 1.0
                if ey_ok:
                    m["earn_yoy_sum"][ti_e, k] += ey_v
                    m["earn_yoy_cnt"][ti_e, k] += 1.0
                    if ey_v > m["earn_yoy_max"][ti_e, k]: m["earn_yoy_max"][ti_e, k] = ey_v
                    if ey_v >= 30.0: m["earn_hi30_cnt"][ti_e, k] += 1.0
                    if ey_v >= 100.0: m["earn_hi100_cnt"][ti_e, k] += 1.0
                if gc_v[i] >= 1:
                    m["giant_cnt"][ti_e, k] += 1.0
                    m["giant_mask_or"][ti_e, k] |= np.uint16(gm_i)
                    m["nv_cnt"][ti_e, k] += nv_i
                    m["hw_cnt"][ti_e, k] += hw_i
                    m["app_tsmc_cnt"][ti_e, k] += ap_ts_i
                    m["tsla_goog_oai_cnt"][ti_e, k] += tg_o_i
                    if ord_tr[i] >= 2 or is_ctr[i]: m["giant_plus_ord_cnt"][ti_e, k] += 1.0
                if og[i]: m["os_giant_cnt"][ti_e, k] += 1.0
                if om[i]:
                    if sb_i == "INTRADAY": m["os_intraday_cnt"][ti_e, k] += 1.0
                    elif sb_i == "POST_CLOSE": m["os_postclose_cnt"][ti_e, k] += 1.0
                if is_mn[i]: m["min_cnt"][ti_e, k] += 1.0
                if is_br[i]: m["brk_cnt"][ti_e, k] += 1.0
                if is_fl[i]:
                    m["fl_cnt"][ti_e, k] += 1.0
                    if hf[i]: m["fl_hard_cnt"][ti_e, k] += 1.0
                    else: m["fl_fluff_cnt"][ti_e, k] += 1.0
                if is_ocr[i]:
                    if hn[i]: m["ocr_hard_cnt"][ti_e, k] += 1.0
                    else: m["ocr_nonum_cnt"][ti_e, k] += 1.0
                if has_fr[i] and hf[i]: m["file_hard_cnt"][ti_e, k] += 1.0
                if is_rk[i]: m["risk_cnt"][ti_e, k] += 1.0
            if ti_p >= 0 and hd_i:
                m["pre_indep"][ti_p, k] += 1.0
                m["pre_hard_score"][ti_p, k] += hsc[i]
                if is_mn[i]: m["pre_min"][ti_p, k] += 1.0
                if is_br[i]: m["pre_brk"][ti_p, k] += 1.0
                if om[i]:
                    if sb_i == "PRE_OPEN": m["pre_os_preopen"][ti_p, k] += 1.0
                    elif sb_i == "NON_TRADE_DAY": m["pre_os_nontrade"][ti_p, k] += 1.0
                    if sb_i in ("PRE_OPEN", "NON_TRADE_DAY") and hf[i]:
                        m["pre_os_overnight_hard"][ti_p, k] += 1.0

    for idx in range(len(df_z)):
        te_i = int(ti_eod[idx])
        if te_i < 0:
            continue
        tp_i = int(ti_pre[idx])
        _upd(m_sw2, sw2_out[idx], te_i, tp_i, idx)
        _upd(m_sub, sub_out[idx], te_i, tp_i, idx)
    return m_sw2, m_sub
def _causal_roll_mean(arr: np.ndarray, avail: np.ndarray, win: int) -> np.ndarray:
    T, K = arr.shape
    ok = avail[:, None] & np.isfinite(arr)
    x = np.where(ok, arr, 0.0)
    cs_x = np.cumsum(x, axis=0)
    cs_k = np.cumsum(ok.astype(np.int32), axis=0)
    out = np.zeros((T, K), dtype=np.float32)
    for t in range(T):
        if not avail[t]:
            continue
        lo = t - win
        sx = cs_x[t] - (cs_x[lo] if lo >= 0 else 0.0)
        sk = cs_k[t] - (cs_k[lo] if lo >= 0 else 0)
        out[t] = (sx / np.maximum(sk, 1)).astype(np.float32)
    return out


def _causal_prior_mean(arr: np.ndarray, avail: np.ndarray, win: int = 60, fallback: float = 0.5) -> np.ndarray:
    T, K = arr.shape
    ok = avail[:, None] & np.isfinite(arr)
    cs_x = np.cumsum(np.where(ok, arr, 0.0), axis=0)
    cs_k = np.cumsum(ok.astype(np.int32), axis=0)
    out = np.full((T, K), fallback, dtype=np.float32)
    for t in range(1, T):
        hi, lo = t - 1, t - win - 1
        cnt = cs_k[hi] - (cs_k[lo] if lo >= 0 else 0)
        en = cnt >= 5
        if np.any(en):
            sx = cs_x[hi, en] - (cs_x[lo, en] if lo >= 0 else 0.0)
            out[t, en] = np.maximum(sx / cnt[en], fallback * 0.5).astype(np.float32)
    return out


def _cs_zscore(arr: np.ndarray) -> np.ndarray:
    """Purely cross-sectional Z-score per day t (zero temporal dependence)."""
    mu = np.nanmean(arr, axis=1, keepdims=True)
    sd = np.nanstd(arr, axis=1, keepdims=True)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    z = (arr - mu) / sd
    return np.nan_to_num(z, nan=0.0, posinf=3.0, neginf=-3.0).astype(np.float32)


def _load_t2_layer_mats(t2_df: pd.DataFrame, layer: str, ids: list[str], cal: list[str]) -> dict[str, np.ndarray]:
    T, K = len(cal), len(ids)
    d2i = {d: i for i, d in enumerate(cal)}
    k2i = {tid: i for i, tid in enumerate(ids)}
    sub = t2_df[t2_df["theme_layer"] == layer]
    out = {c: np.full((T, K), np.nan, dtype=np.float32) for c in T2_CAUSAL_COLS}
    ti = sub["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki = sub["theme_id"].astype(str).map(k2i).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (ki >= 0)
    ti_o, ki_o = ti[ok], ki[ok]
    for c in T2_CAUSAL_COLS:
        out[c][ti_o, ki_o] = sub[c].to_numpy(np.float32)[ok]
    return out
def _run_layer_state_machine(
    m: dict[str, np.ndarray],
    t2: dict[str, np.ndarray],
    eod_avail: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run strictly causal multi-halflife recursive state machine and lifecycle classifier."""
    T, K = m["indep"].shape
    z_all, _ = s2._rolling_prior_stats(m["indep"], eod_avail, 60, 10, 0.30)
    z_hard, _ = s2._rolling_prior_stats(m["hard_score_sum"], eod_avail, 60, 10, 0.30)
    mu_indep = _causal_prior_mean(m["indep"], eod_avail, 60, 0.50)

    amt_sg = np.nan_to_num(t2["amt_surge_20d"], nan=1.0)
    rel1d = np.nan_to_num(t2["F_rel_strength_1d"], nan=0.0)
    rel2d = np.nan_to_num(t2["F_rel_strength_2d"], nan=0.0)
    spread = np.nan_to_num(t2["F_up_dn_spread_ratio"], nan=0.0)
    amt_sh2 = np.nan_to_num(t2["F_amt_share_2d_chg"], nan=0.0)
    brk_al = np.nan_to_num(t2["F_spiral_break_alert"], nan=0.0)
    t2_mon = np.nan_to_num(t2["score_track2_money"], nan=35.0)

    qual_ratio = np.where(m["indep"] > 0, m["hard_cnt"] / np.maximum(m["indep"], 1.0), 0.0)
    rep_ratio = np.where(m["indep"] > 0, m["raw"] / np.maximum(m["indep"], 1.0), 1.0)
    confirm_d = eod_avail[:, None] & ((m["hard_cnt"] >= 1.0) | (z_all >= 0.8)) & (amt_sg >= 1.15) & (rel1d > 0.003) & (spread > 0.0)
    neg_div_d = eod_avail[:, None] & ((m["hard_cnt"] >= 1.0) | (z_all >= 1.0)) & (
        ((rel1d < -0.008) & (amt_sg >= 1.15)) | ((spread <= -0.10) & (amt_sg >= 1.05)) | (brk_al >= 1.0)
    )
    active = eod_avail[:, None] & (m["indep"] >= 2.0) & ((z_all >= 0.8) | (m["indep"] >= 1.5 * mu_indep))

    hard_3d = s2._rolling_sum_causal(m["hard_score_sum"], eod_avail, 3)
    giant_3d = s2._rolling_sum_causal(m["giant_cnt"], eod_avail, 3)
    neg_div_3d = s2._rolling_sum_causal(neg_div_d.astype(np.float32), eod_avail, 3)
    qual_3d = _causal_roll_mean(qual_ratio.astype(np.float32), eod_avail, 3)
    confirm_waves_10d = s2._indep_waves_10d(confirm_d, min_gap=2).astype(np.float32)

    S3, S10, S30 = [np.zeros((T, K), dtype=np.float32) for _ in range(3)]
    Sh10, Sc10, Sn5 = [np.zeros((T, K), dtype=np.float32) for _ in range(3)]
    days_burst = np.zeros((T, K), dtype=np.float32)
    act_streak = np.zeros((T, K), dtype=np.float32)
    quiet_bef = np.zeros((T, K), dtype=np.float32)
    conf_streak = np.zeros((T, K), dtype=np.float32)
    b_cum_ind, b_cum_hard, b_cum_ret = [np.zeros((T, K), dtype=np.float32) for _ in range(3)]
    life_code = np.zeros((T, K), dtype=np.int8)
    up_trans = np.zeros((T, K), dtype=np.int8)

    lam3, lam10, lam30 = 0.5 ** (1.0 / 3.0), 0.5 ** (1.0 / 10.0), 0.5 ** (1.0 / 30.0)
    lam5 = 0.5 ** (1.0 / 5.0)
    l_q = np.full(K, 10, dtype=np.int32)
    q_bef_cur = np.full(K, 10, dtype=np.int32)
    in_b = np.zeros(K, dtype=bool)
    b_day = np.zeros(K, dtype=np.int32)
    q_gap = np.full(K, 99, dtype=np.int32)
    stk = np.zeros(K, dtype=np.int32)
    c_stk = np.zeros(K, dtype=np.int32)
    c_ind = np.zeros(K, dtype=np.float32)
    c_hrd = np.zeros(K, dtype=np.float32)
    c_ret = np.zeros(K, dtype=np.float32)

    for t in range(T):
        if not eod_avail[t]:
            if t > 0:
                for arr in (S3, S10, S30, Sh10, Sc10, Sn5, days_burst, act_streak, quiet_bef, conf_streak,
                            b_cum_ind, b_cum_hard, b_cum_ret, life_code):
                    arr[t] = arr[t - 1]
            continue

        p_s3 = S3[t - 1] if t > 0 else np.zeros(K, dtype=np.float32)
        p_s10 = S10[t - 1] if t > 0 else np.zeros(K, dtype=np.float32)
        p_s30 = S30[t - 1] if t > 0 else np.zeros(K, dtype=np.float32)
        p_sh10 = Sh10[t - 1] if t > 0 else np.zeros(K, dtype=np.float32)
        p_sc10 = Sc10[t - 1] if t > 0 else np.zeros(K, dtype=np.float32)
        p_sn5 = Sn5[t - 1] if t > 0 else np.zeros(K, dtype=np.float32)
        p_lc = life_code[t - 1] if t > 0 else np.zeros(K, dtype=np.int8)

        base_imp = np.log1p(m["hard_score_sum"][t]) + 0.35 * np.log1p(m["indep"][t])
        fatigue_flag = (stk >= 6) & (m["hard_cnt"][t] == 0)
        soft_flag = ((qual_ratio[t] < 0.30) & (m["indep"][t] >= 2.0)) | (rep_ratio[t] > 1.25)
        cf_t = confirm_d[t]
        nd_t = neg_div_d[t]

        eff_imp = np.where(cf_t, base_imp * 1.45,
                  np.where(nd_t, -1.25 * np.maximum(base_imp, 0.8),
                  np.where(fatigue_flag | soft_flag, base_imp * 0.40, base_imp)))
        shk3 = np.where(nd_t, 0.50, np.where(cf_t, 1.08, 1.0))
        shk10 = np.where(nd_t, 0.70, np.where(cf_t, 1.05, 1.0))
        shk30 = np.where(nd_t, 0.85, np.where(cf_t, 1.02, 1.0))

        S3[t] = np.maximum(0.0, np.minimum(0.985, lam3 * shk3) * p_s3 + (1.0 - lam3) * eff_imp)
        S10[t] = np.maximum(0.0, np.minimum(0.985, lam10 * shk10) * p_s10 + (1.0 - lam10) * eff_imp)
        S30[t] = np.maximum(0.0, np.minimum(0.990, lam30 * shk30) * p_s30 + (1.0 - lam30) * eff_imp)
        Sh10[t] = lam10 * p_sh10 + (1.0 - lam10) * np.log1p(m["hard_score_sum"][t])
        Sc10[t] = lam10 * p_sc10 + (1.0 - lam10) * cf_t.astype(np.float32)
        Sn5[t] = lam5 * p_sn5 + (1.0 - lam5) * nd_t.astype(np.float32)

        for k in range(K):
            if active[t, k]:
                stk[k] += 1
                if not in_b[k]:
                    in_b[k] = True
                    b_day[k] = 1
                    q_bef_cur[k] = l_q[k]
                    c_ind[k] = m["indep"][t, k]
                    c_hrd[k] = m["hard_cnt"][t, k]
                    c_ret[k] = rel1d[t, k]
                else:
                    b_day[k] += 1
                    c_ind[k] += m["indep"][t, k]
                    c_hrd[k] += m["hard_cnt"][t, k]
                    c_ret[k] += rel1d[t, k]
                q_gap[k] = 0
                l_q[k] = 0
            else:
                stk[k] = 0
                l_q[k] += 1
                if in_b[k]:
                    q_gap[k] += 1
                    b_day[k] += 1
                    c_ind[k] += m["indep"][t, k]
                    c_hrd[k] += m["hard_cnt"][t, k]
                    c_ret[k] += rel1d[t, k]
                    if q_gap[k] >= 5 or b_day[k] > 35:
                        in_b[k] = False
                        b_day[k] = 0
                        c_ind[k] = 0.0; c_hrd[k] = 0.0; c_ret[k] = 0.0
            c_stk[k] = (c_stk[k] + 1) if cf_t[k] else 0
            days_burst[t, k] = b_day[k] if in_b[k] else 0
            act_streak[t, k] = stk[k]
            quiet_bef[t, k] = q_bef_cur[k] if in_b[k] else l_q[k]
            conf_streak[t, k] = c_stk[k]
            b_cum_ind[t, k] = c_ind[k]
            b_cum_hard[t, k] = c_hrd[k]
            b_cum_ret[t, k] = c_ret[k]

        m5 = ((Sn5[t] >= 0.16) | (neg_div_3d[t] >= 1.0)) & ((p_s10 >= 0.35) | (p_s30 >= 0.25)) & (
            (spread[t] <= -0.05) | (rel1d[t] < -0.004) | (brk_al[t] >= 1.0)
        )
        m4 = (~m5) & ((days_burst[t] >= 8.0) | (act_streak[t] >= 7.0) | (S30[t] >= 0.65)) & (
            (qual_3d[t] < 0.35) | ((amt_sh2[t] <= 0.0) & (rel2d[t] <= 0.0))
        )
        m3 = (~m5) & (~m4) & (S10[t] >= 0.45) & (S30[t] >= 0.20) & (
            (confirm_waves_10d[t] >= 2.0) | (Sc10[t] >= 0.15)
        ) & ((rel2d[t] > 0.0) | (t2_mon[t] >= 46.0))
        m2 = (~m5) & (~m4) & (~m3) & (p_s30 < 0.30) & (
            (m["hard_score_sum"][t] >= 3.0) | (z_hard[t] >= 1.2)
        ) & ((amt_sh2[t] > 0.0) | (rel1d[t] > 0.002) | (t2_mon[t] >= 42.0))
        m1 = (~m5) & (~m4) & (~m3) & (~m2) & (
            (S3[t] >= 0.18) | (hard_3d[t] >= 2.0) | (giant_3d[t] >= 1.0)
        ) & (S30[t] < 0.55)

        lc = np.zeros(K, dtype=np.int8)
        lc[m1] = 1; lc[m2] = 2; lc[m3] = 3; lc[m4] = 4; lc[m5] = 5
        life_code[t] = lc
        up_trans[t] = (((p_lc == 0) & ((lc == 1) | (lc == 2))) | ((p_lc == 1) & ((lc == 2) | (lc == 3)))).astype(np.int8)

    return {
        "S_3d": S3, "S_10d": S10, "S_30d": S30, "S_hard_10d": Sh10, "S_confirm_10d": Sc10, "S_negdiv_5d": Sn5,
        "days_since_burst": days_burst, "active_streak": act_streak, "quiet_before": quiet_bef,
        "confirm_streak": conf_streak, "burst_cum_indep": b_cum_ind, "burst_cum_hard": b_cum_hard,
        "burst_cum_ret": b_cum_ret, "lifecycle_code": life_code, "state_transition_upgrade": up_trans,
        "confirm_d": confirm_d.astype(np.float32), "neg_div_d": neg_div_d.astype(np.float32),
        "z_all": z_all, "z_hard": z_hard, "qual_ratio": qual_ratio.astype(np.float32),
        "rep_ratio": rep_ratio.astype(np.float32), "confirm_waves_10d": confirm_waves_10d,
    }
def _build_168_factors(
    m: dict[str, np.ndarray],
    sm: dict[str, np.ndarray],
    t2: dict[str, np.ndarray],
    eod_avail: np.ndarray,
    pre_avail: np.ndarray,
) -> dict[str, np.ndarray]:
    """Construct 168 strictly causal factors across 8 economic families."""
    T, K = m["indep"].shape
    av = eod_avail
    z_all = sm["z_all"]
    z_hard = sm["z_hard"]
    z_fluff, _ = s2._rolling_prior_stats(m["fluff_cnt"], av, 60, 10, 0.25)
    z_ord, _ = s2._rolling_prior_stats(m["ord_log_sum"], av, 60, 10, 0.25)
    z_beat, _ = s2._rolling_prior_stats(m["earn_beat_cnt"], av, 60, 10, 0.15)
    z_giant, _ = s2._rolling_prior_stats(m["giant_cnt"], av, 60, 10, 0.20)
    z_min, _ = s2._rolling_prior_stats(m["min_cnt"], av, 60, 10, 0.25)
    z_brk, _ = s2._rolling_prior_stats(m["brk_cnt"], av, 60, 10, 0.25)
    pz_os_pre, _ = s2._rolling_prior_stats(m["pre_os_preopen"] + m["pre_os_nontrade"], pre_avail, 60, 10, 0.15)

    rel1d = np.nan_to_num(t2["F_rel_strength_1d"], nan=0.0)
    rel2d = np.nan_to_num(t2["F_rel_strength_2d"], nan=0.0)
    amt_sg = np.nan_to_num(t2["amt_surge_20d"], nan=1.0)
    amt_sh2 = np.nan_to_num(t2["F_amt_share_2d_chg"], nan=0.0)
    spread = np.nan_to_num(t2["F_up_dn_spread_ratio"], nan=0.0)
    r_spr2 = np.nan_to_num(t2["F_rel_spread_ratio_2d"], nan=0.0)
    big_net = np.nan_to_num(t2["F_big_core_net"], nan=0.0)
    lhb_net = np.nan_to_num(t2["F_lhb_inst_net_2d_yi"], nan=0.0)
    mg_net = np.nan_to_num(t2["F_margin_net_2d_chg"], nan=0.0)
    ex5 = np.nan_to_num(t2["ex_5d_prior"], nan=0.0)
    ex10 = np.nan_to_num(t2["ex_10d_prior"], nan=0.0)
    us_r = np.nan_to_num(t2["us_ret_1d"], nan=0.0)
    us_dec = np.nan_to_num(t2["F_us_decouple_signal"], nan=0.0)
    rot_v = np.nan_to_num(t2["F_rotation_velocity"], nan=0.0)
    dif_r = np.nan_to_num(t2["F_diffusion_relay_5d"], nan=0.0)
    yizi_s = np.nan_to_num(t2["other_top1_yizi_amt_share"], nan=0.0)
    t2_fl_z = np.nan_to_num(t2["F_flash_1d_z60"], nan=0.0)
    t2_ir_z = np.nan_to_num(t2["F_ir_z60"], nan=0.0)
    t2_br_z = np.nan_to_num(t2["F_broker_z60"], nan=0.0)
    t2_mon = np.nan_to_num(t2["score_track2_money"], nan=35.0)

    qual = sm["qual_ratio"]
    fluff_r = np.where(m["indep"] > 0, m["fluff_cnt"] / np.maximum(m["indep"], 1.0), 0.0)
    cf_d, nd_d = sm["confirm_d"], sm["neg_div_d"]
    cf_3d = s2._rolling_sum_causal(cf_d, av, 3)
    cf_5d = s2._rolling_sum_causal(cf_d, av, 5)
    cf_10d = s2._rolling_sum_causal(cf_d, av, 10)
    nd_3d = s2._rolling_sum_causal(nd_d, av, 3)
    nd_5d = s2._rolling_sum_causal(nd_d, av, 5)
    nd_10d = s2._rolling_sum_causal(nd_d, av, 10)
    ev_5d = np.maximum(s2._rolling_sum_causal((m["indep"] >= 1.0).astype(np.float32), av, 5), 1.0)
    ev_10d = np.maximum(s2._rolling_sum_causal((m["indep"] >= 1.0).astype(np.float32), av, 10), 1.0)

    f: dict[str, np.ndarray] = {}
    # Family 1: Hardness & Numeric Density (22)
    f["F1_01_eod_hard_cnt"] = m["hard_cnt"]
    f["F1_02_eod_hard_ratio"] = qual
    f["F1_03_eod_hard_score_sum"] = m["hard_score_sum"]
    f["F1_04_eod_hard_score_mean"] = np.where(m["indep"] > 0, m["hard_score_sum"] / np.maximum(m["indep"], 1.0), 0.0)
    f["F1_05_eod_hard_z60"] = z_hard
    f["F1_06_eod_fluff_cnt"] = m["fluff_cnt"]
    f["F1_07_eod_fluff_ratio"] = fluff_r
    f["F1_08_eod_hard_minus_fluff_z"] = z_hard - z_fluff
    f["F1_09_eod_order_amt_log_sum"] = m["ord_log_sum"]
    f["F1_10_eod_order_amt_max_log"] = m["ord_log_max"]
    f["F1_11_eod_order_big5yi_cnt"] = m["ord_5yi_cnt"]
    f["F1_12_eod_order_big20yi_cnt"] = m["ord_20yi_cnt"]
    f["F1_13_eod_hike_pct_max"] = m["hike_pct_max"]
    f["F1_14_eod_hike_pct_mean"] = np.where(m["hike_pct_cnt"] > 0, m["hike_pct_sum"] / np.maximum(m["hike_pct_cnt"], 1.0), 0.0)
    f["F1_15_eod_hike_hard_cnt"] = m["hike_hard_cnt"]
    f["F1_16_eod_hike_unit_cnt"] = m["hike_unit_cnt"]
    f["F1_17_eod_cap_util_cnt"] = m["cap_util_cnt"]
    f["F1_18_eod_leadtime_cnt"] = m["leadtime_cnt"]
    f["F1_19_eod_time_anchor_ratio"] = np.where(m["indep"] > 0, m["time_anc_cnt"] / np.maximum(m["indep"], 1.0), 0.0)
    f["F1_20_eod_hard_3d_sum"] = s2._rolling_sum_causal(m["hard_cnt"], av, 3)
    f["F1_21_eod_hard_10d_sum"] = s2._rolling_sum_causal(m["hard_cnt"], av, 10)
    f["F1_22_preopen_hard_score_sum"] = m["pre_hard_score"]
    # Family 2: Reflexivity & Recognition (22)
    f["F2_01_resp_confirm_1d"] = cf_d
    f["F2_02_resp_confirm_3d_sum"] = cf_3d
    f["F2_03_resp_confirm_5d_sum"] = cf_5d
    f["F2_04_resp_confirm_rate_5d"] = cf_5d / ev_5d
    f["F2_05_resp_confirm_rate_10d"] = cf_10d / ev_10d
    f["F2_06_resp_confirm_streak"] = sm["confirm_streak"]
    f["F2_07_resp_neg_div_1d"] = nd_d
    f["F2_08_resp_neg_div_3d_sum"] = nd_3d
    f["F2_09_resp_neg_div_5d_sum"] = nd_5d
    f["F2_10_resp_neg_div_rate_10d"] = nd_10d / ev_10d
    f["F2_11_resp_hard_x_rel1d"] = np.log1p(m["hard_score_sum"]) * rel1d
    f["F2_12_resp_hard_x_amtsurge"] = np.log1p(m["hard_score_sum"]) * (amt_sg - 1.0)
    f["F2_13_resp_hard_x_spread"] = np.log1p(m["hard_score_sum"]) * spread
    h5_sum = s2._rolling_sum_causal(np.log1p(m["hard_score_sum"]), av, 5)
    r5_sum = s2._rolling_sum_causal(rel1d, av, 5)
    f["F2_14_resp_bull_to_price_eff_5d"] = r5_sum / np.maximum(h5_sum, 0.5)
    fade_d = (av[:, None] & (m["hard_cnt"] >= 1.0) & (rel1d < 0.0)).astype(np.float32)
    f["F2_15_resp_highopen_fade_5d"] = s2._rolling_sum_causal(fade_d, av, 5)
    f["F2_16_resp_hard_no_gain_div"] = np.where((m["hard_score_sum"] >= 3.0) & (rel1d <= 0.0), m["hard_score_sum"] * (-rel1d + 0.005), 0.0)
    f["F2_17_resp_confirm_minus_neg_5d"] = cf_5d - nd_5d
    f["F2_18_resp_confirm_minus_neg_10d"] = cf_10d - nd_10d
    va_d = (av[:, None] & (amt_sg >= 1.15) & (rel1d > 0.0) & (spread > 0.0)).astype(np.float32)
    f["F2_19_resp_vol_accept_ratio_5d"] = _causal_roll_mean(va_d, av, 5)
    f["F2_20_resp_stealth_hard_ratio"] = np.log1p(m["hard_score_sum"]) / (1.0 + np.maximum(z_all, 0.0))
    r10_sum = s2._rolling_sum_causal(rel1d, av, 10)
    h10_sum = s2._rolling_sum_causal(np.log1p(m["hard_score_sum"]), av, 10)
    f["F2_21_resp_news_elasticity_10d"] = r10_sum / np.maximum(h10_sum, 0.5)
    f["F2_22_resp_confirm_x_t2money"] = cf_3d * np.maximum(t2_mon - 40.0, 0.0)

    # Family 3: Information Fatigue & Decay Cycle (20)
    bd = sm["days_since_burst"]
    stk = sm["active_streak"]
    rep = sm["rep_ratio"]
    rep5 = _causal_roll_mean(rep, av, 5)
    ind3 = _causal_roll_mean(m["indep"], av, 3)
    ind10 = _causal_roll_mean(m["indep"], av, 10)
    q10 = _causal_roll_mean(qual, av, 10)
    q3 = _causal_roll_mean(qual, av, 3)
    resp_rate_3 = _causal_roll_mean(va_d, av, 3)
    resp_rate_10 = _causal_roll_mean(va_d, av, 10)
    f["F3_01_days_since_burst"] = bd
    f["F3_02_active_streak_days"] = stk
    f["F3_03_quiet_days_before_burst"] = sm["quiet_before"]
    f["F3_04_is_fresh_burst_d1_3"] = ((bd >= 1.0) & (bd <= 3.0)).astype(np.float32)
    f["F3_05_is_fatigue_zone_d8_30"] = ((bd >= 8.0) & (bd <= 30.0)).astype(np.float32)
    f["F3_06_repeat_ratio_1d"] = rep
    f["F3_07_repeat_ratio_5d_mean"] = rep5
    f["F3_08_repeat_accel_1d_vs_5d"] = rep - rep5
    f["F3_09_indep_accel_3d_vs_10d"] = ind3 / np.maximum(ind10, 0.25) - 1.0
    f["F3_10_hard_ratio_decay_3d_vs_10d"] = q3 - q10
    f["F3_11_marginal_resp_slope_5d"] = resp_rate_3 - resp_rate_10
    f["F3_12_burst_cum_indep_cnt"] = sm["burst_cum_indep"]
    f["F3_13_burst_cum_hard_cnt"] = sm["burst_cum_hard"]
    f["F3_14_burst_hard_share"] = sm["burst_cum_hard"] / np.maximum(sm["burst_cum_indep"], 1.0)
    f["F3_15_burst_cum_ret_so_far"] = sm["burst_cum_ret"]
    f["F3_16_fatigue_pressure_idx"] = bd * (1.0 - q3) / np.maximum(resp_rate_3 + 0.10, 0.10)
    f["F3_17_hype_without_new_num_3d"] = (s2._rolling_sum_causal(m["indep"], av, 3) >= 4.0).astype(np.float32) * (s2._rolling_sum_causal(m["hard_num_cnt"], av, 3) == 0).astype(np.float32)
    f["F3_18_first_burst_after_15d_quiet"] = ((bd == 1.0) & (sm["quiet_before"] >= 15.0)).astype(np.float32)
    s3_p = np.vstack([np.zeros((1, K), dtype=np.float32), sm["S_3d"][:-1]])
    f["F3_19_second_wave_reaccel"] = ((bd >= 5.0) & (sm["S_3d"] - s3_p > 0.25) & (m["hard_cnt"] >= 1.0)).astype(np.float32)
    f["F3_20_attention_halftime_ratio"] = sm["S_3d"] / np.maximum(sm["S_30d"], 0.05)

    # Family 4: Continuous State Machine (22)
    s10, s30, s3 = sm["S_10d"], sm["S_30d"], sm["S_3d"]
    s10_p1 = np.vstack([np.zeros((1, K), dtype=np.float32), s10[:-1]])
    s10_p3 = np.vstack([np.zeros((3, K), dtype=np.float32), s10[:-3]]) if T > 3 else np.zeros((T, K), dtype=np.float32)
    s10_d1 = s10 - s10_p1
    s10_d1_p = np.vstack([np.zeros((1, K), dtype=np.float32), s10_d1[:-1]])
    lc = sm["lifecycle_code"].astype(np.float32)
    f["F4_01_state_S3d"] = s3
    f["F4_02_state_S10d"] = s10
    f["F4_03_state_S30d"] = s30
    f["F4_04_state_S_hard_10d"] = sm["S_hard_10d"]
    f["F4_05_state_S_confirm_10d"] = sm["S_confirm_10d"]
    f["F4_06_state_S_negdiv_5d"] = sm["S_negdiv_5d"]
    f["F4_07_state_S3d_minus_S10d"] = s3 - s10
    f["F4_08_state_S10d_minus_S30d"] = s10 - s30
    f["F4_09_state_S3d_minus_S30d"] = s3 - s30
    f["F4_10_state_S3d_delta_1d"] = s3 - s3_p
    f["F4_11_state_S10d_delta_1d"] = s10_d1
    f["F4_12_state_S10d_delta_3d"] = s10 - s10_p3
    f["F4_13_state_S10d_accel"] = s10_d1 - s10_d1_p
    f["F4_14_state_S_hard_ratio"] = sm["S_hard_10d"] / np.maximum(s10, 0.05)
    f["F4_15_state_S_net_quality"] = sm["S_confirm_10d"] - sm["S_negdiv_5d"]
    f["F4_16_lifecycle_code"] = lc
    f["F4_17_is_state1_emerge"] = (lc == 1).astype(np.float32)
    f["F4_18_is_state2_burst"] = (lc == 2).astype(np.float32)
    f["F4_19_is_state3_relay"] = (lc == 3).astype(np.float32)
    f["F4_20_is_state4_fatigue"] = (lc == 4).astype(np.float32)
    f["F4_21_is_state5_break"] = (lc == 5).astype(np.float32)
    f["F4_22_state_transition_upgrade"] = sm["state_transition_upgrade"].astype(np.float32)
    # Family 5: Overseas Giants & Session Interaction (20)
    gm_u = m["giant_mask_or"]
    g_breadth = np.zeros((T, K), dtype=np.float32)
    for b in range(10):
        g_breadth += ((gm_u >> b) & 1).astype(np.float32)
    g3 = s2._rolling_sum_causal(m["giant_cnt"], av, 3)
    f["F5_01_giant_cnt_1d"] = m["giant_cnt"]
    f["F5_02_giant_z60"] = z_giant
    f["F5_03_giant_3d_sum"] = g3
    f["F5_04_giant_10d_sum"] = s2._rolling_sum_causal(m["giant_cnt"], av, 10)
    f["F5_05_nvidia_cnt_1d"] = m["nv_cnt"]
    f["F5_06_huawei_cnt_1d"] = m["hw_cnt"]
    f["F5_07_apple_tsmc_cnt_1d"] = m["app_tsmc_cnt"]
    f["F5_08_tesla_google_oai_cnt_1d"] = m["tsla_goog_oai_cnt"]
    f["F5_09_overseas_preopen_cnt"] = m["pre_os_preopen"]
    f["F5_10_overseas_non_trade_cnt"] = m["pre_os_nontrade"]
    f["F5_11_overseas_overnight_hard_cnt"] = m["pre_os_overnight_hard"]
    f["F5_12_overseas_intraday_cnt"] = m["os_intraday_cnt"]
    f["F5_13_overseas_postclose_cnt"] = m["os_postclose_cnt"]
    f["F5_14_overseas_preopen_z60"] = pz_os_pre
    f["F5_15_us_ret_1d_filled"] = us_r
    f["F5_16_us_ret_x_giant_1d"] = us_r * np.log1p(m["os_giant_cnt"])
    f["F5_17_us_decouple_x_hard_1d"] = us_dec * np.log1p(m["hard_score_sum"])
    f["F5_18_us_up_a_down_catchup"] = ((us_r > 0.015) & (rel1d < 0.0) & (g3 >= 1.0)).astype(np.float32) * us_r
    f["F5_19_giant_plus_order_1d"] = m["giant_plus_ord_cnt"]
    f["F5_20_giant_breadth_ratio"] = g_breadth / 10.0

    # Family 6: Earnings & Big-Number Catalysts (20)
    net_surp = m["earn_beat_cnt"] - m["earn_miss_cnt"]
    ind5 = np.maximum(s2._rolling_sum_causal(m["indep"], av, 5), 1.0)
    big_num5 = s2._rolling_sum_causal(m["ord_5yi_cnt"] + m["earn_hi30_cnt"] + m["hike_10_cnt"], av, 5)
    f["F6_01_earn_post_cnt_1d"] = m["earn_cnt"]
    f["F6_02_earn_beat_cnt_1d"] = m["earn_beat_cnt"]
    f["F6_03_earn_miss_cnt_1d"] = m["earn_miss_cnt"]
    f["F6_04_earn_net_surprise_1d"] = net_surp
    f["F6_05_earn_net_surprise_5d"] = s2._rolling_sum_causal(net_surp, av, 5)
    f["F6_06_earn_net_surprise_10d"] = s2._rolling_sum_causal(net_surp, av, 10)
    f["F6_07_earn_max_yoy_pct_1d"] = m["earn_yoy_max"]
    ey3 = s2._rolling_sum_causal(m["earn_yoy_sum"], av, 3) / np.maximum(s2._rolling_sum_causal(m["earn_yoy_cnt"], av, 3), 1.0)
    f["F6_08_earn_mean_yoy_pct_3d"] = ey3
    f["F6_09_earn_high_growth_30_cnt_5d"] = s2._rolling_sum_causal(m["earn_hi30_cnt"], av, 5)
    f["F6_10_earn_explosive_100_cnt_5d"] = s2._rolling_sum_causal(m["earn_hi100_cnt"], av, 5)
    f["F6_11_earn_beat_z60"] = z_beat
    f["F6_12_order_big5yi_5d"] = s2._rolling_sum_causal(m["ord_5yi_cnt"], av, 5)
    f["F6_13_order_big20yi_5d"] = s2._rolling_sum_causal(m["ord_20yi_cnt"], av, 5)
    f["F6_14_order_amt_log_5d"] = s2._rolling_sum_causal(m["ord_log_sum"], av, 5)
    f["F6_15_order_amt_z60"] = z_ord
    f["F6_16_hike_big10pct_5d"] = s2._rolling_sum_causal(m["hike_10_cnt"], av, 5)
    f["F6_17_hike_big30pct_5d"] = s2._rolling_sum_causal(m["hike_30_cnt"], av, 5)
    f["F6_18_earn_beat_x_confirm"] = m["earn_beat_cnt"] * cf_d
    f["F6_19_earn_miss_x_neg_div"] = m["earn_miss_cnt"] * np.maximum(nd_d, (rel1d < -0.005).astype(np.float32))
    f["F6_20_big_num_density_5d"] = big_num5 / ind5
    # Family 7: Channel Synergy & Lead-Lag (20)
    z_min_p1 = np.vstack([np.zeros((1, K), dtype=np.float32), z_min[:-1]])
    z_min_p2 = np.vstack([np.zeros((2, K), dtype=np.float32), z_min[:-2]]) if T > 2 else np.zeros((T, K), dtype=np.float32)
    ch_br = (
        (m["min_cnt"] >= 1.0).astype(np.float32)
        + (m["brk_cnt"] >= 1.0).astype(np.float32)
        + (m["fl_hard_cnt"] >= 1.0).astype(np.float32)
        + (m["ocr_hard_cnt"] >= 1.0).astype(np.float32)
    )
    ocr_h5 = s2._rolling_sum_causal(m["ocr_hard_cnt"], av, 5)
    ocr_tot5 = np.maximum(s2._rolling_sum_causal(m["ocr_hard_cnt"] + m["ocr_nonum_cnt"], av, 5), 1.0)
    gr_pulse = av[:, None] & (m["hike_grassroots_cnt"] >= 1.0)
    f["F7_01_min_z60"] = z_min
    f["F7_02_brk_z60"] = z_brk
    f["F7_03_dual_sync_min_brk_1d"] = np.minimum(z_min, z_brk)
    f["F7_04_dual_sync_hard_1d"] = ((m["min_cnt"] >= 1.0) & (m["brk_cnt"] >= 1.0)).astype(np.float32) * np.log1p(m["hard_score_sum"])
    f["F7_05_info_lead_gap_1d"] = z_min - z_brk
    f["F7_06_min_before_brk_3d"] = np.maximum(z_min_p1, z_min_p2) * np.maximum(z_brk, 0.0)
    f["F7_07_ocr_hard_num_cnt_1d"] = m["ocr_hard_cnt"]
    f["F7_08_ocr_no_num_cnt_1d"] = m["ocr_nonum_cnt"]
    f["F7_09_ocr_hard_ratio_5d"] = ocr_h5 / ocr_tot5
    f["F7_10_flash_hard_cnt_1d"] = m["fl_hard_cnt"]
    f["F7_11_flash_fluff_cnt_1d"] = m["fl_fluff_cnt"]
    f["F7_12_file_report_hard_cnt_1d"] = m["file_hard_cnt"]
    f["F7_13_grassroots_hike_waves_10d"] = s2._indep_waves_10d(gr_pulse, min_gap=2).astype(np.float32)
    f["F7_14_channel_breadth_1d"] = ch_br
    f["F7_15_channel_synergy_5d"] = _causal_roll_mean(ch_br, av, 5)
    f["F7_16_preopen_min_brk_sync"] = np.minimum(m["pre_min"], m["pre_brk"])
    f["F7_17_preopen_hard_vs_eod_shift"] = m["pre_hard_score"] - _causal_prior_mean(m["pre_hard_score"], pre_avail, 20, 0.5)
    f["F7_18_zsxq_vs_t2_flash_lead"] = z_hard - t2_fl_z
    f["F7_19_zsxq_vs_t2_broker_lead"] = z_brk - t2_br_z
    f["F7_20_zsxq_vs_ir_synergy"] = z_hard * t2_ir_z

    # Family 8: Money-Info Interaction & Crowding/Risk (22)
    tot_ind = np.maximum(m["indep"].sum(axis=1, keepdims=True), 1.0)
    tot_hrd = np.maximum(m["hard_score_sum"].sum(axis=1, keepdims=True), 1.0)
    eod_sov = m["indep"] / tot_ind * 100.0
    hrd_sov = m["hard_score_sum"] / tot_hrd * 100.0
    hrd_sov_p5 = np.vstack([np.zeros((5, K), dtype=np.float32), hrd_sov[:-5]]) if T > 5 else np.zeros((T, K), dtype=np.float32)
    t2_mon_z = _cs_zscore(t2_mon)
    lhb_5d = s2._rolling_sum_causal(lhb_net, av, 5)
    rk_5d = s2._rolling_sum_causal(m["risk_cnt"], av, 5)
    f["F8_01_hard_sov_pct"] = hrd_sov
    f["F8_02_hard_sov_5d_chg"] = hrd_sov - hrd_sov_p5
    f["F8_03_sov_crowding_excess"] = eod_sov - hrd_sov
    f["F8_04_hard_x_t2_money"] = np.log1p(m["hard_score_sum"]) * t2_mon_z
    f["F8_05_hard_x_amt_share_2d"] = np.log1p(m["hard_score_sum"]) * amt_sh2 * 100.0
    f["F8_06_hard_x_rel_spread_2d"] = np.log1p(m["hard_score_sum"]) * r_spr2
    f["F8_07_hard_x_big_core_net"] = np.log1p(m["hard_score_sum"]) * big_net
    f["F8_08_S10d_x_t2_money"] = s10 * t2_mon_z
    f["F8_09_S3d_x_amt_surge"] = s3 * (amt_sg - 1.0)
    f["F8_10_stealth_money_plus_hard"] = t2_mon_z * (1.0 / (1.0 + np.maximum(z_all, 0.0))) * (1.0 + sm["S_hard_10d"])
    f["F8_11_lhb_inst_x_hard_5d"] = lhb_5d * sm["S_hard_10d"]
    f["F8_12_margin_net_x_hard"] = mg_net * np.log1p(m["hard_score_sum"])
    f["F8_13_diffusion_relay_x_S10d"] = dif_r * s10
    f["F8_14_stock_risk_density_1d"] = m["risk_cnt"]
    f["F8_15_stock_risk_5d_sum"] = rk_5d
    f["F8_16_earn_miss_plus_risk_5d"] = s2._rolling_sum_causal(m["earn_miss_cnt"] + m["risk_cnt"], av, 5)
    f["F8_17_overheat_crowding_trap"] = np.maximum(z_all, 0.0) * np.maximum(ex10, 0.0) * (1.0 - qual)
    f["F8_18_money_lead_minus_hype"] = t2_mon_z - z_all
    f["F8_19_rot_vel_x_burst"] = rot_v * s3
    f["F8_20_yizi_crowding_x_hype"] = yizi_s * np.maximum(z_all, 0.0)
    f["F8_21_S_confirm_x_rel_strength_2d"] = sm["S_confirm_10d"] * rel2d * 100.0
    f["F8_22_composite_v2_alpha_score"] = (
        0.30 * _cs_zscore(sm["S_hard_10d"])
        + 0.25 * _cs_zscore(sm["S_confirm_10d"])
        + 0.20 * _cs_zscore(f["F8_04_hard_x_t2_money"])
        + 0.15 * _cs_zscore(f["F7_03_dual_sync_min_brk_1d"])
        - 0.20 * _cs_zscore(f["F3_16_fatigue_pressure_idx"])
        - 0.25 * _cs_zscore(sm["S_negdiv_5d"])
    )
    return {k: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32) for k, v in f.items()}
def _finalize_layer_df(
    layer: str,
    ids: list[str],
    names: list[str],
    m: dict[str, np.ndarray],
    t2_df: pd.DataFrame,
    cal: list[str],
    eod_avail: np.ndarray,
    pre_avail: np.ndarray,
) -> pd.DataFrame:
    T, K = len(cal), len(ids)
    t2_mats = _load_t2_layer_mats(t2_df, layer, ids, cal)
    sm = _run_layer_state_machine(m, t2_mats, eod_avail)
    factors = _build_168_factors(m, sm, t2_mats, eod_avail, pre_avail)

    t_idx = np.repeat(np.arange(T, dtype=np.int32), K)
    k_idx = np.tile(np.arange(K, dtype=np.int32), T)
    cal_arr = np.array(cal, dtype=object)
    lc_flat = sm["lifecycle_code"].ravel()
    data: dict[str, object] = {
        "trade_date": cal_arr[t_idx],
        "theme_layer": layer,
        "theme_id": np.array(ids, dtype=object)[k_idx],
        "theme_name": np.array(names, dtype=object)[k_idx],
        "eod_avail_flag": np.repeat(eod_avail.astype(np.int8), K),
        "preopen_avail_flag": np.repeat(pre_avail.astype(np.int8), K),
        "lifecycle_state": np.array([LIFECYCLE_LABELS[int(x)] for x in lc_flat], dtype=object),
        "sm_S_3d": np.round(sm["S_3d"].ravel(), 4).astype(np.float32),
        "sm_S_10d": np.round(sm["S_10d"].ravel(), 4).astype(np.float32),
        "sm_S_30d": np.round(sm["S_30d"].ravel(), 4).astype(np.float32),
        "sm_S_hard_10d": np.round(sm["S_hard_10d"].ravel(), 4).astype(np.float32),
        "sm_S_confirm_10d": np.round(sm["S_confirm_10d"].ravel(), 4).astype(np.float32),
        "sm_S_negdiv_5d": np.round(sm["S_negdiv_5d"].ravel(), 4).astype(np.float32),
        "sm_days_since_burst": sm["days_since_burst"].ravel().astype(np.int16),
        "sm_active_streak": sm["active_streak"].ravel().astype(np.int16),
        "sm_lifecycle_code": lc_flat.astype(np.int8),
        "sm_state_upgrade": sm["state_transition_upgrade"].ravel().astype(np.int8),
        "sm_confirm_day": sm["confirm_d"].ravel().astype(np.int8),
        "sm_neg_div_day": sm["neg_div_d"].ravel().astype(np.int8),
    }
    for fname, arr in factors.items():
        data[fname] = np.round(arr.ravel(), 5).astype(np.float32)
    return pd.DataFrame(data)


def build_v2_feature_store(cutoff: str, out_pq: Path) -> dict:
    t0 = time.time()
    cal_all = zc.load_trading_calendar("2026-12-04")
    cal = [d for d in cal_all if "2025-02-13" <= d <= cutoff]
    T = len(cal)

    t1_codes = pq.read_table(
        zc.TABLE1_PQ, columns=["code6"], filters=[("date", ">=", "2025-02-13"), ("date", "<=", cutoff)]
    ).column("code6").unique().to_pylist()
    codes = sorted(str(c).zfill(6) for c in t1_codes)

    t2_df = pd.read_parquet(
        zc.TABLE2_PQ,
        columns=["trade_date", "theme_layer", "theme_id", "theme_name"] + T2_CAUSAL_COLS,
        filters=[("trade_date", ">=", "2025-02-13"), ("trade_date", "<=", cutoff)],
    )
    sw2_list = sorted(t2_df[t2_df["theme_layer"] == "SW2"]["theme_name"].astype(str).unique().tolist())
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sub_names = [x[1] for x in td.SUB_THEME_DEFS]

    df_raw = pd.read_parquet(zv2.V1_DIR / "_cleaned_zsxq_pit.parquet")
    df_z = df_raw[
        (df_raw["date"] <= cutoff) & (df_raw["eod_trade_date"] <= cutoff)
        & (~df_raw["is_empty_or_ad"]) & (~df_raw["is_recap"])
    ].reset_index(drop=True)
    del df_raw
    gc.collect()

    feats = zv2.parse_post_hard_features(df_z)
    ti_eod, ti_pre, sw2_out, sub_out, _ = zv2.map_posts_to_themes(
        df_z, cal, codes, sw2_list, sub_ids, cutoff
    )
    m_sw2, m_sub = _populate_daily_mats(df_z, feats, ti_eod, ti_pre, sw2_out, sub_out, T, len(sw2_list), len(sub_ids))
    del df_z, feats, sw2_out, sub_out
    gc.collect()

    eod_avail = np.array([d < "2026-12-04" for d in cal], dtype=bool)
    pre_avail = np.ones(T, dtype=bool)
    df_sw2 = _finalize_layer_df("SW2", sw2_list, sw2_list, m_sw2, t2_df, cal, eod_avail, pre_avail)
    df_sub = _finalize_layer_df("SUB_THEME", sub_ids, sub_names, m_sub, t2_df, cal, eod_avail, pre_avail)
    df_all = pd.concat([df_sw2, df_sub], ignore_index=True).sort_values(
        ["trade_date", "theme_layer", "theme_id"]
    ).reset_index(drop=True)

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_pq.with_suffix(".parquet.tmp")
    df_all.to_parquet(tmp_p, index=False, compression="zstd")
    os.replace(tmp_p, out_pq)

    n_factors = sum(1 for c in df_all.columns if c.startswith(("F1_", "F2_", "F3_", "F4_", "F5_", "F6_", "F7_", "F8_")))
    lc_dist = df_all[df_all["eod_avail_flag"] == 1]["lifecycle_state"].value_counts().to_dict()
    return {
        "cutoff": cutoff, "trading_days": T, "cal_max": cal[-1],
        "rows": int(len(df_all)), "cols": int(len(df_all.columns)),
        "n_factors": int(n_factors), "lifecycle_dist": lc_dist,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-12-04")
    ap.add_argument("--verify-trunc", default="2026-02-28")
    args = ap.parse_args()

    all168_pq = zv2.V2_DIR / "_v2_all168_pit.parquet"
    meta_full = build_v2_feature_store(args.cutoff, all168_pq)
    print("[FULL 168]", json.dumps(meta_full, ensure_ascii=False), flush=True)

    if args.verify_trunc:
        trunc_pq = zv2.V2_DIR / f"_trunc_{args.verify_trunc}_all168.parquet"
        meta_tr = build_v2_feature_store(args.verify_trunc, trunc_pq)
        diff_res = s2._diff_panels(all168_pq, trunc_pq, ["trade_date", "theme_layer", "theme_id"], args.verify_trunc)
        # Keep trunc_pq briefly? Wait: we will also verify final Top30 permanent table in Step 3, or save diff here!
        trunc_pq.unlink(missing_ok=True)
        audit = {"full": meta_full, "trunc": meta_tr, "diff_all168": diff_res}
        (zv2.V2_DIR / "trunc_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[TRUNC AUDIT]", json.dumps(diff_res, ensure_ascii=False), flush=True)
        assert diff_res["pass"], f"Zero-leakage truncation check FAILED: {diff_res}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

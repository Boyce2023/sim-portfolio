#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w2_features.py — Strictly PIT (<= sig_date, <= cutoff) Wave 2 features (W2A/W2B/W2C)."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from l46_w2_common import build_causal_indices, build_wave1_features, gt_ma, hyst, pwl

EXCL_SW2 = frozenset({
    "国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ",
    "油气开采Ⅱ", "煤炭开采", "炼化及贸易", "焦炭Ⅱ",
})


def compute_core_leader_thermometer(px: dict[str, Any], ctx43: dict[str, Any], top_n: int = 50) -> dict[str, np.ndarray]:
    """Strictly causal PIT daily thermometer from Top-N 20d avg turnover non-bank/oil-coal stocks."""
    T, N = int(px["T"]), int(px["N"])
    ht, ac, amt = px["ht"], px["ac_ff"], px["amt_yi"]
    sw2_m, sw2_list = ctx43["stock_sw2"], ctx43["sw2_list"]
    excl_ks = np.array([i for i, s in enumerate(sw2_list) if str(s) in EXCL_SW2], dtype=np.int32)

    amt20 = pd.DataFrame(np.where(ht, amt, 0.0)).rolling(20, min_periods=5).mean().to_numpy(np.float32)
    ac_clean = np.where(ht & (ac > 0), ac, np.nan)
    ma20 = pd.DataFrame(ac_clean).rolling(20, min_periods=10).mean().to_numpy(np.float32)
    r20 = np.full((T, N), np.nan, dtype=np.float32)
    r20[20:] = ac_clean[20:] / np.maximum(ac_clean[:-20], 1e-6) - 1.0
    r5 = np.full((T, N), np.nan, dtype=np.float32)
    r5[5:] = ac_clean[5:] / np.maximum(ac_clean[:-5], 1e-6) - 1.0

    t4_mat = ctx43["t4"]
    top3_t4 = np.sort(t4_mat, axis=1)[:, -3:].mean(axis=1).astype(np.float32)
    max_t4 = np.max(t4_mat, axis=1).astype(np.float32)

    med_r20 = np.zeros(T, dtype=np.float32)
    med_r5 = np.zeros(T, dtype=np.float32)
    pct_ma20 = np.zeros(T, dtype=np.float32)
    for t in range(20, T):
        sk = sw2_m[t]
        is_ex = np.isin(sk, excl_ks)
        ok = ht[t] & (~px["is_st"][t]) & (~is_ex) & (amt20[t] > 0) & np.isfinite(r20[t]) & np.isfinite(ma20[t])
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        sel = idx[np.argpartition(amt20[t, idx], -top_n)[-top_n:]] if len(idx) > top_n else idx
        med_r20[t] = float(np.median(r20[t, sel]))
        r5_s = r5[t, sel]
        med_r5[t] = float(np.nanmedian(r5_s)) if np.isfinite(r5_s).any() else 0.0
        pct_ma20[t] = float(np.mean(ac_clean[t, sel] > ma20[t, sel]))

    return {"med_r20": med_r20, "med_r5": med_r5, "pct_ma20": pct_ma20, "top3_t4": top3_t4, "max_t4": max_t4}


def compute_60d_wave_features(px: dict[str, Any], df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Strictly causal (<= sig_ti) 60d wave-1 vs wave-2 features."""
    T, N = int(px["T"]), int(px["N"])
    ht, ac = px["ht"], px["ac_ff"]
    ac_c = np.where(ht & (ac > 0), ac, np.nan)
    r20 = np.full((T, N), np.nan, dtype=np.float32)
    r20[20:] = ac_c[20:] / np.maximum(ac_c[:-20], 1e-6) - 1.0

    s_ac = pd.DataFrame(ac_c)
    pk60 = s_ac.rolling(60, min_periods=10).max().to_numpy(np.float32)
    prior_max_r20 = pd.DataFrame(r20).shift(10).rolling(50, min_periods=5).max().fillna(0.0).to_numpy(np.float32)
    pk_prior = s_ac.shift(10).rolling(50, min_periods=5).max().to_numpy(np.float32)
    mn_prior = s_ac.shift(10).rolling(70, min_periods=10).min().to_numpy(np.float32)
    prior_wave_amp = np.where(mn_prior > 0, pk_prior / mn_prior - 1.0, 0.0).astype(np.float32)
    dd_pk60 = np.where(pk60 > 0, ac_c / pk60 - 1.0, 0.0).astype(np.float32)

    ti = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)
    jj = df["j"].to_numpy(np.int32)
    return {
        "prior_max_r20": np.nan_to_num(prior_max_r20[ti, jj], nan=0.0),
        "prior_wave_amp": np.nan_to_num(prior_wave_amp[ti, jj], nan=0.0),
        "dd_pk60": np.nan_to_num(dd_pk60[ti, jj], nan=0.0),
    }


def build_wave2_features(b: dict[str, Any], cutoff: str, include_w1: bool = True) -> dict[str, Any]:
    """Build strictly PIT Wave 2 features (W2A/W2B/W2C) + optional Wave 1 features."""
    t0 = time.time()
    px, df, ctx43, feat = b["px"], b["df"], b["ctx43"], b["feat"]
    T = int(px["T"])
    ti = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)

    th50 = compute_core_leader_thermometer(px, ctx43, 50)
    th80 = compute_core_leader_thermometer(px, ctx43, 80)
    w60 = compute_60d_wave_features(px, df)

    c300, _, idx20 = build_causal_indices(px)
    c300_ma60 = pd.Series(c300).rolling(60, min_periods=30).mean().to_numpy(np.float32)
    c300_dd120 = (c300 / pd.Series(c300).rolling(120, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    c300_r20 = pd.Series(c300).pct_change(20).fillna(0.0).to_numpy(np.float32)
    reg_dual = hyst(gt_ma(c300, 60) | gt_ma(idx20, 60), 3, 3) & (
        gt_ma(c300, 10) | gt_ma(idx20, 10)
        | (pd.Series(c300).pct_change(5).fillna(0.0).to_numpy() > 0)
        | (pd.Series(idx20).pct_change(5).fillna(0.0).to_numpy() > 0)
    )
    c3_lag = (c300 <= c300_ma60) | (~reg_dual)

    def _a(c: str, d: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(d))

    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    lasa, lasa5, fc, abps = _a("lhb_lasa_buy_pct"), _a("lhb_lasa_5d_max"), _a("fund_cnt"), _a("stk_amt_mkt_bps")
    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + _a("climax_mine") * -9.0 + _a("t2_any_brk") * -3.5 + pwl(_a("pol_crack_5d"), [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = (
        pwl(_a("stk_lhb_inst_to_amt"), [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0])
        + pwl(_a("stk_lhb_inst_10d_to_amt20"), [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])
    )
    rcnt = b["rc0"]
    res_bon = np.where(rcnt >= 4, 9.0, np.where(rcnt == 3, 6.0, np.where(rcnt == 2, 3.0, 0.0)))

    # W2A: SG_Recov candidate mask & base score (without offset)
    anti_ovh = (w60["dd_pk60"] >= -0.05) | (w60["prior_wave_amp"] < 0.40)
    r20, r60 = _a("ret_20d"), _a("ret_60d")
    sw2_r20, t2_sw2_t4 = _a("sw2_r20"), _a("t2_sw2_t4")
    rk1, rk20 = _a("intra_sw2_rk_r1", 0.5), _a("intra_sw2_rk_r20", 0.5)
    avm20, rturn = _a("stk_amt_vs_ma20", 1.0), _a("real_turn")
    dma20, dma60, ret = _a("dist_ma20"), _a("dist_ma60"), _a("ret")
    sg_rec_elig = (
        (_a("in_w8") == 1) & safe & (abps >= 4.5) & (abps <= 95.0) & (fc >= 10.0) & anti_ovh
        & (rk20 >= 0.82) & (rk1 >= 0.84) & (r20 >= 0.15) & (r20 <= 0.48) & (r60 <= 0.28)
        & (sw2_r20 >= 0.06) & (sw2_r20 <= 0.30) & (t2_sw2_t4 >= 45.0)
        & (ret >= 0.035) & (ret <= 0.165) & (_a("is_zt") == 0)
        & (avm20 >= 1.10) & (avm20 <= 2.80) & (rturn <= 25.0) & (dma20 >= 0.02) & (dma60 <= 0.35)
    )
    sc_sg_rec_raw = (
        pwl(_a("brk_180d"), [0.45, 0.70, 0.90, 1.00], [6.0, 14.0, 18.0, 22.0])
        + pwl(sw2_r20, [0.06, 0.14, 0.25], [10.0, 18.0, 24.0])
        + pwl(r20, [0.15, 0.25, 0.38, 0.48], [10.0, 16.0, 14.0, 6.0])
        + pwl(dma60, [-0.20, 0.02, 0.18, 0.35], [10.0, 14.0, 8.0, 0.0])
        + pwl(rturn, [3.0, 9.0, 16.0, 25.0], [10.0, 10.0, 2.0, -8.0])
        + pwl(_a("t2_bsub_ext_zt_sh"), [0.0, 0.04, 0.10], [0.0, 8.0, 14.0])
        + pwl(t2_sw2_t4, [45.0, 60.0, 75.0], [8.0, 14.0, 20.0])
        + pwl(_a("mkt_zt20_cnt"), [4.0, 12.0, 24.0], [0.0, 4.0, 8.0])
        + _a("is_20cm") * 12.0 + inst_bonus * 0.6 + demine + res_bon
    ).astype(np.float32)

    # W2A literal ROT unlock raw score (when reg_dual == False)
    sw_r20_p, sw_dd, b180, rt20 = _a("sw2_pct_r20", 0.5), _a("sw2_dd120"), _a("brk_180d"), _a("real_turn_20d", 99.0)
    fyl, c3_dd, ew_dd = _a("fund_yoy_log"), _a("csi300_dd120"), _a("ew_dd20")
    rot_noreg_elig = (
        safe & (~reg_dual[ti]) & (_a("is_zt") == 0) & (_a("listed_days") >= 60.0)
        & (abps >= 2.0) & (abps <= 40.0) & (dma20 >= -0.01) & (dma60 <= 0.22)
        & (b180 >= 0.84) & (rt20 <= 7.5) & (ret >= -0.025) & (ret <= 0.085)
    )
    sc_rot_noreg = np.where(
        rot_noreg_elig,
        pwl(sw_r20_p, [0.20, 0.60, 0.88, 1.00], [0.0, 8.0, 11.0, 8.0])
        + pwl(-sw_dd, [0.0, 0.05, 0.14, 0.24], [0.0, 6.0, 12.0, 15.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [0.0, 8.0, 16.0, 22.0])
        + pwl(rt20, [1.0, 3.0, 5.2, 7.5], [22.0, 18.0, 7.0, -4.0])
        + pwl(dma60, [-0.04, 0.06, 0.14, 0.22], [16.0, 14.0, 6.0, -2.0])
        + pwl(r60, [-0.05, 0.08, 0.22, 0.45], [14.0, 10.0, 2.0, -8.0])
        + pwl(fyl, [-0.3, 0.0, 0.4, 1.2], [-2.0, 2.0, 6.0, 8.0])
        + pwl(-c3_dd, [0.0, 0.06, 0.14], [0.0, 8.0, 14.0])
        + pwl(ew_dd, [-0.06, -0.025, 0.0], [-4.0, 6.0, 2.0]) + inst_bonus * 0.7 + demine - 2.0
        + 0.8 * b["extras"]["rot_sp_clean"] + res_bon,
        -1e9,
    ).astype(np.float32)

    w1 = build_wave1_features(b, cutoff) if include_w1 else {}
    print(f"[Wave2Features] Built strictly PIT W2A/W2B/W2C in {time.time()-t0:.2f}s (cutoff={cutoff}).")
    return {
        "T": T, "ti": ti, "w1": w1,
        "th50": th50, "th80": th80,
        "c300_dd120": c300_dd120, "c300_r20": c300_r20, "c3_lag": c3_lag, "reg_dual": reg_dual,
        "sg_rec_elig": sg_rec_elig, "sc_sg_rec_raw": sc_sg_rec_raw, "sc_rot_noreg": sc_rot_noreg,
        "prior_wave_amp": w60["prior_wave_amp"], "prior_max_r20": w60["prior_max_r20"], "dd_pk60": w60["dd_pk60"],
        "rk20": rk20, "fc": fc, "rt20": rt20, "avm20": avm20, "r20": r20,
    }

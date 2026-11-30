#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 2 Worker for S3 (主升浪): Cross-Learning Ablation strictly locked on 2021-2024 -> blind 2025-2026.
Tests:
  - S3_V21_BASE
  - S3_LEARN_INST_FLOOR (sw2_inst_lead3_t1 >= 0.0 hard floor)
  - S3_LEARN_S2_STREAK_GUARD (penalize overheated top3_streak_days_t1 >= 3 from S2, uncapped -12)
  - S3_LEARN_S2_STREAK_GUARD_S2RULE (replace S3 R10 sk>0 with S2's uncapped top3_streak_days_t1 >=1:-6 / >=3:-12)
  - S3_LEARN_S2_PM_HEAVY (R9 heavy penalty -24/-10 vs INST_CAP8)
  - S3_LEARN_POL_BOOST (+6 when llm_is_hard_action_rescue_5d > 0 or S1_EOD_ge60_w > 0)
  - S3_LEARN_COMBO (strictly combines 2021-2024 winners only)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common_v3p1 as cm  # noqa: E402

SIM = cm.SIM
V2_ROOT = cm.V2_ROOT
COMMON_DIR = SIM / "backtests_astock/astock_beta_v1/common"
for _p in (str(V2_ROOT / "s3_maintrend_card_v21"), str(V2_ROOT / "s3_maintrend_card"), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s3_v21_data as d21  # noqa: E402
import s3_v21_engine as eng  # noqa: E402


def _load_streak_t1(dates: np.ndarray, sw2_names: list[str], cutoff: str) -> np.ndarray:
    d2i = {str(d): i for i, d in enumerate(dates)}
    s2i = {str(nm): i for i, nm in enumerate(sw2_names)}
    mat = np.zeros((len(dates), len(sw2_names)), dtype=np.float32)
    ih = pd.read_parquet(cm.HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "top3_streak_days_t1"])
    ih["d"] = ih["trade_date"].astype(str).str[:10]
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= str(dates[0])) & (ih["d"] <= cutoff)]
    for r in ih.itertuples(index=False):
        ti = d2i.get(str(r.d), -1)
        ki = s2i.get(str(r.theme_name), -1)
        if ti >= 0 and ki >= 0 and pd.notna(r.top3_streak_days_t1):
            mat[ti, ki] = float(r.top3_streak_days_t1)
    return mat


def _score_s3_day_vec(env: d21.S3V21Env, k2_strk_t1: np.ndarray, t: int, cfg: dict) -> list[dict]:
    ht = np.asarray(env.nf["has_trade"][t], dtype=bool)
    tr = np.asarray(env.nf["tradable_T"][t], dtype=bool)
    st = np.asarray(env.nf["is_st"][t], dtype=bool)
    gv = np.asarray(env.nf["gov_block"][t], dtype=bool)
    dl = np.asarray(env.nf["days_listed"][t], dtype=np.int32)
    cr = np.asarray(env.nf["close_raw"][t], dtype=np.float64)
    a20 = np.asarray(env.nf["amt20_yi"][t], dtype=np.float64)
    sw2_t = np.asarray(env.nf["sw2"][t], dtype=np.int32)
    sw3_t = np.asarray(env.nf["sw3"][t], dtype=np.int32)

    elig = ht & tr & (~st) & (~gv) & (dl >= eng.LOCKED_MIN_DL) & (cr >= 1.2) & (a20 >= 2.0) & env.non_bj
    in_sec = np.zeros(env.N, dtype=bool)
    ok2 = (sw2_t >= 0) & (sw2_t < env.K2)
    in_sec[ok2] = env.sw2_v21_ok[t, sw2_t[ok2]]
    ok3 = (sw3_t >= 0) & (sw3_t < env.K3)
    in_sec[ok3] |= env.sw3_v21_ok[t, sw3_t[ok3]]
    elig &= in_sec

    il_all = np.full(env.N, np.nan, dtype=np.float64)
    il_all[ok2] = env.k2_inst3_t1[t, sw2_t[ok2]]
    if cfg.get("inst_floor", False):
        elig &= np.isfinite(il_all) & (il_all >= 0.0)

    cjs = np.flatnonzero(elig)
    if not len(cjs):
        return []

    def _f(arr_row) -> np.ndarray:
        v = np.asarray(arr_row[cjs], dtype=np.float64)
        return np.where(np.isfinite(v), v, 0.0)

    p18 = np.asarray(env.ex["pos180"][t, cjs], dtype=np.float64)
    bk18 = np.asarray(env.ex["brk180"][t, cjs], dtype=np.float64)
    rlv = _f(env.nf["retail_lag_pct"][t])
    fin18 = np.isfinite(bk18) & np.isfinite(p18)
    r1_pt = np.zeros(len(cjs), dtype=np.int16)
    r1_pt[fin18 & (p18 < 0.45)] = 4
    r1_pt[fin18 & (p18 >= 0.55) & (p18 <= 0.88)] = 7
    r1_pt[fin18 & (bk18 >= 0.88) & (p18 <= 0.92)] = 10
    r1_pt[fin18 & (p18 > 0.92) & (rlv >= 0.70)] -= 10

    i20 = np.asarray(env.nf["f_intra_sw2_r20"][t, cjs], dtype=np.float64)
    i60 = np.asarray(env.nf["f_intra_sw2_r60"][t, cjs], dtype=np.float64)
    amv = a20[cjs]
    r2_pt = np.zeros(len(cjs), dtype=np.int16)
    fi20 = np.isfinite(i20)
    r2_pt[fi20 & (i20 < 0.45)] = -4
    r2_pt[fi20 & (i20 >= 0.65)] = 5
    r2_pt[fi20 & (i20 >= 0.85)] = 8
    r2_pt[np.isfinite(i60) & (i60 >= 0.75)] += 4
    r2_pt[(amv >= 4.0) & (amv < 8.0)] += 3
    r2_pt[amv >= 8.0] += 5

    ac_v = np.asarray(env.nf["adj_close"][t, cjs], dtype=np.float64)
    m20_v = np.asarray(env.nf["ma20"][t, cjs], dtype=np.float64)
    m60_v = np.asarray(env.nf["ma60"][t, cjs], dtype=np.float64)
    sl_v = np.asarray(env.nf["ma20_slope5"][t, cjs], dtype=np.float64)
    vw_v = _f(env.v6_row("f_vwap_support_rate_s20", t))
    ab20 = np.isfinite(m20_v) & (ac_v > m20_v)
    bull = ab20 & np.isfinite(m60_v) & np.isfinite(sl_v) & (m60_v < m20_v) & (sl_v > 0)
    r3_pt = np.where(bull, 8, np.where(~ab20, -14, 0)).astype(np.int16) + np.where(vw_v >= 0.76, 6, 0).astype(np.int16)

    il = il_all[cjs]
    fin_il = np.isfinite(il)
    r4_pt = np.full(len(cjs), -5, dtype=np.int16)
    r4_pt[fin_il & (il < -0.20)] = -14
    r4_pt[fin_il & (il > 0.0)] = 5
    r4_pt[fin_il & (il >= 0.50)] = 10

    bf_v = _f(env.v6_row("a_br_first_cov_s30", t))
    ip95 = _f(env.nf["ind_rep_p95"][t])
    r5_pt = np.where(bf_v >= 0.90, 8, np.where(bf_v >= 0.46, 5, 0)).astype(np.int16) - np.where(ip95 >= 1.0, 8, 0).astype(np.int16)

    ub60 = np.asarray(env.ex["us_bkt60"][t, cjs], dtype=np.float64)
    ub20 = np.asarray(env.nf["f_us_bkt_r20"][t, cjs], dtype=np.float64)
    us60 = np.asarray(env.ex["us_scis60"][t, cjs], dtype=np.float64)
    ub60_f = np.where(np.isfinite(ub60), ub60, -9.0)
    ub20_f = np.where(np.isfinite(ub20), ub20, -9.0)
    us60_f = np.where(np.isfinite(us60), us60, -9.0)
    r6_pt = np.zeros(len(cjs), dtype=np.int16)
    m_ub60 = ub60_f >= 0.10
    m_ub20 = (~m_ub60) & (ub20_f >= 0.04)
    m_ubneg = (~m_ub60) & (~m_ub20) & np.isfinite(ub20) & (ub20 < 0.0)
    r6_pt[m_ub60] = 8; r6_pt[m_ub20] = 4; r6_pt[m_ubneg] = -10
    r6_pt[us60_f >= 0.10] += 4

    fsq = _f(env.nf["f_fh_sweet_qoq"][t])
    fc = _f(env.nf["fh_cnt"][t])
    pm = _f(env.nf["pm_prev4q_max"][t])
    dd = _f(env.ex["dd120"][t])
    m4 = _f(env.ex["mr40"][t])
    i20_f = np.where(fi20, i20, 0.0)
    r7_pt = np.where(fsq >= 0.983, 8, np.where(fsq >= 0.788, 4, 0)).astype(np.int16)
    r7_pt[((m4 >= 0.50) & (i20_f >= 0.70)) | ((fc <= 60.0) & (pm <= 2.0) & (dd <= -0.25))] += 4

    e20_v = _f(env.v6_row("d_is_20cm_elastic", t))
    wb_v = _f(env.v6_row("d_washout_bell_s20", t))
    r8_pt = np.where(env.is_20cm[cjs], 4, 0).astype(np.int16) + np.where(e20_v >= 0.83, 8, 0).astype(np.int16) + np.where(wb_v >= 0.78, 4, 0).astype(np.int16)

    # R9 PM crowding
    tier_hi = (fc >= 200.0) & (pm >= 3.0)
    tier_lo = (fc >= 120.0) & (pm >= 2.0) & (~tier_hi)
    r9_pt = np.zeros(len(cjs), dtype=np.int16)
    if cfg.get("pm_heavy", False):
        r9_pt[tier_lo] = -10
        r9_pt[tier_hi] = -24
    else:
        dist = np.isfinite(il) & (il < 0.0)
        r9_pt[dist & tier_lo] = -4
        r9_pt[dist & tier_hi] = -8

    # R10 anti-euphoria + streak guard variants
    xq_raw = env.v6_row("g_xq_surge_s20", t)[cjs]
    gb_raw = env.v6_row("g_gb_euph_s20", t)[cjs]
    lh_raw = env.v6_row("g_lhb_lhasa_crowd_s20", t)[cjs]
    xq_n = np.where(np.isfinite(xq_raw), xq_raw, 0.0)
    gb_n = np.where(np.isfinite(gb_raw), gb_raw, 0.0)
    lh_n = np.where(np.isfinite(lh_raw), lh_raw, 0.0)
    hmz = _f(env.nf["f_heat_mainline_z120"][t])
    sk = np.zeros(len(cjs), dtype=np.float64)
    sk_t1 = np.zeros(len(cjs), dtype=np.float64)
    ok2_c = (sw2_t[cjs] >= 0) & (sw2_t[cjs] < env.K2)
    sk[ok2_c] = env.k2_strk[t, sw2_t[cjs][ok2_c]]
    sk_t1[ok2_c] = k2_strk_t1[t, sw2_t[cjs][ok2_c]]

    strk_mode = cfg.get("streak_mode", "base")
    sk_in_r10 = np.zeros(len(cjs), dtype=np.int16) if strk_mode == "s2_rule" else np.where(sk > 0.0, 14, 0).astype(np.int16)
    r10_raw = (
        np.where(xq_n >= 0.493, -24, np.where(xq_n >= 0.490, -10, 0))
        + np.where(gb_n >= 0.877, -18, np.where(gb_n >= 0.495, -6, 0))
        + np.where(lh_n >= 0.882, -24, np.where(lh_n >= 0.464, -8, 0))
        - sk_in_r10
        - np.where(hmz >= 3.66, 6, 0)
        - np.where(np.isnan(xq_raw) & np.isnan(gb_raw), 10, 0)
    ).astype(np.int16)
    r10_pt = np.maximum(r10_raw, -16)

    extra_pt = np.zeros(len(cjs), dtype=np.int16)
    if strk_mode == "add12":
        extra_pt[sk_t1 >= 3.0] -= 12
    elif strk_mode == "s2_rule":
        extra_pt[sk_t1 >= 1.0] -= 6
        extra_pt[sk_t1 >= 3.0] -= 6
    if cfg.get("pol_boost_day", False):
        extra_pt += 6

    tot = 50 + r1_pt + r2_pt + r3_pt + r4_pt + r5_pt + r6_pt + r7_pt + r8_pt + r9_pt + r10_pt + extra_pt
    passing_i = np.flatnonzero(tot >= eng.ENTRY_THRESHOLD)
    if not len(passing_i):
        return []

    bk_fin = np.where(np.isfinite(bk18), bk18, 0.0)
    r20_row = np.asarray(env.nf["r20"][t], dtype=np.float64)
    cands = []
    for idx in passing_i:
        j = int(cjs[idx])
        cands.append({
            "j": j,
            "ticker": str(env.tickers[j]),
            "score": int(tot[idx]),
            "brk180": float(bk_fin[idx]),
            "amt20_yi": round(float(amv[idx]), 2),
            "r20": float(r20_row[j]) if np.isfinite(r20_row[j]) else 0.0,
            "pos180": float(p18[idx]) if np.isfinite(p18[idx]) else 0.0,
        })
    cands.sort(key=lambda d: (d["score"], d["brk180"], d["amt20_yi"], -d["j"]), reverse=True)
    return cands


def _sim_s3_cfg(env: d21.S3V21Env, k2_strk_t1: np.ndarray, pol_any: np.ndarray, cfg: dict, export_sigs: Path | None = None) -> pd.DataFrame:
    c_buy, c_sell = eng.cost_pair(30)
    t_start = int(np.searchsorted(env.dates, cm.TUNE_START, side="left"))
    t_end = env.T - 1
    bear_on = env.g1b

    day_cands: dict[int, list[dict]] = {}
    for t in range(env.T):
        if bool(bear_on[t]):
            c_cfg = dict(cfg)
            c_cfg["pol_boost_day"] = bool(cfg.get("pol_boost", False) and pol_any[t])
            pass_cands = _score_s3_day_vec(env, k2_strk_t1, t, c_cfg)
            if pass_cands:
                day_cands[t] = pass_cands

    if export_sigs is not None:
        sigs_out = {str(env.dates[t]): [{k: c[k] for k in ("ticker", "score", "r20", "pos180")} for c in cs[:5]] for t, cs in day_cands.items()}
        export_sigs.parent.mkdir(parents=True, exist_ok=True)
        export_sigs.write_text(json.dumps({"sigs_by_date": sigs_out}, ensure_ascii=False), encoding="utf-8")

    trades = []
    pos_cur = None
    cooldown_until = -1
    for t in range(t_start, t_end + 1):
        ds_t = str(env.dates[t])
        ht_t = env.nf["has_trade"][t]
        ao_t = env.nf["adj_open"][t]
        ac_t = env.nf["adj_close"][t]
        ah_t = env.nf["adj_high"][t]

        if pos_cur is not None and pos_cur["exit_rsn"]:
            j = pos_cur["j"]
            if bool(ht_t[j]) and bool(env.nf["sellable_day"][t, j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0:
                px_x = float(ao_t[j])
                net_r = (px_x * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                trades.append({
                    **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                    "exit_adj_px": float(px_x), "ret_pct": round(float(net_r) * 100.0, 2),
                    "peak_held_pct": round(float(pos_cur["peak_h"]) * 100.0, 2), "exit_reason": pos_cur["exit_rsn"],
                })
                pos_cur = None; cooldown_until = t + 1
            elif bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0:
                cx = float(ac_t[j])
                hx = float(ah_t[j]) if np.isfinite(ah_t[j]) and ah_t[j] > 0 else cx
                pos_cur["prev_val"] = cx
                pos_cur["peak_h"] = max(pos_cur["peak_h"], hx / pos_cur["px_e"] - 1.0)
                if t == t_end:
                    net_r = (cx * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                    trades.append({
                        **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                        "exit_adj_px": float(cx), "ret_pct": round(float(net_r) * 100.0, 2),
                        "peak_held_pct": round(float(pos_cur["peak_h"]) * 100.0, 2), "exit_reason": pos_cur["exit_rsn"],
                    })
                    pos_cur = None
                continue

        if pos_cur is None and t >= cooldown_until and t > t_start and t < t_end and bool(bear_on[t - 1]):
            ts = t - 1
            passing = day_cands.get(ts)
            if passing:
                buy_t = env.nf["buyable_day"][t]
                ac_ts = env.nf["adj_close"][ts]
                r20_ts = env.nf["r20"][ts]
                for cand in passing[:3]:
                    j = cand["j"]
                    if not (bool(ht_t[j]) and bool(buy_t[j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0):
                        continue
                    px_e = float(ao_t[j])
                    gap = (px_e / float(ac_ts[j]) - 1.0) if (np.isfinite(ac_ts[j]) and ac_ts[j] > 0) else 0.0
                    if gap > 0.08 or (np.isfinite(r20_ts[j]) and float(r20_ts[j]) > 0.0 and gap > 0.05):
                        continue
                    cx = float(ac_t[j]) if (bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0) else px_e
                    hx = float(ah_t[j]) if (bool(ht_t[j]) and np.isfinite(ah_t[j]) and ah_t[j] > 0) else cx
                    pos_cur = {
                        "j": j, "ent_t": t, "px_e": px_e, "prev_val": cx,
                        "peak_g": cx / px_e - 1.0, "peak_h": hx / px_e - 1.0, "exit_rsn": "",
                        "meta": {"ticker": str(env.tickers[j]), "signal_date": str(env.dates[ts]), "entry_date": ds_t, "entry_adj_px": float(px_e)},
                    }
                    break
            continue

        if pos_cur is not None and not pos_cur["exit_rsn"]:
            j = pos_cur["j"]
            gv_flag = bool(env.nf["gov_block"][t, j])
            if bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0:
                cx = float(ac_t[j])
                hx = float(ah_t[j]) if np.isfinite(ah_t[j]) and ah_t[j] > 0 else cx
                pos_cur["prev_val"] = cx
                pos_cur["peak_g"] = max(pos_cur["peak_g"], cx / pos_cur["px_e"] - 1.0)
                pos_cur["peak_h"] = max(pos_cur["peak_h"], hx / pos_cur["px_e"] - 1.0)
                hd = t - pos_cur["ent_t"]
                m_v = float(env.nf["ma20"][t, j])
                sl_v = float(env.nf["ma20_slope5"][t, j])
                cur_ret = cx / pos_cur["px_e"] - 1.0
                if gv_flag:
                    pos_cur["exit_rsn"] = "NOFIN_GOV_EXIT"
                elif not bool(bear_on[t]):
                    pos_cur["exit_rsn"] = "BEAR_GATE_OFF"
                elif hd >= 1 and pos_cur["peak_h"] >= eng.LOCKED_BE_TRIG and cur_ret <= 0.0:
                    pos_cur["exit_rsn"] = "BREAKEVEN_GUARD"
                elif hd >= eng.LOCKED_MIN_HOLD and np.isfinite(m_v) and np.isfinite(sl_v) and cx < m_v and sl_v < 0.0:
                    pos_cur["exit_rsn"] = "MA20_SLOPE_NEG"
                elif pos_cur["peak_g"] >= 0.40 and hd >= 5:
                    rl_v = eng._fin(env.nf["retail_lag_pct"][t, j], 0.0)
                    xq_v = eng._fin(env.ex["xq_surge"][t, j], 0.0)
                    x5_v = eng._fin(env.ex["xq_cnt5"][t, j], 0.0)
                    am_v = eng._fin(env.nf["amt_ratio20"][t, j], 0.0)
                    up_v = eng._fin(env.nf["upsh_1d"][t, j], 0.0)
                    r1_v = eng._fin(env.nf["r1"][t, j], 0.0)
                    if (rl_v >= 0.85 and xq_v >= 2.5 and x5_v >= 3.0) or (am_v >= 2.5 and up_v >= 0.40 and r1_v < 0.0):
                        pos_cur["exit_rsn"] = "CLIMAX_CIRCUIT"
                elif hd >= eng.LOCKED_MAX_HOLD:
                    pos_cur["exit_rsn"] = f"MAX_HOLD_{eng.LOCKED_MAX_HOLD}"
            elif gv_flag:
                pos_cur["exit_rsn"] = "NOFIN_GOV_EXIT"
            if t == t_end and pos_cur is not None:
                px_eod = float(pos_cur["prev_val"])
                net_r = (px_eod * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                trades.append({
                    **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                    "exit_adj_px": float(px_eod), "ret_pct": round(float(net_r) * 100.0, 2),
                    "peak_held_pct": round(float(pos_cur["peak_h"]) * 100.0, 2), "exit_reason": pos_cur["exit_rsn"] or "EOD_OPEN",
                })
                pos_cur = None

    return cm.attach_mfe_from_cache(pd.DataFrame(trades))


def run_s3_mod2(out_json: Path, best_sig_out: Path | None = None) -> None:
    t0 = time.time()
    env = d21.S3V21Env(cm.CACHE_NF_FULL, cm.S3_EXTRA_FULL, cm.CUTOFF_DATE)
    dates = env.dates.copy()
    k2_strk_t1 = _load_streak_t1(dates, env.sw2_names, cm.CUTOFF_DATE)
    pol_any = cm.load_w1b_pol_boost(dates, cm.CUTOFF_DATE)["pol_any"]

    tr_base = _sim_s3_cfg(env, k2_strk_t1, pol_any, {})
    st_b_is = cm.north_star_metrics(tr_base, dates, cm.TUNE_START, cm.TUNE_END)
    assert st_b_is["n_trades"] == 19 and st_b_is["mfe60_ge40_pct"] == 36.84, f"S3 Mod2 parity fail: {st_b_is}"

    specs = [
        ("S3_V21_BASE", "S3 V2.1锁定基准", {}, True),
        ("S3_LEARN_INST_FLOOR", "学轮动B: 三层机构先导t1>=0硬底线", {"inst_floor": True}, False),
        ("S3_LEARN_S2_STREAK_GUARD", "学轮动: 叠加top3_streak_days_t1>=3封顶外-12防过热", {"streak_mode": "add12"}, False),
        ("S3_LEARN_S2_STREAK_GUARD_S2RULE", "学轮动(替代R10): top3_streak_t1>=1:-6/>=3:-12封顶外", {"streak_mode": "s2_rule"}, False),
        ("S3_LEARN_S2_PM_HEAVY", "学轮动/极性: 公募拥挤恢复重扣(-24/-10)", {"pm_heavy": True}, False),
        ("S3_LEARN_POL_BOOST", "学政策大模型: 硬救市5日或S1_EOD>=60加+6", {"pol_boost": True}, False),
    ]

    rows = []
    single_is = {}
    for vid, desc, cfg, is_b in specs:
        tr_v = tr_base if is_b else _sim_s3_cfg(env, k2_strk_t1, pol_any, cfg)
        row = cm.make_comparison_row({
            "strategy": "S3_主升浪", "variant_id": vid, "description": desc, "is_v21_baseline": is_b,
        }, tr_v, dates)
        rows.append(row)
        if not is_b:
            single_is[vid] = row

    def _wins_21_24(r: dict) -> bool:
        if (r["is_21_24_n_trades"] or 0) < 15:
            return False
        if (r["is_21_24_flop20_lt5_pct"] or 99) > st_b_is["flop20_lt5_pct"] + 2.0:
            return False
        return (
            (r["is_21_24_mfe60_ge40_pct"] or 0) > st_b_is["mfe60_ge40_pct"] + 1.0
            or (
                (r["is_21_24_mfe60_ge40_pct"] or 0) >= st_b_is["mfe60_ge40_pct"]
                and (r["is_21_24_annual_dragons_60d40"] or 0) > st_b_is["annual_dragons_60d40"]
            )
        )

    win_inst = _wins_21_24(single_is["S3_LEARN_INST_FLOOR"])
    win_pm = _wins_21_24(single_is["S3_LEARN_S2_PM_HEAVY"])
    win_pol = _wins_21_24(single_is["S3_LEARN_POL_BOOST"])
    w_strk_add = _wins_21_24(single_is["S3_LEARN_S2_STREAK_GUARD"])
    w_strk_s2 = _wins_21_24(single_is["S3_LEARN_S2_STREAK_GUARD_S2RULE"])

    streak_winner = "none"
    if w_strk_add and w_strk_s2:
        streak_winner = "add12" if single_is["S3_LEARN_S2_STREAK_GUARD"]["is_21_24_mfe60_ge40_pct"] >= single_is["S3_LEARN_S2_STREAK_GUARD_S2RULE"]["is_21_24_mfe60_ge40_pct"] else "s2_rule"
    elif w_strk_add:
        streak_winner = "add12"
    elif w_strk_s2:
        streak_winner = "s2_rule"

    winners_list = [k for k, ok in [("INST_FLOOR", win_inst), ("PM_HEAVY", win_pm), (f"STREAK_{streak_winner}", streak_winner != "none"), ("POL_BOOST", win_pol)] if ok]
    combo_cfg = {"inst_floor": win_inst, "pm_heavy": win_pm, "streak_mode": streak_winner, "pol_boost": win_pol}
    tr_combo = _sim_s3_cfg(env, k2_strk_t1, pol_any, combo_cfg, export_sigs=best_sig_out)
    combo_desc = f"21-24严格优胜组合({'+'.join(winners_list) if winners_list else 'NONE->维持V2.1基准'})"
    rows.append(cm.make_comparison_row({
        "strategy": "S3_主升浪", "variant_id": "S3_LEARN_COMBO", "description": combo_desc, "is_v21_baseline": False,
    }, tr_combo, dates))

    env.close()
    gc.collect()
    out_json.write_text(json.dumps({
        "rows": rows, "combo_winners_21_24": winners_list, "combo_cfg": combo_cfg,
        "rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    best_p = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    run_s3_mod2(Path(sys.argv[1]), best_p)

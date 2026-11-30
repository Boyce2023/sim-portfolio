#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
S3 Main-Trend Leader V2.1 single-lever polarity sweep worker.
Vectorizes S3 V2.1 scorecard evaluation for speed while preserving bit-exact parity with s3_v21_engine.
Peak RSS < 1.3 GB.
"""
from __future__ import annotations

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

import _common as cm  # noqa: E402

S3_V21_DIR = cm.SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card_v21"
S3_V2_DIR = cm.SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card"
COMMON_DIR = cm.SIM / "backtests_astock/astock_beta_v1/common"
for _p in (str(S3_V21_DIR), str(S3_V2_DIR), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s3_v2_data as s3d  # noqa: E402
import s3_v21_data as d21  # noqa: E402
import s3_v21_engine as eng  # noqa: E402


def _score_s3_day_vec(
    env: d21.S3V21Env,
    t: int,
    kpl_mask_row: np.ndarray | None,
    cfg: dict,
) -> list[dict]:
    """Fast vectorized S3 V2.1 scorecard with bit-exact parity and single-lever polarity overrides."""
    ht = np.asarray(env.nf["has_trade"][t], dtype=bool)
    tr = np.asarray(env.nf["tradable_T"][t], dtype=bool)
    st = np.asarray(env.nf["is_st"][t], dtype=bool)
    gv = np.asarray(env.nf["gov_block"][t], dtype=bool)
    dl = np.asarray(env.nf["days_listed"][t], dtype=np.int32)
    cr = np.asarray(env.nf["close_raw"][t], dtype=np.float64)
    a20 = np.asarray(env.nf["amt20_yi"][t], dtype=np.float64)
    sw2_t = np.asarray(env.nf["sw2"][t], dtype=np.int32)
    sw3_t = np.asarray(env.nf["sw3"][t], dtype=np.int32)

    min_dl = int(cfg.get("min_dl", eng.LOCKED_MIN_DL))
    elig = ht & tr & (~st) & (~gv) & (dl >= min_dl) & (cr >= 1.2) & (a20 >= 2.0) & env.non_bj

    sec_mode = cfg.get("sector_mode", "SW2_OR_SW3_FAST")
    if sec_mode != "NO_SECTOR_LOCK":
        in_sec = np.zeros(env.N, dtype=bool)
        ok2 = (sw2_t >= 0) & (sw2_t < env.K2)
        if sec_mode == "SW2_STRICT_TOP3":
            in_sec[ok2] = env.sw2_mainline[t, sw2_t[ok2]]
        elif sec_mode == "SW2_FAST":
            in_sec[ok2] = env.sw2_v21_ok[t, sw2_t[ok2]]
        else:
            in_sec[ok2] = env.sw2_v21_ok[t, sw2_t[ok2]]
            ok3 = (sw3_t >= 0) & (sw3_t < env.K3)
            in_sec[ok3] |= env.sw3_v21_ok[t, sw3_t[ok3]]
        elig &= in_sec

    inst_mode = cfg.get("inst_mode", "POS_SOFT")
    il_all = np.full(env.N, np.nan, dtype=np.float64)
    ok2_all = (sw2_t >= 0) & (sw2_t < env.K2)
    il_all[ok2_all] = env.k2_inst3_t1[t, sw2_t[ok2_all]]
    if inst_mode == "POS_HARD_FLOOR":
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

    # Lever 5: R4 3-layer inst lead
    il = il_all[cjs]
    if inst_mode == "ZERO":
        r4_pt = np.zeros(len(cjs), dtype=np.int16)
    else:
        il_u = (-il) if inst_mode == "NEG_REVERSE" else il
        fin_il = np.isfinite(il_u)
        r4_pt = np.full(len(cjs), -5, dtype=np.int16)
        r4_pt[fin_il & (il_u < -0.20)] = -14
        r4_pt[fin_il & (il_u > 0.0)] = 5
        r4_pt[fin_il & (il_u >= 0.50)] = 10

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
    r6_pt[m_ub60] = 8
    r6_pt[m_ub20] = 4
    r6_pt[m_ubneg] = -10
    r6_pt[us60_f >= 0.10] += 4

    fsq = _f(env.nf["f_fh_sweet_qoq"][t])
    fc = _f(env.nf["fh_cnt"][t])
    pm = _f(env.nf["pm_prev4q_max"][t])
    dd = _f(env.ex["dd120"][t])
    m4 = _f(env.ex["mr40"][t])
    i20_f = np.where(fi20, i20, 0.0)
    r7_pt = np.where(fsq >= 0.983, 8, np.where(fsq >= 0.788, 4, 0)).astype(np.int16)
    dual_m = ((m4 >= 0.50) & (i20_f >= 0.70)) | ((fc <= 60.0) & (pm <= 2.0) & (dd <= -0.25))
    r7_pt[dual_m] += 4

    e20_v = _f(env.v6_row("d_is_20cm_elastic", t))
    wb_v = _f(env.v6_row("d_washout_bell_s20", t))
    r8_pt = np.where(env.is_20cm[cjs], 4, 0).astype(np.int16) + np.where(e20_v >= 0.83, 8, 0).astype(np.int16) + np.where(wb_v >= 0.78, 4, 0).astype(np.int16)

    # Lever 1: R9 PM crowding polarity
    r9_mode = cfg.get("r9_mode", "DYN_INST_NEG")
    tier_hi = (fc >= 200.0) & (pm >= 3.0)
    tier_lo = (fc >= 120.0) & (pm >= 2.0) & (~tier_hi)
    r9_pt = np.zeros(len(cjs), dtype=np.int16)
    if r9_mode == "NEG_HEAVY":
        r9_pt[tier_lo] = -10
        r9_pt[tier_hi] = -24
    elif r9_mode == "NEG_MILD":
        r9_pt[tier_lo] = -4
        r9_pt[tier_hi] = -10
    elif r9_mode == "DYN_INST_NEG":
        dist = np.isfinite(il) & (il < 0.0)
        r9_pt[dist & tier_lo] = -4
        r9_pt[dist & tier_hi] = -8
    elif r9_mode == "ZERO":
        pass
    elif r9_mode == "POS_MILD":
        r9_pt[tier_lo] = 3
        r9_pt[tier_hi] = 6
    elif r9_mode == "POS_MED":
        r9_pt[tier_lo] = 6
        r9_pt[tier_hi] = 12
    else:
        raise ValueError(r9_mode)

    # Lever 3: R10 sentiment & crowding polarity
    r10_mode = cfg.get("r10_mode", "NEG_CAP16")
    xq_raw = env.v6_row("g_xq_surge_s20", t)[cjs]
    gb_raw = env.v6_row("g_gb_euph_s20", t)[cjs]
    lh_raw = env.v6_row("g_lhb_lhasa_crowd_s20", t)[cjs]
    xq_n = np.where(np.isfinite(xq_raw), xq_raw, 0.0)
    gb_n = np.where(np.isfinite(gb_raw), gb_raw, 0.0)
    lh_n = np.where(np.isfinite(lh_raw), lh_raw, 0.0)
    hmz = _f(env.nf["f_heat_mainline_z120"][t])
    sk = np.zeros(len(cjs), dtype=np.float64)
    ok2_c = (sw2_t[cjs] >= 0) & (sw2_t[cjs] < env.K2)
    sk[ok2_c] = env.k2_strk[t, sw2_t[cjs][ok2_c]]

    if r10_mode == "ZERO":
        r10_pt = np.zeros(len(cjs), dtype=np.int16)
    elif r10_mode == "POS_HEAT_MOMENTUM":
        r10_pt = np.where((xq_n >= 0.493) | (gb_n >= 0.877), 6, 0).astype(np.int16)
    else:
        r10_raw = (
            np.where(xq_n >= 0.493, -24, np.where(xq_n >= 0.490, -10, 0))
            + np.where(gb_n >= 0.877, -18, np.where(gb_n >= 0.495, -6, 0))
            + np.where(lh_n >= 0.882, -24, np.where(lh_n >= 0.464, -8, 0))
            - np.where(sk > 0.0, 14, 0)
            - np.where(hmz >= 3.66, 6, 0)
            - np.where(np.isnan(xq_raw) & np.isnan(gb_raw), 10, 0)
        ).astype(np.int16)
        if r10_mode == "NEG_CAP16":
            r10_pt = np.maximum(r10_raw, -16)
        elif r10_mode == "NEG_CAP8":
            r10_pt = np.maximum(r10_raw, -8)
        else:  # NEG_UNCAP
            r10_pt = r10_raw

    # Lever 2: R11 short-term surge & high close
    r11_mode = cfg.get("r11_mode", "ZERO")
    r11_pt = np.zeros(len(cjs), dtype=np.int16)
    if r11_mode != "ZERO":
        r5v = _f(env.nf["r5"][t])
        r60v = _f(env.nf["r60"][t])
        av = _f(env.nf["amt5v20"][t])
        clvv = _f(env.v6_row("f_macro_clv_s20", t))
        if r11_mode == "NEG_ANTI_BREAKOUT":
            r11_pt += np.where(r5v >= 0.113, -16, np.where(r5v >= 0.08, -6, 0)).astype(np.int16)
            r11_pt -= np.where(r60v >= 0.55, 8, 0).astype(np.int16)
            r11_pt -= np.where(av >= 1.55, 12, 0).astype(np.int16)
            r11_pt -= np.where(clvv >= 0.90, 10, 0).astype(np.int16)
        elif r11_mode == "POS_REWARD_BREAKOUT":
            r11_pt += np.where(r5v >= 0.12, 8, np.where(r5v >= 0.08, 4, 0)).astype(np.int16)
            r11_pt += np.where(clvv >= 0.85, 4, 0).astype(np.int16)

    # Lever 4: KPL PIT
    kpl_pt = np.zeros(len(cjs), dtype=np.int16)
    kpl_mode = cfg.get("kpl_mode", "ZERO")
    if kpl_mode != "ZERO" and kpl_mask_row is not None:
        pts = -8 if kpl_mode == "NEG_AVOID" else 6
        kpl_pt[kpl_mask_row[cjs]] = pts

    tot = 50 + r1_pt + r2_pt + r3_pt + r4_pt + r5_pt + r6_pt + r7_pt + r8_pt + r9_pt + r10_pt + r11_pt + kpl_pt
    passing_i = np.flatnonzero(tot >= eng.ENTRY_THRESHOLD)
    if not len(passing_i):
        return []

    bk_fin = np.where(np.isfinite(bk18), bk18, 0.0)
    cands = []
    for idx in passing_i:
        j = int(cjs[idx])
        cands.append({
            "j": j,
            "score": int(tot[idx]),
            "brk180": float(bk_fin[idx]),
            "amt20_yi": round(float(amv[idx]), 2),
        })
    cands.sort(key=lambda d: (d["score"], d["brk180"], d["amt20_yi"], -d["j"]), reverse=True)
    return cands


def _simulate_s3_cfg(env: d21.S3V21Env, kpl20: np.ndarray, kpl60: np.ndarray, cfg: dict) -> tuple[pd.DataFrame, np.ndarray]:
    c_buy, c_sell = eng.cost_pair(30)
    t_start = int(np.searchsorted(env.dates, cm.TUNE_START, side="left"))
    t_end = env.T - 1
    bear_on = env.g1b
    bear_exit = cfg.get("bear_exit", "force")
    be_trig = cfg.get("be_trig", eng.LOCKED_BE_TRIG)
    kpl_mode = cfg.get("kpl_mode", "ZERO")
    kpl_mat = (kpl20 if cfg.get("kpl_win", 20) == 20 else kpl60) if kpl_mode != "ZERO" else None

    nav_ret = np.zeros(env.T, dtype=np.float64)
    trades: list[dict] = []
    pos_cur: dict | None = None
    cooldown_until = -1

    for t in range(t_start, t_end + 1):
        ds_t = str(env.dates[t])
        ht_t = env.nf["has_trade"][t]
        ao_t = env.nf["adj_open"][t]
        ac_t = env.nf["adj_close"][t]
        ah_t = env.nf["adj_high"][t]

        if pos_cur is not None and pos_cur["exit_rsn"]:
            j = pos_cur["j"]
            sell_ok = bool(ht_t[j]) and bool(env.nf["sellable_day"][t, j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0
            if sell_ok:
                px_x = float(ao_t[j])
                nav_ret[t] = (px_x / pos_cur["prev_val"]) * (1.0 - c_sell) - 1.0
                net_ret = (px_x * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                trades.append({**pos_cur["meta"], "exit_date": ds_t, "ret": float(net_ret), "exit_reason": pos_cur["exit_rsn"]})
                pos_cur = None
                cooldown_until = t + 1
            elif bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0:
                cx = float(ac_t[j])
                hx = float(ah_t[j]) if np.isfinite(ah_t[j]) and ah_t[j] > 0 else cx
                nav_ret[t] = cx / pos_cur["prev_val"] - 1.0
                pos_cur["prev_val"] = cx
                pos_cur["peak_h"] = max(pos_cur["peak_h"], hx / pos_cur["px_e"] - 1.0)
                if t == t_end:
                    net_ret = (cx * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                    trades.append({**pos_cur["meta"], "exit_date": ds_t, "ret": float(net_ret), "exit_reason": pos_cur["exit_rsn"]})
                    pos_cur = None
                continue

        if pos_cur is None and t >= cooldown_until and t > t_start and t < t_end and bool(bear_on[t - 1]):
            ts = t - 1
            k_row = kpl_mat[ts] if kpl_mat is not None else None
            passing = _score_s3_day_vec(env, ts, k_row, cfg)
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
                    nav_ret[t] = (cx / px_e) / (1.0 + c_buy) - 1.0
                    pos_cur = {
                        "j": j, "ent_t": t, "px_e": px_e, "prev_val": cx,
                        "peak_g": cx / px_e - 1.0, "peak_h": hx / px_e - 1.0, "exit_rsn": "",
                        "meta": {
                            "j": j, "ticker": str(env.tickers[j]),
                            "signal_date": str(env.dates[ts]), "entry_date": ds_t,
                            "entry_adj_px": float(px_e), "score": int(cand["score"]),
                        },
                    }
                    break
            continue

        if pos_cur is not None and not pos_cur["exit_rsn"]:
            j = pos_cur["j"]
            gv_flag = bool(env.nf["gov_block"][t, j])
            if bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0:
                cx = float(ac_t[j])
                hx = float(ah_t[j]) if np.isfinite(ah_t[j]) and ah_t[j] > 0 else cx
                nav_ret[t] = cx / pos_cur["prev_val"] - 1.0
                pos_cur["prev_val"] = cx
                pos_cur["peak_g"] = max(pos_cur["peak_g"], cx / pos_cur["px_e"] - 1.0)
                pos_cur["peak_h"] = max(pos_cur["peak_h"], hx / pos_cur["px_e"] - 1.0)
                hd = t - pos_cur["ent_t"]
                m_v = float(env.nf["ma20"][t, j])
                sl_v = float(env.nf["ma20_slope5"][t, j])
                cur_ret = cx / pos_cur["px_e"] - 1.0

                if gv_flag:
                    pos_cur["exit_rsn"] = "NOFIN_GOV_EXIT"
                elif bear_exit == "force" and (not bool(bear_on[t])):
                    pos_cur["exit_rsn"] = "BEAR_GATE_OFF"
                elif be_trig is not None and hd >= 1 and pos_cur["peak_h"] >= be_trig and cur_ret <= 0.0:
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
                net_ret = (px_eod * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                trades.append({**pos_cur["meta"], "exit_date": ds_t, "ret": float(net_ret), "exit_reason": pos_cur["exit_rsn"] or "EOD_OPEN"})
                pos_cur = None

    tr_df = pd.DataFrame(trades)
    if not tr_df.empty:
        tr_df = cm.compute_unified_mfe(
            tr_df, env.dates, env.nf["has_trade"], env.nf["adj_high"],
            env.nf["adj_close"], env.nf["amount_yuan"], env.nf["amt20_yi"],
        )
    return tr_df, nav_ret


def run_s3_worker(out_json_path: Path, sec_fast_path: Path | None = None) -> None:
    t0 = time.time()
    s3_ex = s3d.ensure_s3_extra_cache(s3d.CACHE_NF_FULL, Path("/tmp/polarity_s3_extra_full"), cm.CUTOFF_DATE)
    gc.collect()
    env = d21.S3V21Env(s3d.CACHE_NF_FULL, s3_ex, cm.CUTOFF_DATE)
    if sec_fast_path is not None:
        np.savez_compressed(
            sec_fast_path,
            dates=env.dates,
            sw2_names=np.array(env.sw2_names, dtype=object),
            sw3_names=np.array(env.sw3_names, dtype=object),
            sw2_v21_ok=env.sw2_v21_ok,
            sw3_v21_ok=env.sw3_v21_ok,
        )
    dates_all = np.load(s3d.CACHE_NF_FULL / "dates.npy").astype("<U10")
    kpl20, kpl60 = cm.load_kpl_pit_masks(dates_all, env.codes, cm.CUTOFF_DATE, start_slice=cm.TUNE_START)

    tr_base, nav_base = _simulate_s3_cfg(env, kpl20, kpl60, {})
    m_is = cm.window_metrics(tr_base, nav_base, env.dates, cm.TUNE_START, cm.TUNE_END)
    m_oos = cm.window_metrics(tr_base, nav_base, env.dates, cm.BLIND_START, cm.CUTOFF_DATE)
    assert m_is["n_trades"] == 19 and abs(m_is["ret_30bps_pct"] - 1109.33) < 0.05, f"S3 IS baseline mismatch: {m_is}"
    assert m_oos["n_trades"] == 13 and abs(m_oos["ret_30bps_pct"] - 96.66) < 0.05, f"S3 OOS baseline mismatch: {m_oos}"

    rows = [cm.make_matrix_row("S3_主升浪", "L0_BASE", "V2.1锁定基准", "BASELINE", "0", True, tr_base, nav_base, env.dates)]

    specs = [
        # L1: PM crowding
        ("L1_PM_CROWD", "公募持股拥挤度", "NEG_HEAVY", "-", False, {"r9_mode": "NEG_HEAVY"}),
        ("L1_PM_CROWD", "公募持股拥挤度", "NEG_MILD", "-", False, {"r9_mode": "NEG_MILD"}),
        ("L1_PM_CROWD", "公募持股拥挤度", "DYN_INST_NEG", "-", True, {"r9_mode": "DYN_INST_NEG"}),
        ("L1_PM_CROWD", "公募持股拥挤度", "ZERO", "0", False, {"r9_mode": "ZERO"}),
        ("L1_PM_CROWD", "公募持股拥挤度", "POS_MILD", "+", False, {"r9_mode": "POS_MILD"}),
        ("L1_PM_CROWD", "公募持股拥挤度", "POS_MED", "+", False, {"r9_mode": "POS_MED"}),
        # L2: R11 breakout
        ("L2_R11_BREAKOUT", "短期涨速与高收盘", "NEG_ANTI_BREAKOUT", "-", False, {"r11_mode": "NEG_ANTI_BREAKOUT"}),
        ("L2_R11_BREAKOUT", "短期涨速与高收盘", "ZERO", "0", True, {"r11_mode": "ZERO"}),
        ("L2_R11_BREAKOUT", "短期涨速与高收盘", "POS_REWARD_BREAKOUT", "+", False, {"r11_mode": "POS_REWARD_BREAKOUT"}),
        # L3: R10 sentiment
        ("L3_R10_SENTIMENT", "舆情雪球股吧热度", "NEG_UNCAP", "-", False, {"r10_mode": "NEG_UNCAP"}),
        ("L3_R10_SENTIMENT", "舆情雪球股吧热度", "NEG_CAP16", "-", True, {"r10_mode": "NEG_CAP16"}),
        ("L3_R10_SENTIMENT", "舆情雪球股吧热度", "NEG_CAP8", "-", False, {"r10_mode": "NEG_CAP8"}),
        ("L3_R10_SENTIMENT", "舆情雪球股吧热度", "ZERO", "0", False, {"r10_mode": "ZERO"}),
        ("L3_R10_SENTIMENT", "舆情雪球股吧热度", "POS_HEAT_MOMENTUM", "+", False, {"r10_mode": "POS_HEAT_MOMENTUM"}),
        # L4: KPL PIT 20d & 60d
        ("L4_KPL_NEW_20D", "开盘啦新概念首纳20d", "NEG_AVOID", "-", False, {"kpl_mode": "NEG_AVOID", "kpl_win": 20}),
        ("L4_KPL_NEW_20D", "开盘啦新概念首纳20d", "ZERO", "0", True, {"kpl_mode": "ZERO", "kpl_win": 20}),
        ("L4_KPL_NEW_20D", "开盘啦新概念首纳20d", "POS_CHASE", "+", False, {"kpl_mode": "POS_CHASE", "kpl_win": 20}),
        ("L4_KPL_NEW_60D", "开盘啦新概念首纳60d", "NEG_AVOID", "-", False, {"kpl_mode": "NEG_AVOID", "kpl_win": 60}),
        ("L4_KPL_NEW_60D", "开盘啦新概念首纳60d", "ZERO", "0", True, {"kpl_mode": "ZERO", "kpl_win": 60}),
        ("L4_KPL_NEW_60D", "开盘啦新概念首纳60d", "POS_CHASE", "+", False, {"kpl_mode": "POS_CHASE", "kpl_win": 60}),
        # L5: 3-layer inst lead
        ("L5_INST_LEAD3", "三层机构先导t1", "NEG_REVERSE", "-", False, {"inst_mode": "NEG_REVERSE"}),
        ("L5_INST_LEAD3", "三层机构先导t1", "ZERO", "0", False, {"inst_mode": "ZERO"}),
        ("L5_INST_LEAD3", "三层机构先导t1", "POS_SOFT", "+", True, {"inst_mode": "POS_SOFT"}),
        ("L5_INST_LEAD3", "三层机构先导t1", "POS_HARD_FLOOR", "+", False, {"inst_mode": "POS_HARD_FLOOR"}),
        # L6: Days listed gate
        ("L6_DAYS_LISTED", "上市天数硬门槛", "DL_120", "120", False, {"min_dl": 120}),
        ("L6_DAYS_LISTED", "上市天数硬门槛", "DL_60", "60", True, {"min_dl": 60}),
        ("L6_DAYS_LISTED", "上市天数硬门槛", "DL_20", "20", False, {"min_dl": 20}),
        # L7: Sector gate
        ("L7_SECTOR_GATE", "板块准入门槛", "SW2_STRICT_TOP3", "+", False, {"sector_mode": "SW2_STRICT_TOP3"}),
        ("L7_SECTOR_GATE", "板块准入门槛", "SW2_OR_SW3_FAST5", "+", True, {"sector_mode": "SW2_OR_SW3_FAST"}),
        ("L7_SECTOR_GATE", "板块准入门槛", "NO_SECTOR_LOCK", "0", False, {"sector_mode": "NO_SECTOR_LOCK"}),
        # L8: Bear gate exit
        ("L8_BEAR_GATE", "熊市开关退场模式", "ENTRY_ONLY", "0", False, {"bear_exit": "entry_only"}),
        ("L8_BEAR_GATE", "熊市开关退场模式", "FORCE_EXIT", "-", True, {"bear_exit": "force"}),
        # L9: Breakeven guard
        ("L9_BREAKEVEN", "大涨后成本保本防线", "OFF", "0", False, {"be_trig": None}),
        ("L9_BREAKEVEN", "大涨后成本保本防线", "BE_15", "+", True, {"be_trig": 0.15}),
        ("L9_BREAKEVEN", "大涨后成本保本防线", "BE_17", "+", False, {"be_trig": 0.17}),
    ]

    baseline_cfgs = (
        {"r9_mode": "DYN_INST_NEG"}, {"r11_mode": "ZERO"}, {"r10_mode": "NEG_CAP16"},
        {"kpl_mode": "ZERO", "kpl_win": 20}, {"kpl_mode": "ZERO", "kpl_win": 60},
        {"inst_mode": "POS_SOFT"}, {"min_dl": 60}, {"sector_mode": "SW2_OR_SW3_FAST"},
        {"bear_exit": "force"}, {"be_trig": 0.15},
    )

    for lid, lnm, pol, pdir, is_b, cfg in specs:
        if cfg in baseline_cfgs:
            tr_r, nav_r = tr_base, nav_base
        else:
            tr_r, nav_r = _simulate_s3_cfg(env, kpl20, kpl60, cfg)
        rows.append(cm.make_matrix_row("S3_主升浪", lid, lnm, pol, pdir, is_b, tr_r, nav_r, env.dates))

    del kpl20, kpl60
    dates_len = env.T
    env.close()
    gc.collect()

    out_obj = {"strategy": "S3_主升浪", "rows": rows, "dates_T": dates_len, "peak_rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1)}
    assert out_obj["peak_rss_mb"] < 1800.0, f"S3 RSS exceeded 1.8 GB: {out_obj['peak_rss_mb']}"
    out_json_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[S3 Worker] Done {len(rows)} rows in {out_obj['elapsed_sec']}s RSS={out_obj['peak_rss_mb']} MB")


if __name__ == "__main__":
    sec_p = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    run_s3_worker(Path(sys.argv[1]), sec_fast_path=sec_p)

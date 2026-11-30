#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_v21_engine.py
Core S3 V2.1 discrete scorecard (Base 50 + 10 rules, threshold >= 100), single-slot causal
simulator with BREAKEVEN_GUARD (peak_h >= +15% -> close <= entry_px), and MFE metrics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V21_DIR = Path(__file__).resolve().parent
V2_DIR = V21_DIR.parent / "s3_maintrend_card"
COMMON_DIR = V21_DIR.parent.parent / "astock_beta_v1/common"
for _p in (str(V21_DIR), str(V2_DIR), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s3_v2_data as s3d  # noqa: E402
import s3_v21_data as d21  # noqa: E402
from trade_metrics import evaluate_trades  # noqa: E402

BASE_SCORE = 50
ENTRY_THRESHOLD = 100
LOCKED_MIN_HOLD = 5
LOCKED_MAX_HOLD = 150
LOCKED_BE_TRIG = 0.15
LOCKED_MIN_DL = 60


def cost_pair(rt_bps: int) -> tuple[float, float]:
    if rt_bps == 30:
        return 0.00125, 0.00175
    if rt_bps == 80:
        return 0.00375, 0.00425
    half = rt_bps / 20000.0
    return half - 0.00025, half + 0.00025


def _fin(val: float, default: float = 0.0) -> float:
    fv = float(val)
    return fv if np.isfinite(fv) else default


def score_day_candidates_v21(
    env: d21.S3V21Env,
    t: int,
    require_sector: bool = True,
    sector_mode: str = "SW2_OR_SW3_FAST",
    r9_mode: str = "INST_CAP8",
    r10_cap: int = -16,
    r11_mode: str = "NONE",
    el20_pts: int = 4,
    min_dl: int = LOCKED_MIN_DL,
    concept_bonus_row: np.ndarray | None = None,
) -> tuple[list[dict], np.ndarray]:
    """Compute S3 V2.1 10-rule discrete scores strictly using <= t data."""
    ht = np.asarray(env.nf["has_trade"][t], dtype=bool)
    tr = np.asarray(env.nf["tradable_T"][t], dtype=bool)
    st = np.asarray(env.nf["is_st"][t], dtype=bool)
    gv = np.asarray(env.nf["gov_block"][t], dtype=bool)
    dl = np.asarray(env.nf["days_listed"][t], dtype=np.int32)
    cr = np.asarray(env.nf["close_raw"][t], dtype=np.float64)
    a20 = np.asarray(env.nf["amt20_yi"][t], dtype=np.float64)
    sw2_t = np.asarray(env.nf["sw2"][t], dtype=np.int32)
    sw3_t = np.asarray(env.nf["sw3"][t], dtype=np.int32)

    elig = ht & tr & (~st) & (~gv) & (dl >= min_dl) & (cr >= 1.2) & (a20 >= 2.0) & env.non_bj
    if require_sector:
        in_sec = np.zeros(env.N, dtype=bool)
        ok2 = (sw2_t >= 0) & (sw2_t < env.K2)
        if sector_mode == "V2":
            in_sec[ok2] = env.sw2_mainline[t, sw2_t[ok2]]
        elif sector_mode == "SW2_FAST":
            in_sec[ok2] = env.sw2_v21_ok[t, sw2_t[ok2]]
        else:
            in_sec[ok2] = env.sw2_v21_ok[t, sw2_t[ok2]]
            ok3 = (sw3_t >= 0) & (sw3_t < env.K3)
            in_sec[ok3] |= env.sw3_v21_ok[t, sw3_t[ok3]]
        elig &= in_sec

    scores = np.full(env.N, -999, dtype=np.int16)
    cjs = np.flatnonzero(elig)
    if not len(cjs):
        return [], scores

    p18_row = np.asarray(env.ex["pos180"][t], dtype=np.float64)
    bk18_row = np.asarray(env.ex["brk180"][t], dtype=np.float64)
    mr40_row = np.asarray(env.ex["mr40"][t], dtype=np.float64)
    dd120_row = np.asarray(env.ex["dd120"][t], dtype=np.float64)
    ub60_row = np.asarray(env.ex["us_bkt60"][t], dtype=np.float64)
    us60_row = np.asarray(env.ex["us_scis60"][t], dtype=np.float64)

    i20_row = np.asarray(env.nf["f_intra_sw2_r20"][t], dtype=np.float64)
    i60_row = np.asarray(env.nf["f_intra_sw2_r60"][t], dtype=np.float64)
    ac_row = np.asarray(env.nf["adj_close"][t], dtype=np.float64)
    m20_row = np.asarray(env.nf["ma20"][t], dtype=np.float64)
    m60_row = np.asarray(env.nf["ma60"][t], dtype=np.float64)
    sl5_row = np.asarray(env.nf["ma20_slope5"][t], dtype=np.float64)
    ip95_row = np.asarray(env.nf["ind_rep_p95"][t], dtype=np.float64)
    ub20_row = np.asarray(env.nf["f_us_bkt_r20"][t], dtype=np.float64)
    fsq_row = np.asarray(env.nf["f_fh_sweet_qoq"][t], dtype=np.float64)
    fc_row = np.asarray(env.nf["fh_cnt"][t], dtype=np.float64)
    pm_row = np.asarray(env.nf["pm_prev4q_max"][t], dtype=np.float64)
    hmz_row = np.asarray(env.nf["f_heat_mainline_z120"][t], dtype=np.float64)
    rlag_row = np.asarray(env.nf["retail_lag_pct"][t], dtype=np.float64)
    r5_row = np.asarray(env.nf["r5"][t], dtype=np.float64)
    r20_row = np.asarray(env.nf["r20"][t], dtype=np.float64)
    r60_row = np.asarray(env.nf["r60"][t], dtype=np.float64)
    av_row = np.asarray(env.nf["amt5v20"][t], dtype=np.float64)
    r1_row = np.asarray(env.nf["r1"][t], dtype=np.float64)

    xq_row = env.v6_row("g_xq_surge_s20", t)
    gb_row = env.v6_row("g_gb_euph_s20", t)
    lh_row = env.v6_row("g_lhb_lhasa_crowd_s20", t)
    bf_row = env.v6_row("a_br_first_cov_s30", t)
    e20_row = env.v6_row("d_is_20cm_elastic", t)
    wb_row = env.v6_row("d_washout_bell_s20", t)
    vw_row = env.v6_row("f_vwap_support_rate_s20", t)
    clv_row = env.v6_row("f_macro_clv_s20", t)

    cands: list[dict] = []
    for j_np in cjs:
        j = int(j_np)
        k2 = int(sw2_t[j])
        k3 = int(sw3_t[j])
        il = float(env.k2_inst3_t1[t, k2]) if 0 <= k2 < env.K2 else np.nan
        sk = float(env.k2_strk[t, k2]) if 0 <= k2 < env.K2 else 0.0

        # R1: 180d big-cycle structure & right-side breakout
        p18, bk18, rlv = p18_row[j], bk18_row[j], _fin(rlag_row[j], 0.0)
        r1_pt = 0
        if np.isfinite(bk18) and np.isfinite(p18):
            if bk18 >= 0.88 and p18 <= 0.92:
                r1_pt = 10
            elif 0.55 <= p18 <= 0.88:
                r1_pt = 7
            elif p18 < 0.45:
                r1_pt = 4
            if p18 > 0.92 and rlv >= 0.70:
                r1_pt -= 10

        # R2: Intra-SW2 dragon leadership & institutional liquidity capacity
        i20, i60, amv = i20_row[j], i60_row[j], float(a20[j])
        r2_pt = 0
        if np.isfinite(i20):
            if i20 >= 0.85:
                r2_pt += 8
            elif i20 >= 0.65:
                r2_pt += 5
            elif i20 < 0.45:
                r2_pt -= 4
        if np.isfinite(i60) and i60 >= 0.75:
            r2_pt += 4
        if amv >= 8.0:
            r2_pt += 5
        elif amv >= 4.0:
            r2_pt += 3

        # R3: Bull MA alignment & intraday VWAP support
        ac_v, m20_v, m60_v, sl_v = ac_row[j], m20_row[j], m60_row[j], sl5_row[j]
        bull = np.isfinite(m20_v) and np.isfinite(m60_v) and np.isfinite(sl_v) and (ac_v > m20_v) and (m20_v > m60_v) and (sl_v > 0)
        ab20 = np.isfinite(m20_v) and (ac_v > m20_v)
        r3_pt = (8 if bull else (-14 if not ab20 else 0)) + (6 if _fin(vw_row[j], 0.0) >= 0.76 else 0)

        # R4: 3-Layer Institutional Lead minus Retail Lag (_t1 causal, direct finite check)
        if np.isfinite(il):
            r4_pt = 10 if il >= 0.50 else (5 if il > 0.0 else (-14 if il < -0.20 else -5))
        else:
            r4_pt = -5

        # R5: Broker first coverage acceleration & industry report crowding filter
        bfv = _fin(bf_row[j], 0.0)
        r5_pt = (8 if bfv >= 0.90 else (5 if bfv >= 0.46 else 0)) - (8 if _fin(ip95_row[j], 0.0) >= 1.0 else 0)

        # R6: US cross-market mapping tailwind & 60d scissors
        ub60, ub20, us60 = ub60_row[j], ub20_row[j], us60_row[j]
        r6_pt = 0
        if _fin(ub60, -9.0) >= 0.10:
            r6_pt += 8
        elif _fin(ub20, -9.0) >= 0.04:
            r6_pt += 4
        elif np.isfinite(ub20) and ub20 < 0.0:
            r6_pt -= 10
        if _fin(us60, -9.0) >= 0.10:
            r6_pt += 4

        # R7: Public fund QoQ sweet spot & Rule-6 dual scenario
        fsq, fc, pm = _fin(fsq_row[j], 0.0), _fin(fc_row[j], 0.0), _fin(pm_row[j], 0.0)
        dd, m4 = _fin(dd120_row[j], 0.0), _fin(mr40_row[j], 0.0)
        r7_pt = (8 if fsq >= 0.983 else (4 if fsq >= 0.788 else 0))
        if (m4 >= 0.50 and _fin(i20, 0.0) >= 0.70) or (fc <= 60.0 and pm <= 2.0 and dd <= -0.25):
            r7_pt += 4

        # R8: 20cm elastic board & washout bell structure
        r8_pt = (el20_pts if env.is_20cm[j] else 0) + (8 if _fin(e20_row[j], 0.0) >= 0.83 else 0) + (4 if _fin(wb_row[j], 0.0) >= 0.78 else 0)

        # R9: Crowding filter fixed (Deadlock 1): trigger only when inst_lead3 < 0, capped at -8
        if r9_mode == "V2":
            r9_pt = -24 if (fc >= 200.0 and pm >= 3.0) else (-10 if (fc >= 120.0 and pm >= 2.0) else 0)
        elif r9_mode == "CAP8":
            r9_pt = -8 if (fc >= 200.0 and pm >= 3.0) else (-4 if (fc >= 120.0 and pm >= 2.0) else 0)
        else:  # INST_CAP8: only penalize when institutions actively distributing (il < 0)
            dist = np.isfinite(il) and (il < 0.0)
            r9_pt = (-8 if (fc >= 200.0 and pm >= 3.0) else (-4 if (fc >= 120.0 and pm >= 2.0) else 0)) if dist else 0

        # R10: Anti-euphoria / Lhasa crowding / SW2 streak overheat (capped at r10_cap to prevent -38..-96 nuke)
        xq_raw, gb_raw, lh_raw = xq_row[j], gb_row[j], lh_row[j]
        xq_n, gb_n, lh_n = _fin(xq_raw, 0.0), _fin(gb_raw, 0.0), _fin(lh_raw, 0.0)
        r10_raw = (
            (-24 if xq_n >= 0.493 else (-10 if xq_n >= 0.490 else 0))
            + (-18 if gb_n >= 0.877 else (-6 if gb_n >= 0.495 else 0))
            + (-24 if lh_n >= 0.882 else (-8 if lh_n >= 0.464 else 0))
            - (14 if sk > 0.0 else 0)
            - (6 if _fin(hmz_row[j], 0.0) >= 3.66 else 0)
            - (10 if (np.isnan(xq_raw) and np.isnan(gb_raw)) else 0)
        )
        r10_pt = max(r10_raw, r10_cap) if r10_cap < 0 else r10_raw

        # R11: Removed completely in V2.1 (Deadlock 2 fix); only kept for V2 baseline ablation row
        r11_pt = 0
        r5v, r60v, av, clvv = _fin(r5_row[j], 0.0), _fin(r60_row[j], 0.0), _fin(av_row[j], 0.0), _fin(clv_row[j], 0.0)
        if r11_mode == "V2":
            r11_pt += -16 if r5v >= 0.113 else (-6 if r5v >= 0.08 else 0)
            if r60v >= 0.55:
                r11_pt -= 8
            if av >= 1.55:
                r11_pt -= 12
            if clvv >= 0.90:
                r11_pt -= 10

        cb_pt = int(concept_bonus_row[j]) if concept_bonus_row is not None else 0
        tot = BASE_SCORE + r1_pt + r2_pt + r3_pt + r4_pt + r5_pt + r6_pt + r7_pt + r8_pt + r9_pt + r10_pt + r11_pt + cb_pt
        scores[j] = int(tot)
        cands.append({
            "j": j,
            "score": int(tot),
            "brk180": _fin(bk18, 0.0),
            "pos180": _fin(p18, 0.0),
            "amt20_yi": round(amv, 2),
            "r20": _fin(r20_row[j], 0.0),
            "r1": _fin(r1_row[j], 0.0),
            "r5": r5v,
            "r60": r60v,
            "sw2_inst_l3_t1": round(il, 3) if np.isfinite(il) else None,
            "sw2_rk20": int(env.sw2_rk20_fast[t, k2]) if 0 <= k2 < env.K2 else 999,
            "sw2_rk60": int(env.sw2_rk60_fast[t, k2]) if 0 <= k2 < env.K2 else 999,
            "sw3_rk20": int(env.sw3_rk20[t, k3]) if 0 <= k3 < env.K3 else 999,
            "sw2_streak": int(sk),
            "fh_cnt": int(fc),
            "pm_prev4q": int(pm),
            "us_bkt60": round(_fin(ub60, 0.0), 4) if np.isfinite(ub60) else None,
            "breakdown": {
                "R1_cycle_180d": int(r1_pt),
                "R2_sw2_lead_liq": int(r2_pt),
                "R3_trend_vwap": int(r3_pt),
                "R4_inst_lead3_t1": int(r4_pt),
                "R5_broker_cov": int(r5_pt),
                "R6_us_mapping": int(r6_pt),
                "R7_chip_dual": int(r7_pt),
                "R8_20cm_washout": int(r8_pt),
                "R9_crowd_inst": int(r9_pt),
                "R10_anti_euph": int(r10_pt),
            },
        })

    cands.sort(key=lambda d: (d["score"], d["brk180"], d["amt20_yi"], -d["j"]), reverse=True)
    return cands, scores


def _compute_entry_mfe(env: d21.S3V21Env, sig_t: int, ent_t: int, j: int, px_e: float) -> dict:
    """Compute pure buy-point MFE & post-entry volume surge relative to pre-entry amt20."""
    ah_col = env.nf["adj_high"]
    amt_col = env.nf["amount_yuan"]
    pre_amt = float(env.nf["amt20_yi"][sig_t, j]) * 1e8

    def _mfe(w: int) -> float:
        hi = np.asarray(ah_col[ent_t:min(env.T, ent_t + w), j], dtype=np.float64)
        hi = hi[np.isfinite(hi) & (hi > 0)]
        return round((float(np.max(hi)) / px_e - 1.0) * 100.0, 2) if len(hi) else 0.0

    def _vx(w: int) -> float:
        am = np.asarray(amt_col[ent_t:min(env.T, ent_t + w), j], dtype=np.float64)
        am = am[np.isfinite(am) & (am > 0)]
        return round(float(np.max(am)) / max(pre_amt, 1.0), 2) if len(am) and pre_amt > 0 else 0.0

    return {
        "mfe_h_20": _mfe(20),
        "mfe_h_40": _mfe(40),
        "mfe_h_60": _mfe(60),
        "vol_x_40": _vx(40),
        "vol_x_60": _vx(60),
    }


def simulate_v21(
    env: d21.S3V21Env,
    pit_names: dict[str, list[tuple[str, str, str]]],
    d_start: str,
    d_end: str | None = None,
    rt_bps: int = 30,
    thr: int = ENTRY_THRESHOLD,
    bear_mode: str = "G1B",
    bear_exit: str = "force",
    be_trig: float | None = LOCKED_BE_TRIG,
    be_buf: float = 0.0,
    use_climax: bool = True,
    sector_mode: str = "SW2_OR_SW3_FAST",
    r9_mode: str = "INST_CAP8",
    r10_cap: int = -16,
    r11_mode: str = "NONE",
    el20_pts: int = 4,
    min_dl: int = LOCKED_MIN_DL,
    concept_bonus_mat: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Single-slot daily causal simulator with BREAKEVEN_GUARD, DtDefer & MFE tracking."""
    c_buy, c_sell = cost_pair(rt_bps)
    t_start = int(np.searchsorted(env.dates, d_start, side="left"))
    t_end = (int(np.searchsorted(env.dates, d_end, side="right")) - 1) if d_end else (env.T - 1)

    bear_on = env.g1b if bear_mode == "G1B" else env.g1c
    nav_ret = np.zeros(env.T, dtype=np.float64)
    trades: list[dict] = []
    pos_cur: dict | None = None
    cooldown_until = -1

    diag = {
        "n_bear_on_days": 0, "n_days_with_passing": 0, "passing_counts": [],
        "gap_skips": 0, "cascade_rank2_or_3_picks": 0, "cash_all3_gap_blocks": 0,
    }

    for t in range(t_start, t_end + 1):
        ds_t = str(env.dates[t])
        ht_t = env.nf["has_trade"][t]
        ao_t = env.nf["adj_open"][t]
        ac_t = env.nf["adj_close"][t]
        ah_t = env.nf["adj_high"][t]

        # 1. Execute pending exit at today's open (DtDefer until sellable_day)
        if pos_cur is not None and pos_cur["exit_rsn"]:
            j = pos_cur["j"]
            sell_ok = bool(ht_t[j]) and bool(env.nf["sellable_day"][t, j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0
            if sell_ok:
                px_x = float(ao_t[j])
                nav_ret[t] = (px_x / pos_cur["prev_val"]) * (1.0 - c_sell) - 1.0
                net_ret = (px_x * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                c3_cum = float(np.prod(1.0 + env.c3_ret[pos_cur["ent_t"]:t + 1]) - 1.0)
                trades.append({
                    **pos_cur["meta"],
                    "exit_date": ds_t,
                    "hold_days": int(t - pos_cur["ent_t"]),
                    "ret": round(float(net_ret), 6),
                    "ret_pct": round(float(net_ret * 100.0), 2),
                    "peak_ret_pct": round(float(pos_cur["peak_h"] * 100.0), 2),
                    "csi300_ret_pct": round(float(c3_cum * 100.0), 2),
                    "reason": pos_cur["exit_rsn"],
                    "exit_reason": pos_cur["exit_rsn"],
                    "exit_px": round(px_x, 6),
                    "exit_adj_px": round(px_x, 6),
                    "exit_px_type": "OPEN",
                })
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
                    c3_cum = float(np.prod(1.0 + env.c3_ret[pos_cur["ent_t"]:t + 1]) - 1.0)
                    trades.append({
                        **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                        "ret": round(float(net_ret), 6), "ret_pct": round(float(net_ret * 100.0), 2),
                        "peak_ret_pct": round(float(pos_cur["peak_h"] * 100.0), 2),
                        "csi300_ret_pct": round(float(c3_cum * 100.0), 2),
                        "reason": pos_cur["exit_rsn"], "exit_reason": pos_cur["exit_rsn"],
                        "exit_px": round(cx, 6), "exit_adj_px": round(cx, 6), "exit_px_type": "CLOSE",
                    })
                    pos_cur = None
                continue

        # 2. Entry if flat, after cooldown, and bear switch ON on signal day t-1
        if pos_cur is None and t >= cooldown_until and t > t_start and t < t_end and bool(bear_on[t - 1]):
            ts = t - 1
            diag["n_bear_on_days"] += 1
            cb_r = concept_bonus_mat[ts] if concept_bonus_mat is not None else None
            cands, _ = score_day_candidates_v21(
                env, ts, require_sector=True, sector_mode=sector_mode,
                r9_mode=r9_mode, r10_cap=r10_cap, r11_mode=r11_mode,
                el20_pts=el20_pts, min_dl=min_dl, concept_bonus_row=cb_r,
            )
            passing = [c for c in cands if c["score"] >= thr]
            if passing:
                diag["n_days_with_passing"] += 1
                diag["passing_counts"].append(len(passing))
                buy_t = env.nf["buyable_day"][t]
                ac_ts = env.nf["adj_close"][ts]
                r20_ts = env.nf["r20"][ts]
                picked = False
                for rk_i, cand in enumerate(passing[:3], 1):
                    j = cand["j"]
                    if not (bool(ht_t[j]) and bool(buy_t[j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0):
                        continue
                    px_e = float(ao_t[j])
                    gap = (px_e / float(ac_ts[j]) - 1.0) if (np.isfinite(ac_ts[j]) and ac_ts[j] > 0) else 0.0
                    if gap > 0.08 or (np.isfinite(r20_ts[j]) and float(r20_ts[j]) > 0.0 and gap > 0.05):
                        diag["gap_skips"] += 1
                        continue
                    cx = float(ac_t[j]) if (bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0) else px_e
                    hx = float(ah_t[j]) if (bool(ht_t[j]) and np.isfinite(ah_t[j]) and ah_t[j] > 0) else cx
                    nav_ret[t] = (cx / px_e) / (1.0 + c_buy) - 1.0
                    if rk_i >= 2:
                        diag["cascade_rank2_or_3_picks"] += 1
                    ds_sig = str(env.dates[ts])
                    c6 = str(env.codes[j])
                    k1 = int(env.nf["sw1"][ts, j])
                    k2 = int(env.nf["sw2"][ts, j])
                    k3 = int(env.nf["sw3"][ts, j])
                    mfe_d = _compute_entry_mfe(env, ts, t, j, px_e)
                    pos_cur = {
                        "j": j, "ent_t": t, "px_e": px_e, "prev_val": cx,
                        "peak_g": cx / px_e - 1.0, "peak_h": hx / px_e - 1.0, "exit_rsn": "",
                        "meta": {
                            "j": j, "code": c6, "ticker": str(env.tickers[j]),
                            "name": s3d.lookup_pit_name(c6, ds_sig, pit_names, c6),
                            "sw1": env.sw1_names[k1] if 0 <= k1 < env.K1 else "未知",
                            "sw2": env.sw2_names[k2] if 0 <= k2 < env.K2 else "未知",
                            "sw3": env.sw3_names[k3] if 0 <= k3 < env.K3 else "未知",
                            "signal_date": ds_sig, "entry_date": ds_t, "year": int(ds_t[:4]),
                            "pick_rank": rk_i, "open_gap_pct": round(gap * 100.0, 2),
                            "score": cand["score"],
                            "entry_px": round(px_e, 6), "entry_adj_px": round(px_e, 6),
                            **cand["breakdown"],
                            "brk180": round(cand["brk180"], 4), "pos180": round(cand["pos180"], 4),
                            "amt20_yi": cand["amt20_yi"], "sw2_inst_l3_t1": cand["sw2_inst_l3_t1"],
                            "sw2_rk20": cand["sw2_rk20"], "sw2_rk60": cand["sw2_rk60"], "sw3_rk20": cand["sw3_rk20"],
                            "fh_cnt": cand["fh_cnt"], "pm_prev4q": cand["pm_prev4q"],
                            "score_detail": json.dumps(cand["breakdown"], ensure_ascii=False),
                            **mfe_d,
                        },
                    }
                    picked = True
                    break
                if not picked:
                    diag["cash_all3_gap_blocks"] += 1
            continue

        # 3. EOD mark & exit decision tree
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
                elif bear_exit == "force_if_weak" and (not bool(bear_on[t])) and np.isfinite(m_v) and cx < m_v:
                    pos_cur["exit_rsn"] = "BEAR_WEAK_EXIT"
                elif be_trig is not None and hd >= 1 and pos_cur["peak_h"] >= be_trig and cur_ret <= be_buf:
                    pos_cur["exit_rsn"] = "BREAKEVEN_GUARD"
                elif hd >= LOCKED_MIN_HOLD and np.isfinite(m_v) and np.isfinite(sl_v) and cx < m_v and sl_v < 0.0:
                    pos_cur["exit_rsn"] = "MA20_SLOPE_NEG"
                elif use_climax and pos_cur["peak_g"] >= 0.40 and hd >= 5:
                    rl_v = _fin(env.nf["retail_lag_pct"][t, j], 0.0)
                    xq_v = _fin(env.ex["xq_surge"][t, j], 0.0)
                    x5_v = _fin(env.ex["xq_cnt5"][t, j], 0.0)
                    am_v = _fin(env.nf["amt_ratio20"][t, j], 0.0)
                    up_v = _fin(env.nf["upsh_1d"][t, j], 0.0)
                    r1_v = _fin(env.nf["r1"][t, j], 0.0)
                    if (rl_v >= 0.85 and xq_v >= 2.5 and x5_v >= 3.0) or (am_v >= 2.5 and up_v >= 0.40 and r1_v < 0.0):
                        pos_cur["exit_rsn"] = "CLIMAX_CIRCUIT"
                elif hd >= LOCKED_MAX_HOLD:
                    pos_cur["exit_rsn"] = f"MAX_HOLD_{LOCKED_MAX_HOLD}"
            elif gv_flag:
                pos_cur["exit_rsn"] = "NOFIN_GOV_EXIT"

            if t == t_end and pos_cur is not None:
                px_eod = float(pos_cur["prev_val"])
                net_ret = (px_eod * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                c3_cum = float(np.prod(1.0 + env.c3_ret[pos_cur["ent_t"]:t + 1]) - 1.0)
                rsn_eod = pos_cur["exit_rsn"] or "EOD_OPEN"
                trades.append({
                    **pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]),
                    "ret": round(float(net_ret), 6), "ret_pct": round(float(net_ret * 100.0), 2),
                    "peak_ret_pct": round(float(pos_cur["peak_h"] * 100.0), 2),
                    "csi300_ret_pct": round(float(c3_cum * 100.0), 2),
                    "reason": rsn_eod, "exit_reason": rsn_eod,
                    "exit_px": round(px_eod, 6), "exit_adj_px": round(px_eod, 6), "exit_px_type": "CLOSE",
                })
                pos_cur = None

    return pd.DataFrame(trades), nav_ret, diag


def mfe_summary(sub: pd.DataFrame) -> dict:
    if sub.empty:
        return {
            "n_trades": 0, "mfe40_ge40_pct": None, "mfe60_ge40_pct": None,
            "mfe60_ge40_vol2x_pct": None, "mfe40_ge20_pct": None,
            "flop20_lt5_pct": None, "med_mfe40_pct": None, "med_mfe60_pct": None, "med_vol_x_60": None,
        }
    m20 = sub["mfe_h_20"].to_numpy(dtype=np.float64)
    m40 = sub["mfe_h_40"].to_numpy(dtype=np.float64)
    m60 = sub["mfe_h_60"].to_numpy(dtype=np.float64)
    vx60 = sub["vol_x_60"].to_numpy(dtype=np.float64)
    return {
        "n_trades": int(len(sub)),
        "mfe40_ge40_pct": round(float(np.mean(m40 >= 40.0) * 100.0), 2),
        "mfe60_ge40_pct": round(float(np.mean(m60 >= 40.0) * 100.0), 2),
        "mfe60_ge40_vol2x_pct": round(float(np.mean((m60 >= 40.0) & (vx60 >= 2.0)) * 100.0), 2),
        "mfe40_ge20_pct": round(float(np.mean(m40 >= 20.0) * 100.0), 2),
        "flop20_lt5_pct": round(float(np.mean(m20 < 5.0) * 100.0), 2),
        "med_mfe40_pct": round(float(np.median(m40)), 2),
        "med_mfe60_pct": round(float(np.median(m60)), 2),
        "med_vol_x_60": round(float(np.median(vx60)), 2),
    }


def window_stats(
    trades_df: pd.DataFrame, nav_ret: np.ndarray, c3_ret: np.ndarray,
    dates: np.ndarray, d_lo: str, d_hi: str, rt_bps: int = 30,
) -> dict:
    mask = (dates >= d_lo) & (dates <= d_hi)
    r_sub, c_sub = nav_ret[mask], c3_ret[mask]
    nav = np.cumprod(1.0 + r_sub) if len(r_sub) else np.array([1.0])
    c_nav = np.cumprod(1.0 + c_sub) if len(c_sub) else np.array([1.0])
    tot_ret = (float(nav[-1]) - 1.0) * 100.0
    c3_tot = (float(c_nav[-1]) - 1.0) * 100.0
    nav_p = np.insert(nav, 0, 1.0)
    mdd = float(np.min(nav_p / np.maximum.accumulate(nav_p) - 1.0)) * 100.0

    sub = trades_df[(trades_df["signal_date"] >= d_lo) & (trades_df["signal_date"] <= d_hi)].copy() if len(trades_df) else pd.DataFrame()
    if not len(sub):
        return {
            "n_trades": 0, "win_rate_pct": None, "profit_loss_ratio": None,
            "ret_pct": round(tot_ret, 2), "csi300_pct": round(c3_tot, 2),
            "excess_pct": round(tot_ret - c3_tot, 2), "mdd_pct": round(mdd, 2),
            "true_dragon_hits": 0, "true_dragon_hit_rate_pct": None,
            **{k: v for k, v in mfe_summary(sub).items() if k != "n_trades"},
        }

    closed = sub[sub["exit_px_type"] == "OPEN"].copy() if "exit_px_type" in sub.columns else sub.copy()
    ev = evaluate_trades(closed, fee_round_trip=rt_bps / 10000.0)["summary_all"] if len(closed) else {}
    rets = sub["ret"].to_numpy(dtype=np.float64)
    wins, losses = rets[rets > 0.0], rets[rets <= 0.0]
    plr_nav = round(float(wins.mean() / abs(losses.mean())), 3) if len(wins) and len(losses) else (999.0 if len(wins) else 0.0)
    mfe_d = mfe_summary(sub)
    mfe_d.pop("n_trades", None)
    return {
        "n_trades": int(len(sub)),
        "win_rate_pct": round(float(np.mean(rets > 0.0) * 100.0), 2),
        "profit_loss_ratio": plr_nav,
        "mean_ret_pct": round(float(np.mean(rets) * 100.0), 2),
        "median_ret_pct": round(float(np.median(rets) * 100.0), 2),
        "avg_hold_days": round(float(sub["hold_days"].mean()), 1),
        "ret_pct": round(tot_ret, 2),
        "csi300_pct": round(c3_tot, 2),
        "excess_pct": round(tot_ret - c3_tot, 2),
        "mdd_pct": round(mdd, 2),
        "true_dragon_hits": ev.get("true_dragon_hits", 0),
        "true_dragon_hit_rate_pct": ev.get("true_dragon_hit_rate_pct"),
        "median_top1_ret_pct": ev.get("median_top1_ret_pct"),
        "median_top5_med_ret_pct": ev.get("median_top5_med_ret_pct"),
        "median_top20_med_ret_pct": ev.get("median_top20_med_ret_pct"),
        "median_gap_to_top1_pct": ev.get("median_gap_to_top1_pct"),
        "median_gap_to_top5_med_pct": ev.get("median_gap_to_top5_med_pct"),
        "median_gap_to_top20_med_pct": ev.get("median_gap_to_top20_med_pct"),
        **mfe_d,
    }

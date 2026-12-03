#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v2_backtest.py
Candidate extractors, 8-exit-tree simulator, 30+ IS factor scan,
D15 evaluation, neighborhood sensitivity, truncation parity, and V23.0 integration
for Engine 3 V2 (Prototypes A/B/C1/C2).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from e3v2_eval import (
    EX924_HI,
    EX924_LO,
    PERIODS_8Y,
    PERIODS_30CM,
    PERIODS_IR,
    audit_v23_integration,
    discover_is_factors,
    eval_d15_series,
)


def is_tox_reg_blocked(d: dict[str, Any], ti: int, c6: str, buy_mode: str = "EOD") -> bool:
    """Strictly causal 90d toxic notice and 10d regulatory inquiry shield."""
    dt_s = str(d["dates"][ti])
    cutoff_ts = f"{dt_s} 14:45:00" if buy_mode == "EOD" else f"{dt_s} 09:25:00"
    idx90 = max(0, ti - 90)
    d90 = f"{d['dates'][idx90]} 00:00:00"
    idx10 = max(0, ti - 10)
    d10 = f"{d['dates'][idx10]} 00:00:00"

    t_arr = d["tox_dt_by_code"].get(c6)
    if t_arr is not None and len(t_arr):
        p_hi = int(np.searchsorted(t_arr, cutoff_ts, side="left"))
        p_lo = int(np.searchsorted(t_arr, d90, side="left"))
        if p_hi > p_lo:
            return True

    r_arr = d["reg_dt_by_code"].get(c6)
    if r_arr is not None and len(r_arr):
        p_hi = int(np.searchsorted(r_arr, cutoff_ts, side="left"))
        p_lo = int(np.searchsorted(r_arr, d10, side="left"))
        if p_hi > p_lo:
            return True
    return False


def _first_sellable_close(d: dict[str, Any], start_ti: int, j: int, max_scan: int = 8) -> tuple[int, float]:
    T = d["T"]
    ht, ac, is_ldt = d["has_trade"], d["adj_close"], d["is_locked_dt"]
    for tc in range(start_ti, min(T, start_ti + max_scan)):
        if ht[tc, j] and (not is_ldt[tc, j]) and np.isfinite(ac[tc, j]) and ac[tc, j] > 0:
            return tc, float(ac[tc, j])
    return -1, np.nan


def sim_exit_tree(d: dict[str, Any], buy_ti: int, j: int, buy_mode: str = "EOD") -> dict[str, Any]:
    """
    Simulate 8 strictly causal exit rules from buy_ti (T+1 onward):
    - Fixed holds: H1_C, H2_C, H3_C, H5_C
    - Burst TP + ZT ride + breakdown stop: TP10_ZTR, TP15_ZTR, TP20_ZTR
    - Pure EOD burst + breakdown stop: EOD_BURST
    """
    T = d["T"]
    ht, ao, ah, al, ac = d["has_trade"], d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    is_zt, is_dt, is_ldt = d["is_zt"], d["is_dt"], d["is_locked_dt"]
    ma5 = d["ma5"]

    p_in = float(ac[buy_ti, j] if buy_mode == "EOD" else ao[buy_ti, j])
    if not (np.isfinite(p_in) and p_in > 0):
        return {}

    entry_low = float(al[buy_ti, j]) if (np.isfinite(al[buy_ti, j]) and al[buy_ti, j] > 0) else p_in * 0.94
    res: dict[str, Any] = {}

    # 1. Fixed holds H1_C, H2_C, H3_C, H5_C
    for h in (1, 2, 3, 5):
        tc = buy_ti + h
        if tc >= T:
            res[f"g_H{h}_C"] = np.nan
            res[f"ex_H{h}_C"] = -1
        else:
            ex_i, px = _first_sellable_close(d, tc, j)
            res[f"g_H{h}_C"] = (px / p_in - 1.0) if ex_i > buy_ti else np.nan
            res[f"ex_H{h}_C"] = ex_i

    # 2. Intraday Burst TP (10% / 15% / 20%) + ZT Ride + Breakdown/Hard Stop (max 5d)
    for tp_pct, lbl in [(0.10, "TP10_ZTR"), (0.15, "TP15_ZTR"), (0.20, "TP20_ZTR")]:
        target = p_in * (1.0 + tp_pct)
        ex_i, ex_px = -1, np.nan
        riding_zt = False
        max_h = min(T - 1, buy_ti + 5)
        for tc in range(buy_ti + 1, max_h + 1):
            if not ht[tc, j]:
                continue
            sellable_open = not is_ldt[tc, j] and np.isfinite(ao[tc, j])
            sellable_close = not is_ldt[tc, j] and np.isfinite(ac[tc, j])

            if riding_zt:
                if is_zt[tc, j]:
                    if tc == max_h and sellable_close:
                        ex_i, ex_px = tc, float(ac[tc, j])
                    continue
                if sellable_close:
                    ex_i, ex_px = tc, float(ac[tc, j])
                    break
                continue

            # Check TP touch intraday (conservative fill at max(open, target), never daily high!)
            if np.isfinite(ah[tc, j]) and ah[tc, j] >= target:
                if is_zt[tc, j]:
                    riding_zt = True
                    if tc == max_h and sellable_close:
                        ex_i, ex_px = tc, float(ac[tc, j])
                    continue
                if np.isfinite(ao[tc, j]) and ao[tc, j] >= target and sellable_open:
                    ex_i, ex_px = tc, float(ao[tc, j])
                    break
                if sellable_close:
                    ex_i, ex_px = tc, target
                    break

            # Stop loss / breakdown at close
            if sellable_close:
                c_px = float(ac[tc, j])
                hard_stop = (c_px / p_in - 1.0) <= -0.08
                brk_low = c_px < entry_low * 0.99
                if hard_stop or brk_low or tc == max_h:
                    ex_i, ex_px = tc, c_px
                    break

        if ex_i == -1 and buy_ti + 1 < T:
            ex_i, ex_px = _first_sellable_close(d, min(T - 1, buy_ti + 5), j)
        res[f"g_{lbl}"] = (ex_px / p_in - 1.0) if (ex_i > buy_ti and np.isfinite(ex_px)) else np.nan
        res[f"ex_{lbl}"] = ex_i

    # 3. Pure EOD Burst + Breakdown Stop (zero intraday limit fill assumption, max 5d)
    burst_thr = 0.15 if d["board_id"][j] == 4 else 0.10
    ex_i, ex_px = -1, np.nan
    max_h = min(T - 1, buy_ti + 5)
    for tc in range(buy_ti + 1, max_h + 1):
        if not ht[tc, j] or is_ldt[tc, j] or not np.isfinite(ac[tc, j]):
            continue
        c_px = float(ac[tc, j])
        cum_r = c_px / p_in - 1.0
        day_r = float(d["ret1"][tc, j]) if np.isfinite(d["ret1"][tc, j]) else 0.0
        # If ZT, hold for continuation unless final day
        if is_zt[tc, j] and tc < max_h:
            continue
        if cum_r >= burst_thr or day_r >= burst_thr:
            ex_i, ex_px = tc, c_px
            break
        if cum_r <= -0.08 or c_px < entry_low * 0.99 or (tc >= buy_ti + 2 and np.isfinite(ma5[tc, j]) and c_px < float(ma5[tc, j])):
            ex_i, ex_px = tc, c_px
            break
        if tc == max_h:
            ex_i, ex_px = tc, c_px
            break
    if ex_i == -1 and buy_ti + 1 < T:
        ex_i, ex_px = _first_sellable_close(d, min(T - 1, buy_ti + 5), j)
    res["g_EOD_BURST"] = (ex_px / p_in - 1.0) if (ex_i > buy_ti and np.isfinite(ex_px)) else np.nan
    res["ex_EOD_BURST"] = ex_i

    return res


def _pick_best_active_theme(d: dict[str, Any], ti: int, j: int, strict_lt: bool = True) -> tuple[int, dict[str, Any]] | None:
    """Find stock j's strongest linked canonical theme strictly PIT at day ti."""
    av = d["theme_avail_ti"][j]
    linked_ks = np.flatnonzero(av < ti) if strict_lt else np.flatnonzero(av <= ti)
    if len(linked_ks) == 0:
        return None
    best_k = -1
    best_score = -1e9
    for k in linked_ks:
        rk5 = float(d["th_rk_r5"][ti, k])
        rk3 = float(d["th_rk_r3"][ti, k])
        zt3 = int(d["th_zt_3d"][ti, k])
        zt1 = int(d["th_zt_cnt"][ti, k])
        drg_s = int(d["th_dragon_streak"][ti, k])
        drg_r10 = float(d["th_dragon_r10"][ti, k])
        drg_hr = float(d["th_dragon_min_hr10"][ti, k])
        w2 = bool(d["th_dragon_wave2"][ti, k])
        # Base qualification: theme ranked top 30% over 3d/5d OR active ZT cluster
        if not (rk5 >= 0.70 or rk3 >= 0.75 or zt3 >= 3):
            continue
        sc = rk5 * 2.0 + rk3 * 1.5 + zt3 * 0.25 + drg_s * 0.5 + (1.0 if w2 else 0.0) + (1.0 if drg_hr <= 25.0 else 0.0)
        if sc > best_score:
            best_score = sc
            best_k = int(k)
    if best_k < 0:
        return None

    n_linked_themes = int(len(linked_ks))
    src_mask = int(d["theme_src_mask"][j, best_k])
    c6 = str(d["codes"][j])
    th_name = d["themes"][best_k]
    mp = d["mainop_max_pct"].get((c6, th_name))
    mainop_pct = float(mp[1]) if (mp and mp[0] <= ti) else 0.0

    info = {
        "theme": th_name,
        "theme_k": best_k,
        "n_linked_themes": n_linked_themes,
        "src_mask": src_mask,
        "mainop_pct": mainop_pct,
        "th_rk_r1": float(d["th_rk_r1"][ti, best_k]),
        "th_rk_r3": float(d["th_rk_r3"][ti, best_k]),
        "th_rk_r5": float(d["th_rk_r5"][ti, best_k]),
        "th_rk_r10": float(d["th_rk_r10"][ti, best_k]),
        "th_ew_r3": float(d["th_ew_r3"][ti, best_k]) if np.isfinite(d["th_ew_r3"][ti, best_k]) else 0.0,
        "th_ew_r5": float(d["th_ew_r5"][ti, best_k]) if np.isfinite(d["th_ew_r5"][ti, best_k]) else 0.0,
        "th_zt_cnt": int(d["th_zt_cnt"][ti, best_k]),
        "th_zt_3d": int(d["th_zt_3d"][ti, best_k]),
        "th_zt_5d": int(d["th_zt_5d"][ti, best_k]),
        "th_hot_days_5d": int(d["th_hot_days_5d"][ti, best_k]),
        "th_hot_streak": int(d["th_hot_streak"][ti, best_k]),
        "th_dragon_streak": int(d["th_dragon_streak"][ti, best_k]),
        "th_dragon_r10": float(d["th_dragon_r10"][ti, best_k]),
        "th_dragon_r20": float(d["th_dragon_r20"][ti, best_k]),
        "th_dragon_min_hr10": float(d["th_dragon_min_hr10"][ti, best_k]),
        "th_dragon_yizi": bool(d["th_dragon_yizi"][ti, best_k]),
        "th_dragon_wave2": bool(d["th_dragon_wave2"][ti, best_k]),
        "th_dragon_break": bool(d["th_dragon_break"][ti, best_k]),
        "th_bj_peer_up": bool(d["th_bj_peer_up"][ti, best_k]),
        "th_c20_peer_zt": bool(d["th_c20_peer_zt"][ti, best_k]),
        "th_heat_z20": float(d["th_heat_z20"][ti, best_k]),
    }
    return best_k, info


def _common_stock_features(d: dict[str, Any], sig_ti: int, buy_ti: int, j: int, buy_mode: str, th_info: dict[str, Any]) -> dict[str, Any]:
    ac = d["adj_close_ff"]
    r5_prev = float(ac[sig_ti - 1, j] / ac[sig_ti - 6, j] - 1.0) if sig_ti >= 6 and ac[sig_ti - 6, j] > 0 else 0.0
    r10_prev = float(ac[sig_ti - 1, j] / ac[sig_ti - 11, j] - 1.0) if sig_ti >= 11 and ac[sig_ti - 11, j] > 0 else 0.0
    r5_sig = float(d["r5"][sig_ti, j]) if np.isfinite(d["r5"][sig_ti, j]) else 0.0
    r10_sig = float(d["r10"][sig_ti, j]) if np.isfinite(d["r10"][sig_ti, j]) else 0.0
    zt_prev5 = int(np.sum(d["is_zt"][max(0, sig_ti - 5) : sig_ti, j]))

    row = {
        "sig_ti": sig_ti,
        "sig_date": str(d["dates"][sig_ti]),
        "buy_ti": buy_ti,
        "buy_date": str(d["dates"][buy_ti]),
        "buy_mode": buy_mode,
        "j": j,
        "code": str(d["codes"][j]),
        "ticker": str(d["tickers"][j]),
        "board_id": int(d["board_id"][j]),
        "float_mv_yi": round(float(d["float_mv"][sig_ti, j]), 2),
        "cand_amt_wan": round(float(d["amt"][sig_ti, j]) / 1e4, 1),
        "amt_ma5_wan": round(float(d["amt_ma5"][sig_ti, j]) / 1e4, 1) if np.isfinite(d["amt_ma5"][sig_ti, j]) else 0.0,
        "turn_pct": round(float(d["turn"][sig_ti, j]) * 100.0, 2) if np.isfinite(d["turn"][sig_ti, j]) else 0.0,
        "ret1_sig": round(float(d["ret1"][sig_ti, j]), 4),
        "open_gap_buy": round(float(d["open_gap"][buy_ti, j]), 4) if np.isfinite(d["open_gap"][buy_ti, j]) else 0.0,
        "r5_prev": round(r5_prev, 4),
        "r10_prev": round(r10_prev, 4),
        "r5_sig": round(r5_sig, 4),
        "r10_sig": round(r10_sig, 4),
        "lag_vs_th5": round(r5_prev - th_info["th_ew_r5"], 4),
        "lag_vs_dragon10": round(r10_prev - th_info["th_dragon_r10"], 4),
        "pos20": round(float(d["pos20"][sig_ti, j]), 3),
        "pos60": round(float(d["pos60"][sig_ti, j]), 3),
        "pos120": round(float(d["pos120"][sig_ti, j]), 3),
        "zt_prev5": zt_prev5,
        "zt_cnt_60d": int(d["zt_cnt_60d"][sig_ti, j]),
        "vol_prev_ratio": round(float(d["vol_prev_ratio"][sig_ti, j]), 2) if np.isfinite(d["vol_prev_ratio"][sig_ti, j]) else 1.0,
        "vol_ma20_ratio": round(float(d["vol_ma20_ratio"][sig_ti, j]), 2) if np.isfinite(d["vol_ma20_ratio"][sig_ti, j]) else 1.0,
        "clv": round(float(d["clv"][sig_ti, j]), 3),
        "upper_shadow": round(float(d["upper_shadow"][sig_ti, j]), 3),
        "mkt_zt_tot": int(d["mkt_zt_tot"][sig_ti]),
        "mkt_dt_tot": int(d["mkt_dt_tot"][sig_ti]),
        "csi300_r5": round(float(d["csi300_r5"][sig_ti]), 4),
        "bj_ew_r5": round(float(d["bj_ew_r5"][sig_ti]), 4),
    }
    row.update(th_info)
    exits = sim_exit_tree(d, buy_ti, j, buy_mode=buy_mode)
    row.update(exits)
    return row


def extract_proto_a_30cm(d: dict[str, Any]) -> pd.DataFrame:
    """Prototype A: 30cm BSE stagnant/first-ignite catchup under leading persistent mainline."""
    T, N = d["T"], d["N"]
    bj_js = np.flatnonzero(d["board_id"] == 4)
    i_lo = int(np.searchsorted(d["dates"], "2021-12-10", side="left"))  # >=20 trading days after 2021-11-15
    i_hi = int(np.searchsorted(d["dates"], "2026-09-08", side="right")) - 1

    rows: list[dict[str, Any]] = []
    for ti in range(i_lo, i_hi):  # leave >=1 day for exit
        for j in bj_js:
            if not d["has_trade"][ti, j] or d["is_st"][ti, j] or d["days_listed"][ti, j] < 20:
                continue
            if d["close_raw"][ti, j] < 2.0 or d["is_zt"][ti, j] or d["is_locked_dt"][ti, j]:
                continue
            amt_w = float(d["amt"][ti, j]) / 1e4
            amt5_w = float(d["amt_ma5"][ti, j]) / 1e4 if np.isfinite(d["amt_ma5"][ti, j]) else 0.0
            if amt_w < 1500.0 or amt5_w < 1000.0:
                continue
            fmv = float(d["float_mv"][ti, j])
            if not (np.isfinite(fmv) and 1.0 <= fmv <= 80.0):
                continue
            r1 = float(d["ret1"][ti, j])
            if not np.isfinite(r1):
                continue

            # Pre-signal stagnation filter (before today's move)
            r5_prev = float(d["adj_close_ff"][ti - 1, j] / d["adj_close_ff"][ti - 6, j] - 1.0)
            zt_p5 = int(np.sum(d["is_zt"][max(0, ti - 5) : ti, j]))
            if r5_prev > 0.20 or zt_p5 > 0:
                continue

            pick = _pick_best_active_theme(d, ti, int(j), strict_lt=True)
            if pick is None:
                continue
            _, th_info = pick
            # Require at least some mainline leadership/persistence
            is_lead = (th_info["th_rk_r5"] >= 0.78 or th_info["th_rk_r3"] >= 0.80) and (th_info["th_zt_3d"] >= 2 or th_info["th_hot_days_5d"] >= 2)
            has_drag = (th_info["th_dragon_streak"] >= 2 or th_info["th_dragon_r10"] >= 0.35 or th_info["th_dragon_min_hr10"] <= 30.0 or th_info["th_dragon_wave2"])
            if not (is_lead and has_drag):
                continue

            c6 = str(d["codes"][j])
            vm20 = float(d["vol_ma20_ratio"][ti, j]) if np.isfinite(d["vol_ma20_ratio"][ti, j]) else 1.0
            vp = float(d["vol_prev_ratio"][ti, j]) if np.isfinite(d["vol_prev_ratio"][ti, j]) else 1.0

            # A1: Lurk EOD [-0.01, +0.08]
            if -0.01 <= r1 <= 0.08 and not is_tox_reg_blocked(d, ti, c6, "EOD"):
                rec = _common_stock_features(d, ti, ti, int(j), "EOD", th_info)
                rec["entry_type"] = "A1_LURK_EOD"
                rows.append(rec)

            # A2: First Ignite EOD [+0.06, +0.22] & volume expansion
            if 0.06 <= r1 <= 0.22 and (vm20 >= 1.5 or vp >= 1.5) and not is_tox_reg_blocked(d, ti, c6, "EOD"):
                rec = _common_stock_features(d, ti, ti, int(j), "EOD", th_info)
                rec["entry_type"] = "A2_IGNITE_EOD"
                rows.append(rec)

            # A3: Next Open following ignite [+0.04, +0.22]
            if 0.04 <= r1 <= 0.22 and ti + 1 < i_hi:
                ti1 = ti + 1
                if d["has_trade"][ti1, j] and (not d["is_zt_open"][ti1, j]) and (not d["is_locked_dt"][ti1, j]):
                    gap = float(d["open_gap"][ti1, j])
                    if np.isfinite(gap) and -0.06 <= gap <= 0.06 and not is_tox_reg_blocked(d, ti1, c6, "OPEN"):
                        rec = _common_stock_features(d, ti, ti1, int(j), "OPEN", th_info)
                        rec["entry_type"] = "A3_NEXT_OPEN"
                        rows.append(rec)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["rk"] = df["th_rk_r5"] * 2.0 + df["th_dragon_streak"] * 0.3 - df["r5_prev"] * 2.0 - df["float_mv_yi"] * 0.01
    return df


def extract_proto_b_20cm(d: dict[str, Any]) -> pd.DataFrame:
    """Prototype B: 20cm (300/301/688/689) small-cap stagnant/first-ignite under persistent leading mainline."""
    T, N = d["T"], d["N"]
    c20_js = np.flatnonzero((d["board_id"] == 2) | (d["board_id"] == 3))
    i_lo = int(np.searchsorted(d["dates"], "2019-07-22", side="left"))  # STAR launched 2019-07-22; ChiNext 20cm 2020-08-24
    i_hi = T - 1

    rows: list[dict[str, Any]] = []
    for ti in range(i_lo, i_hi):
        is20_row = d["is_20_mat"][ti]
        for j in c20_js:
            if not is20_row[j] or not d["has_trade"][ti, j] or d["is_st"][ti, j] or d["days_listed"][ti, j] < 20:
                continue
            if d["close_raw"][ti, j] < 2.0 or d["is_zt"][ti, j] or d["is_locked_dt"][ti, j]:
                continue
            amt_w = float(d["amt"][ti, j]) / 1e4
            if amt_w < 3000.0:
                continue
            fmv = float(d["float_mv"][ti, j])
            if not (np.isfinite(fmv) and 5.0 <= fmv <= 90.0):
                continue
            r1 = float(d["ret1"][ti, j])
            if not np.isfinite(r1):
                continue

            r5_prev = float(d["adj_close_ff"][ti - 1, j] / d["adj_close_ff"][ti - 6, j] - 1.0)
            zt_p5 = int(np.sum(d["is_zt"][max(0, ti - 5) : ti, j]))
            if r5_prev > 0.15 or zt_p5 > 0:
                continue

            pick = _pick_best_active_theme(d, ti, int(j), strict_lt=True)
            if pick is None:
                continue
            _, th_info = pick
            is_lead = (th_info["th_rk_r5"] >= 0.80 or th_info["th_rk_r3"] >= 0.82) and (th_info["th_zt_3d"] >= 3 or th_info["th_hot_days_5d"] >= 2)
            has_drag = (th_info["th_dragon_streak"] >= 3 or th_info["th_dragon_r10"] >= 0.45 or th_info["th_dragon_min_hr10"] <= 25.0 or th_info["th_dragon_wave2"])
            if not (is_lead and has_drag):
                continue

            c6 = str(d["codes"][j])
            vm20 = float(d["vol_ma20_ratio"][ti, j]) if np.isfinite(d["vol_ma20_ratio"][ti, j]) else 1.0
            vp = float(d["vol_prev_ratio"][ti, j]) if np.isfinite(d["vol_prev_ratio"][ti, j]) else 1.0

            # B1: Lurk EOD [-0.02, +0.05]
            if -0.02 <= r1 <= 0.05 and not is_tox_reg_blocked(d, ti, c6, "EOD"):
                rec = _common_stock_features(d, ti, ti, int(j), "EOD", th_info)
                rec["entry_type"] = "B1_LURK_EOD"
                rows.append(rec)

            # B2: First Ignite EOD [+0.04, +0.14], volume >= 1.6x
            if 0.04 <= r1 <= 0.14 and (vm20 >= 1.6 or vp >= 1.6) and not is_tox_reg_blocked(d, ti, c6, "EOD"):
                rec = _common_stock_features(d, ti, ti, int(j), "EOD", th_info)
                rec["entry_type"] = "B2_IGNITE_EOD"
                rows.append(rec)

            # B3: Next Open following B2 ignite
            if 0.04 <= r1 <= 0.14 and (vm20 >= 1.6 or vp >= 1.6) and ti + 1 < i_hi:
                ti1 = ti + 1
                if d["has_trade"][ti1, j] and (not d["is_zt_open"][ti1, j]) and (not d["is_locked_dt"][ti1, j]):
                    gap = float(d["open_gap"][ti1, j])
                    if np.isfinite(gap) and -0.05 <= gap <= 0.04 and not is_tox_reg_blocked(d, ti1, c6, "OPEN"):
                        rec = _common_stock_features(d, ti, ti1, int(j), "OPEN", th_info)
                        rec["entry_type"] = "B3_NEXT_OPEN"
                        rows.append(rec)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["rk"] = df["th_rk_r5"] * 2.0 + df["th_dragon_streak"] * 0.3 - df["r5_prev"] * 2.0 - df["float_mv_yi"] * 0.01
    return df


def extract_proto_c1_kpl_newadd(d: dict[str, Any]) -> pd.DataFrame:
    """
    Prototype C1: KPL_CONCEPT_FIRST_ADD_PIT newly added small-cap stocks (20cm vs 10cm).
    Strictly causal: t0 is KPL EOD add day (98.5% ZT), so all trades execute >= t0+1!
    """
    T = d["T"]
    d2i, c2j, th2k = d["d2i"], d["c2j"], d["th2k"]
    rows: list[dict[str, Any]] = []
    seen_entry: set[tuple[str, int, int]] = set()

    for ev in d["c1_events"]:
        c6 = ev["code"]
        j = c2j.get(c6)
        if j is None:
            continue
        t0 = d2i.get(ev["first_seen_date"])
        if t0 is None or t0 < 20 or t0 + 2 >= T:
            continue
        if d["is_st"][t0, j] or d["days_listed"][t0, j] < 20 or d["close_raw"][t0, j] < 2.0:
            continue
        fmv = float(d["float_mv"][t0, j])
        if not (np.isfinite(fmv) and 5.0 <= fmv <= 90.0):
            continue
        # Pre-t0 stagnation check (before t0 ZT day!)
        r10_pre = float(d["adj_close_ff"][t0 - 1, j] / d["adj_close_ff"][t0 - 11, j] - 1.0) if d["adj_close_ff"][t0 - 11, j] > 0 else 0.0
        if r10_pre > 0.25:
            continue

        # Pick strongest theme among ev["themes"] on day t0
        best_k = -1
        best_sc = -1e9
        for th in ev["themes"]:
            kk = th2k.get(th)
            if kk is None:
                continue
            sc = float(d["th_rk_r5"][t0, kk]) + 0.2 * float(d["th_zt_3d"][t0, kk])
            if sc > best_sc:
                best_sc = sc
                best_k = kk
        if best_k < 0:
            continue
        if not (d["th_rk_r5"][t0, best_k] >= 0.70 or d["th_zt_3d"][t0, best_k] >= 2):
            continue

        th_info = {
            "theme": d["themes"][best_k], "theme_k": best_k, "n_linked_themes": len(ev["themes"]),
            "src_mask": 1, "mainop_pct": 0.0,
            "th_rk_r1": float(d["th_rk_r1"][t0, best_k]), "th_rk_r3": float(d["th_rk_r3"][t0, best_k]),
            "th_rk_r5": float(d["th_rk_r5"][t0, best_k]), "th_rk_r10": float(d["th_rk_r10"][t0, best_k]),
            "th_ew_r3": float(d["th_ew_r3"][t0, best_k]) if np.isfinite(d["th_ew_r3"][t0, best_k]) else 0.0,
            "th_ew_r5": float(d["th_ew_r5"][t0, best_k]) if np.isfinite(d["th_ew_r5"][t0, best_k]) else 0.0,
            "th_zt_cnt": int(d["th_zt_cnt"][t0, best_k]), "th_zt_3d": int(d["th_zt_3d"][t0, best_k]),
            "th_zt_5d": int(d["th_zt_5d"][t0, best_k]), "th_hot_days_5d": int(d["th_hot_days_5d"][t0, best_k]),
            "th_hot_streak": int(d["th_hot_streak"][t0, best_k]), "th_dragon_streak": int(d["th_dragon_streak"][t0, best_k]),
            "th_dragon_r10": float(d["th_dragon_r10"][t0, best_k]), "th_dragon_r20": float(d["th_dragon_r20"][t0, best_k]),
            "th_dragon_min_hr10": float(d["th_dragon_min_hr10"][t0, best_k]),
            "th_dragon_yizi": bool(d["th_dragon_yizi"][t0, best_k]), "th_dragon_wave2": bool(d["th_dragon_wave2"][t0, best_k]),
            "th_dragon_break": bool(d["th_dragon_break"][t0, best_k]),
            "th_bj_peer_up": bool(d["th_bj_peer_up"][t0, best_k]), "th_c20_peer_zt": bool(d["th_c20_peer_zt"][t0, best_k]),
            "th_heat_z20": float(d["th_heat_z20"][t0, best_k]),
            "is_emerging_year_add": ev["is_emerging_year_add"],
            "t0_was_zt": bool(d["is_zt"][t0, j]),
        }
        is20 = bool(d["is_20_mat"][t0, j])
        b_tag = "20CM" if is20 else "10CM"

        # Sub-mode 1: T+1 Open (non-ZT open, [-8%, +6%])
        t1 = t0 + 1
        if d["has_trade"][t1, j] and (not d["is_zt_open"][t1, j]) and (not d["is_locked_dt"][t1, j]) and (d["amt"][t0, j] >= 3e7):
            gap = float(d["open_gap"][t1, j])
            if np.isfinite(gap) and -0.08 <= gap <= 0.06 and not is_tox_reg_blocked(d, t1, c6, "OPEN"):
                key = ("OPEN", t1, int(j))
                if key not in seen_entry:
                    seen_entry.add(key)
                    rec = _common_stock_features(d, t0, t1, int(j), "OPEN", th_info)
                    rec["entry_type"] = f"C1_{b_tag}_T1_OPEN"
                    rec["r10_pre_t0"] = round(r10_pre, 4)
                    rows.append(rec)

        # Sub-mode 2: T+1 EOD divergence (non-ZT on T+1, amt >= 3000w)
        if d["has_trade"][t1, j] and (not d["is_zt"][t1, j]) and (not d["is_locked_dt"][t1, j]) and (d["amt"][t1, j] >= 3e7):
            r_t1 = float(d["ret1"][t1, j])
            if np.isfinite(r_t1) and -0.08 <= r_t1 <= 0.08 and not is_tox_reg_blocked(d, t1, c6, "EOD"):
                key = ("EOD1", t1, int(j))
                if key not in seen_entry:
                    seen_entry.add(key)
                    rec = _common_stock_features(d, t1, t1, int(j), "EOD", th_info)
                    rec["entry_type"] = f"C1_{b_tag}_T1_EOD"
                    rec["r10_pre_t0"] = round(r10_pre, 4)
                    rows.append(rec)

        # Sub-mode 3: T+2 Catchup EOD (theme still hot on T+2, stock did not ZT on T+1 or T+2)
        t2 = t0 + 2
        if t2 < T - 1 and d["has_trade"][t2, j] and (not d["is_zt"][t1, j]) and (not d["is_zt"][t2, j]) and (not d["is_locked_dt"][t2, j]) and (d["amt"][t2, j] >= 3e7):
            r_t2 = float(d["ret1"][t2, j])
            if np.isfinite(r_t2) and -0.06 <= r_t2 <= 0.08 and (d["th_rk_r5"][t2, best_k] >= 0.70) and not is_tox_reg_blocked(d, t2, c6, "EOD"):
                key = ("EOD2", t2, int(j))
                if key not in seen_entry:
                    seen_entry.add(key)
                    rec = _common_stock_features(d, t2, t2, int(j), "EOD", th_info)
                    rec["entry_type"] = f"C1_{b_tag}_T2_EOD"
                    rec["r10_pre_t0"] = round(r10_pre, 4)
                    rows.append(rec)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["rk"] = df["th_rk_r5"] * 2.0 + df["th_dragon_streak"] * 0.2 - df["float_mv_yi"] * 0.01
    return df


def extract_proto_c2_ir_newmention(d: dict[str, Any]) -> pd.DataFrame:
    """
    Prototype C2: First-time IR / Broker hot-theme mention (30cm / 20cm / 10cm small-caps).
    Strictly zero-lookahead (00:00:00 and post-close shifted to D+1).
    """
    T = d["T"]
    d2i, c2j, th2k = d["d2i"], d["c2j"], d["th2k"]
    rows: list[dict[str, Any]] = []
    seen_entry: set[tuple[str, int, int]] = set()

    for ev in d["c2_events"]:
        c6 = ev["code"]
        j = c2j.get(c6)
        if j is None:
            continue
        kk = th2k.get(ev["theme"])
        if kk is None:
            continue
        ti_eod = d2i.get(ev["safe_eod_date"])
        ti_open = d2i.get(ev["safe_open_date"])
        if ti_eod is None or ti_eod < 20 or ti_eod >= T - 1:
            continue
        if d["board_id"][j] == 4 and (str(d["dates"][ti_eod]) < "2021-12-10" or str(d["dates"][ti_eod]) > "2026-09-08"):
            continue
        if d["is_st"][ti_eod, j] or d["days_listed"][ti_eod, j] < 20 or d["close_raw"][ti_eod, j] < 2.0:
            continue

        fmv = float(d["float_mv"][ti_eod, j])
        if not (np.isfinite(fmv) and 1.0 <= fmv <= 90.0):
            continue
        min_amt = 1500.0 if d["board_id"][j] == 4 else 3000.0

        # Require theme to be hot/leading around event date
        sig_ref = max(0, ti_eod - 1)
        is_hot = (d["th_rk_r5"][ti_eod, kk] >= 0.70 or d["th_zt_3d"][ti_eod, kk] >= 2 or d["th_rk_r1"][sig_ref, kk] >= 0.75)
        if not is_hot:
            continue

        b_tag = "30CM" if d["board_id"][j] == 4 else ("20CM" if d["is_20_mat"][ti_eod, j] else "10CM")
        th_info = {
            "theme": ev["theme"], "theme_k": kk, "n_linked_themes": 1,
            "src_mask": 2, "mainop_pct": 0.0,
            "th_rk_r1": float(d["th_rk_r1"][ti_eod, kk]), "th_rk_r3": float(d["th_rk_r3"][ti_eod, kk]),
            "th_rk_r5": float(d["th_rk_r5"][ti_eod, kk]), "th_rk_r10": float(d["th_rk_r10"][ti_eod, kk]),
            "th_ew_r3": float(d["th_ew_r3"][ti_eod, kk]) if np.isfinite(d["th_ew_r3"][ti_eod, kk]) else 0.0,
            "th_ew_r5": float(d["th_ew_r5"][ti_eod, kk]) if np.isfinite(d["th_ew_r5"][ti_eod, kk]) else 0.0,
            "th_zt_cnt": int(d["th_zt_cnt"][ti_eod, kk]), "th_zt_3d": int(d["th_zt_3d"][ti_eod, kk]),
            "th_zt_5d": int(d["th_zt_5d"][ti_eod, kk]), "th_hot_days_5d": int(d["th_hot_days_5d"][ti_eod, kk]),
            "th_hot_streak": int(d["th_hot_streak"][ti_eod, kk]), "th_dragon_streak": int(d["th_dragon_streak"][ti_eod, kk]),
            "th_dragon_r10": float(d["th_dragon_r10"][ti_eod, kk]), "th_dragon_r20": float(d["th_dragon_r20"][ti_eod, kk]),
            "th_dragon_min_hr10": float(d["th_dragon_min_hr10"][ti_eod, kk]),
            "th_dragon_yizi": bool(d["th_dragon_yizi"][ti_eod, kk]), "th_dragon_wave2": bool(d["th_dragon_wave2"][ti_eod, kk]),
            "th_dragon_break": bool(d["th_dragon_break"][ti_eod, kk]),
            "th_bj_peer_up": bool(d["th_bj_peer_up"][ti_eod, kk]), "th_c20_peer_zt": bool(d["th_c20_peer_zt"][ti_eod, kk]),
            "th_heat_z20": float(d["th_heat_z20"][ti_eod, kk]),
            "ir_src": ev["src"], "timing_cls": ev["timing_cls"],
        }

        # Entry mode 1: EOD on safe_eod_date (not ZT, stagnant prior 5d)
        r5_p = float(d["adj_close_ff"][ti_eod - 1, j] / d["adj_close_ff"][ti_eod - 6, j] - 1.0)
        if r5_p <= 0.15 and d["has_trade"][ti_eod, j] and (not d["is_zt"][ti_eod, j]) and (not d["is_locked_dt"][ti_eod, j]) and (d["amt"][ti_eod, j] / 1e4 >= min_amt):
            r_eod = float(d["ret1"][ti_eod, j])
            if np.isfinite(r_eod) and -0.04 <= r_eod <= (0.14 if b_tag != "10CM" else 0.07) and not is_tox_reg_blocked(d, ti_eod, c6, "EOD"):
                key = (f"EOD_{b_tag}", ti_eod, int(j))
                if key not in seen_entry:
                    seen_entry.add(key)
                    rec = _common_stock_features(d, ti_eod, ti_eod, int(j), "EOD", th_info)
                    rec["entry_type"] = f"C2_{b_tag}_EOD"
                    rows.append(rec)

        # Entry mode 2: OPEN on safe_open_date (not ZT open, stagnant prior 5d)
        if ti_open is not None and 20 <= ti_open < T - 1:
            if d["board_id"][j] == 4 and str(d["dates"][ti_open]) > "2026-09-08":
                continue
            r5_po = float(d["adj_close_ff"][ti_open - 1, j] / d["adj_close_ff"][ti_open - 6, j] - 1.0)
            if r5_po <= 0.15 and d["has_trade"][ti_open, j] and (not d["is_zt_open"][ti_open, j]) and (not d["is_locked_dt"][ti_open, j]):
                # Check prior day liquidity
                if (d["amt"][ti_open - 1, j] / 1e4 >= min_amt):
                    gap = float(d["open_gap"][ti_open, j])
                    if np.isfinite(gap) and -0.05 <= gap <= 0.05 and not is_tox_reg_blocked(d, ti_open, c6, "OPEN"):
                        key = (f"OPEN_{b_tag}", ti_open, int(j))
                        if key not in seen_entry:
                            seen_entry.add(key)
                            rec = _common_stock_features(d, ti_open - 1, ti_open, int(j), "OPEN", th_info)
                            rec["entry_type"] = f"C2_{b_tag}_OPEN"
                            rows.append(rec)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["rk"] = df["th_rk_r5"] * 2.0 + df["th_zt_3d"] * 0.2 - df["r5_prev"] * 2.0 - df["float_mv_yi"] * 0.01
    return df


def build_is_factor_specs() -> list[tuple[str, str, Any]]:
    """32 strictly PIT structural indicators scanned ONLY inside IS(2021-2023)."""
    return [
        ("th_rk_r5_top10", "主题5日涨幅排全市场前10%", lambda x: x["th_rk_r5"] >= 0.90),
        ("th_rk_r5_top15", "主题5日涨幅排全市场前15%", lambda x: x["th_rk_r5"] >= 0.85),
        ("th_rk_r3_top15", "主题3日涨幅排全市场前15%", lambda x: x["th_rk_r3"] >= 0.85),
        ("th_rk_r10_top20", "主题10日涨幅排全市场前20%", lambda x: x["th_rk_r10"] >= 0.80),
        ("th_hot_streak_ge2", "主题连续领涨/活跃>=2天", lambda x: x["th_hot_streak"] >= 2),
        ("th_hot_streak_ge3", "主题连续领涨/活跃>=3天", lambda x: x["th_hot_streak"] >= 3),
        ("th_hot_days5_ge3", "近5日内主题活跃>=3天", lambda x: x["th_hot_days_5d"] >= 3),
        ("th_zt_cnt_ge3", "主题当日涨停>=3家", lambda x: x["th_zt_cnt"] >= 3),
        ("th_zt_3d_ge5", "主题近3日累计涨停>=5家", lambda x: x["th_zt_3d"] >= 5),
        ("th_zt_5d_ge10", "主题近5日累计涨停>=10家", lambda x: x["th_zt_5d"] >= 10),
        ("dragon_streak_ge3", "板块龙一连板>=3板", lambda x: x["th_dragon_streak"] >= 3),
        ("dragon_streak_ge4", "板块龙一连板>=4板", lambda x: x["th_dragon_streak"] >= 4),
        ("dragon_hr10_le25", "龙一逼近10日严重异动(hr10<=25%)", lambda x: x["th_dragon_min_hr10"] <= 25.0),
        ("dragon_hr10_le15", "龙一卡异动红线(hr10<=15%)", lambda x: x["th_dragon_min_hr10"] <= 15.0),
        ("dragon_wave2", "板块高标龙走出二波启动", lambda x: x["th_dragon_wave2"] == True),
        ("dragon_yizi", "板块龙一今日一字封死买不到", lambda x: x["th_dragon_yizi"] == True),
        ("dragon_break", "板块3板+龙一今日首断板分歧", lambda x: x["th_dragon_break"] == True),
        ("dragon_r10_ge50", "板块龙一10日涨幅>=50%", lambda x: x["th_dragon_r10"] >= 0.50),
        ("bj_peer_up", "同主题已有其他30cm大涨>=10%", lambda x: x["th_bj_peer_up"] == True),
        ("c20_peer_zt", "同主题今昨已有20cm涨停", lambda x: x["th_c20_peer_zt"] == True),
        ("stock_stag_r5_lt5", "标的近5日滞涨(<5%)", lambda x: x["r5_prev"] < 0.05),
        ("stock_stag_r5_lt10", "标的近5日滞涨(<10%)", lambda x: x["r5_prev"] < 0.10),
        ("stock_lag_th5_neg5", "标的跑输主题均值>=5pp", lambda x: x["lag_vs_th5"] <= -0.05),
        ("stock_pos60_le50", "标的60日分位<=0.50(低位)", lambda x: x["pos60"] <= 0.50),
        ("stock_pos60_le70", "标的60日分位<=0.70", lambda x: x["pos60"] <= 0.70),
        ("stock_pos120_le50", "标的120日分位<=0.50(中长期低位)", lambda x: x["pos120"] <= 0.50),
        ("mv_lt_20yi", "小市值<20亿", lambda x: x["float_mv_yi"] < 20.0),
        ("mv_lt_35yi", "小市值<35亿", lambda x: x["float_mv_yi"] < 35.0),
        ("mv_lt_60yi", "小市值<60亿", lambda x: x["float_mv_yi"] < 60.0),
        ("vol_ma20_ge18", "量比>=1.8x(20日均量)", lambda x: x["vol_ma20_ratio"] >= 1.8),
        ("vol_prev_ge18", "较昨日放量>=1.8x", lambda x: x["vol_prev_ratio"] >= 1.8),
        ("clv_ge_70", "尾盘强势收盘(CLV>=0.70)", lambda x: x["clv"] >= 0.70),
        ("mainop_ge_20", "主营产品直接匹配>=20%", lambda x: x["mainop_pct"] >= 20.0),
        ("pure_single_theme", "纯概念(关联主题<=2个)", lambda x: x["n_linked_themes"] <= 2),
        ("heat_z20_ge1", "行业快讯热度Z值>=1.0", lambda x: x["th_heat_z20"] >= 1.0),
        ("mkt_csi300_r5_pos", "大盘环境(沪深300近5日>0)", lambda x: x["csi300_r5"] > 0.0),
    ]

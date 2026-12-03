#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3_stage1_extract.py
Stage 1 + Stage 2 Data Builder for Engine 3 (Mainline Total-Dragon High-Low Catch-Up):
Extracts W1 (Leader Yizi), W2 (Leader Abnormal Ceiling / >=5B), W3 (Leader First Broken-Board Divergence)
across 10cm 1B, 10cm 2B, and 20cm 1B (2018-04-03 .. 2026-12-01), with 30+ strictly causal PIT factors
and full entry/exit simulation paths.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import math
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3_data_loader as dl  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def _has_notice_between(sorted_arr: np.ndarray | None, dt_lo: str, dt_hi_ts: str) -> bool:
    if sorted_arr is None or len(sorted_arr) == 0:
        return False
    i0 = int(np.searchsorted(sorted_arr, dt_lo, side="left"))
    i1 = int(np.searchsorted(sorted_arr, dt_hi_ts, side="right"))
    return i1 > i0


def _cnt_posts_window(sorted_arr: np.ndarray | None, ts_lo: str, ts_hi: str) -> int:
    if sorted_arr is None or len(sorted_arr) == 0:
        return 0
    i0 = int(np.searchsorted(sorted_arr, ts_lo, side="left"))
    i1 = int(np.searchsorted(sorted_arr, ts_hi, side="right"))
    return max(0, i1 - i0)


def _match_biz_purity(biz_entry: tuple[np.ndarray, list[tuple[str, str, float]]] | None,
                      plate_name: str, t_ds: str) -> tuple[float, int, int]:
    """
    Causal check against a_concept_business_pit <= t_ds:
    Returns (max_rev_pct_matching_plate, has_kpl_ir_concept_match, n_mainop_match).
    """
    if biz_entry is None:
        return 0.0, 0, 0
    dts_arr, recs = biz_entry
    i_end = int(np.searchsorted(dts_arr, t_ds, side="right"))
    if i_end <= 0:
        return 0.0, 0, 0

    # Extract meaningful Chinese tokens (>=2 chars) from plate_name
    p_clean = plate_name.replace("概念", "").replace("产业链", "").replace("链", "").strip()
    tokens = [p_clean] if len(p_clean) >= 2 else [plate_name]
    for sep in ("/", "、", "+"):
        if sep in p_clean:
            tokens.extend([x.strip() for x in p_clean.split(sep) if len(x.strip()) >= 2])

    max_rev = 0.0
    has_concept_tag = 0
    n_mainop = 0
    for idx in range(i_end):
        rt, it, rp = recs[idx]
        if any(tok in it or it in tok for tok in tokens if tok):
            if rt == "MAINOP_PRODUCT_PIT":
                n_mainop += 1
                if rp > max_rev:
                    max_rev = rp
            else:
                has_concept_tag = 1
    return float(max_rev), int(has_concept_tag), int(n_mainop)


def _parse_hhmmss_to_sec(fst: str) -> int:
    """Convert 'HH:MM:SS' to seconds since 09:30:00 (09:25 -> -300, 09:30 -> 0, 15:00 -> 19800)."""
    if not fst or len(fst) < 5:
        return 99999
    try:
        parts = fst.strip().split(":")
        h = int(parts[0])
        m = int(parts[1])
        s = int(parts[2]) if len(parts) > 2 else 0
        return (h * 3600 + m * 60 + s) - (9 * 3600 + 30 * 60)
    except Exception:
        return 99999


def _sim_single_exit(
    d: dict[str, Any], t1: int, j: int, p_in: float, mode: str,
    leader_j: int = -1, d1_breakout: bool = False,
    zt_px_adj_j: np.ndarray | None = None,
    sellable_close_j: np.ndarray | None = None,
    sellable_open_j: np.ndarray | None = None,
    mkt_dt20_arr: np.ndarray | None = None,
) -> tuple[float, int, str]:
    """
    Strictly causal T+1 entry -> T+2+ exit simulator with limit-down & halt deferral.
    p_in is in adj scale.
    """
    T = d["T"]
    if t1 + 1 >= T or not (p_in > 0 and np.isfinite(p_in)):
        return np.nan, -1, "NO_T2"

    ht = d["has_trade"]
    ao, ah, al, ac = d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    oraw, dt_px = d["open_raw"], d["dt_px"]
    is_zt, is_dt, is_ldt = d["is_zt"], d["is_dt"], d["is_locked_dt"]
    ma5, clv, ret1 = d["ma5"], d["clv"], d["ret1"]
    qfq_j = d["qfq"][:, j]
    zt_px_adj = zt_px_adj_j if zt_px_adj_j is not None else np.where(qfq_j > 0, d["zt_px"][:, j] / qfq_j, np.nan)
    sellable_close = sellable_close_j if sellable_close_j is not None else (ht[:, j] & (~is_ldt[:, j]) & np.isfinite(ac[:, j]) & (ac[:, j] > 0))
    sellable_open = sellable_open_j if sellable_open_j is not None else (ht[:, j] & np.isfinite(dt_px[:, j]) & (oraw[:, j] > dt_px[:, j] + 0.005) & np.isfinite(ao[:, j]) & (ao[:, j] > 0))

    def _defer_close(t_tgt: int, tag: str) -> tuple[float, int, str]:
        t_tgt = min(max(t_tgt, t1 + 1), T - 1)
        for roll in range(25):
            tk = t_tgt + roll
            if tk >= T:
                break
            if sellable_close[tk]:
                rs = tag if roll == 0 else f"{tag}_DT_DEFER_{roll}"
                return float(ac[tk, j] / p_in - 1.0), tk, rs
        for tk in range(t_tgt, T):
            if ht[tk, j] and np.isfinite(ac[tk, j]) and ac[tk, j] > 0:
                return float(ac[tk, j] / p_in - 1.0), tk, f"{tag}_FORCE_END"
        return np.nan, -1, "SUSP_END"

    if mode == "X_T2_CLOSE":
        return _defer_close(t1 + 1, "T2_CLOSE")

    if mode == "X_T3_CLOSE":
        return _defer_close(t1 + 2, "T3_CLOSE")

    if mode == "X_ZT_RIDE":
        t_tgt = min(t1 + 10, T - 1)
        # D0 = t1; if t1 didn't seal ZT, exit at t1+1 close! Wait: or ride ZT starting t1+1 if t1 sealed ZT!
        if not bool(is_zt[t1, j]):
            return _defer_close(t1 + 1, "ZTR_D0_NOZT_T2C")
        for k in range(1, 11):
            tk = t1 + k
            if tk >= T:
                t_tgt = T - 1
                break
            if ht[tk, j] and (not bool(is_zt[tk, j])):
                t_tgt = tk
                break
        return _defer_close(t_tgt, "ZTR_BREAK")

    if mode == "X_3TO4_TREE":
        # 10cm relay protection tree (daily causal):
        # 1) If D0 (t1) not ZT and (D0 closed < open OR D1 (t1+1) open_gap < +0.5%), fast cut at D1 open (if sellable)
        # 2) Else ride ZT; on 1st non-ZT day >= D1: if peak_hi >= +8.5% vs prev_c & closed < prev_c*1.07 (broken high), conservative exit at close;
        #    if true-yang (close > open & ret1 >= 0), 1 grace day (免死 1 次); else exit at close!
        d0_zt = bool(is_zt[t1, j])
        d0_yang = bool(ac[t1, j] >= ao[t1, j])
        t2 = t1 + 1
        d1_gap = (float(ao[t2, j]) / float(ac[t1, j]) - 1.0) if (ht[t2, j] and ac[t1, j] > 0) else -1.0
        if (not d0_zt) and ((not d0_yang) or (d1_gap < 0.005)):
            if sellable_open[t2]:
                return float(ao[t2, j] / p_in - 1.0), t2, "3T4_FAST_CUT_OPEN"
            return _defer_close(t2, "3T4_FAST_CUT_DEFER")

        imm_used = False
        t_tgt = min(t1 + 10, T - 1)
        tag = "3T4_MAX10"
        for k in range(1, 11):
            tk = t1 + k
            if tk >= T:
                t_tgt = T - 1
                break
            if not ht[tk, j]:
                continue
            if bool(is_zt[tk, j]):
                continue
            prev_c = float(ac[tk - 1, j]) if (ht[tk - 1, j] and np.isfinite(ac[tk - 1, j])) else float(d["prev_adj_c"][tk, j])
            ck = float(ac[tk, j])
            ok = float(ao[tk, j])
            hk = float(ah[tk, j])
            # Broken intraday surge (+8.5% touched but failed to hold +7.0% at close -> exit at close, zero lookahead)
            if (hk >= prev_c * 1.085) and (ck <= prev_c * 1.070):
                t_tgt, tag = tk, "3T4_HIGH_BREAK_C"
                break
            is_ty = (ck > ok) and (float(ret1[tk, j]) >= 0.0)
            if (not imm_used) and is_ty:
                imm_used = True
                continue
            t_tgt, tag = tk, "3T4_CLOSE"
            break
        return _defer_close(t_tgt, tag)

    if mode == "X_20CM_TREE":
        # 20cm 4-branch exit tree from v11_core.py (+0.30% penetration buffer!)
        # Check D1 (t1) status:
        if bool(is_zt[t1, j]):
            for k in range(1, 11):
                tk = t1 + k
                if tk >= T:
                    return _defer_close(T - 1, "20B1_END")
                if ht[tk, j] and (not bool(is_zt[tk, j])):
                    return _defer_close(tk, "20B1_ZT_BREAK")
            return _defer_close(t1 + 10, "20B1_MAX10")

        f1_ac = float(ac[t1, j])
        f1_ao = float(ao[t1, j])
        f1_body = f1_ac / f1_ao - 1.0 if f1_ao > 0 else 0.0
        f1_clv = float(clv[t1, j])
        f1_gap = float(d["open_gap"][t1, j]) if np.isfinite(d["open_gap"][t1, j]) else 0.0
        if d1_breakout:
            f1_body = f1_ac / p_in - 1.0

        # Risk mode: LHB inst net < -2000万 on t1 or market 20cm DT >= 3 or 10cm DT >= 20 on t1
        c6 = str(d["codes"][j])
        lhb_t1 = d["lhb_map"].get((str(d["dates"][t1]), c6))
        inst_t1 = lhb_t1[0] if lhb_t1 else 0.0
        dt20_cnt = int(mkt_dt20_arr[t1]) if mkt_dt20_arr is not None else int(np.sum(is_dt[t1] & d["is_20_mat"][t1] & (~d["is_st"][t1])))
        risk_hit = (inst_t1 < -2000.0) or (dt20_cnt >= 3) or (int(d["mkt_dt_tot"][t1]) >= 20)

        def _try_tp(tk: int, tp_r: float, ref_px: float) -> tuple[bool, float, str]:
            if tk >= T or (not sellable_close[tk]):
                return False, np.nan, ""
            ao_k, ah_k = float(ao[tk, j]), float(ah[tk, j])
            tp_px = ref_px * (1.0 + tp_r)
            if sellable_open[tk] and ao_k >= tp_px:
                return True, ao_k, "gap_tp"
            z_k = float(zt_px_adj[tk]) if np.isfinite(zt_px_adj[tk]) else 1e18
            need_ah = min(tp_px * 1.003, z_k - 1e-4)
            if ah_k >= need_ah:
                return True, tp_px, "intra_tp"
            return False, np.nan, ""

        is_b4 = (f1_body <= -0.05) or bool(is_dt[t1, j])
        is_b2 = (not is_b4) and (f1_body >= 0.06) and (f1_clv >= 0.65)
        t2 = t1 + 1
        if is_b4:
            return _defer_close(t2, "20B4_D2C")
        elif is_b2:
            tp2 = 0.07 if risk_hit else 0.12
            hit, px_h, r_h = _try_tp(t2, tp2, f1_ac)
            if hit:
                return float(px_h / p_in - 1.0), t2, f"20B2_{r_h}"
            t3 = t1 + 2
            if (not risk_hit) and t3 < T and ht[t3, j]:
                if ht[t2, j] and bool(is_zt[t2, j]):
                    for k in range(2, 11):
                        tk = t1 + k
                        if tk >= T:
                            break
                        if ht[tk, j] and (not bool(is_zt[tk, j])):
                            return _defer_close(tk, "20B2_D2ZT_RIDE")
                else:
                    hit3, px3, r3 = _try_tp(t3, tp2, float(ac[t2, j]) if ht[t2, j] else f1_ac)
                    if hit3:
                        return float(px3 / p_in - 1.0), t3, f"20B2_D3_{r3}"
                    return _defer_close(t3, "20B2_D3C")
            return _defer_close(t2, "20B2_D2C")
        else:
            tp3 = max(0.06, min(0.15, abs(f1_gap) * 1.5))
            if risk_hit:
                tp3 = min(tp3, 0.07)
            hit, px_h, r_h = _try_tp(t2, tp3, f1_ac)
            if hit:
                return float(px_h / p_in - 1.0), t2, f"20B3_{r_h}"
            return _defer_close(t2, "20B3_D2C")

    if mode == "X_LEADER_LINK":
        # Total-Dragon Linked Exit:
        # Ride ZT on stock j; from T+2 (k>=1) onward, if Leader (leader_j) collapses (closed <= -5% or DT on k-1),
        # exit stock j at T+k+1 open (if k-1 collapse) or if Leader opens DT/<-5% on T+k exit at T+k close!
        # Also if stock j doesn't seal ZT and isn't true-yang, exit at close; max 8d.
        if not bool(is_zt[t1, j]):
            # Check if leader already collapsed on t1 (D0): if so, exit at t1+1 open!
            if leader_j >= 0 and ht[t1, leader_j] and (bool(is_dt[t1, leader_j]) or float(ret1[t1, leader_j]) <= -0.05):
                t2 = t1 + 1
                if sellable_open[t2]:
                    return float(ao[t2, j] / p_in - 1.0), t2, "LL_D0_LDR_COLLAPSE_T2O"
            return _defer_close(t1 + 1, "LL_NOZT_T2C")

        for k in range(1, 9):
            tk = t1 + k
            if tk >= T:
                return _defer_close(T - 1, "LL_END")
            if not ht[tk, j]:
                continue
            if bool(is_zt[tk, j]):
                continue
            # If stock j breaks ZT on tk, check leader status on tk-1 or tk open; either way j itself broke ZT -> exit at tk close
            if leader_j >= 0 and ht[tk - 1, leader_j] and (bool(is_dt[tk - 1, leader_j]) or float(ret1[tk - 1, leader_j]) <= -0.05):
                if sellable_open[tk]:
                    return float(ao[tk, j] / p_in - 1.0), tk, "LL_LDR_PREV_COLLAPSE_OPEN"
            return _defer_close(tk, "LL_J_BREAK_C")
        return _defer_close(t1 + 8, "LL_MAX8")

    raise ValueError(f"Unknown exit mode: {mode}")


def extract_all_candidates(d: dict[str, Any], end_cutoff: str | None = None) -> pd.DataFrame:
    t0 = time.time()
    dates = d["dates"]
    T, N = d["T"], d["N"]
    codes = d["codes"]
    tickers = d["tickers"]
    has_trade = d["has_trade"]
    is_st = d["is_st"]
    dl_mat = d["days_listed"]
    cr, oraw, hraw, lraw = d["close_raw"], d["open_raw"], d["high_raw"], d["low_raw"]
    ao, ah, ac = d["adj_open"], d["adj_high"], d["adj_close"]
    zt_px, dt_px = d["zt_px"], d["dt_px"]
    is_zt, touched_zt, is_dt, is_locked_dt = d["is_zt"], d["touched_zt"], d["is_dt"], d["is_locked_dt"]
    is_ow_zt, is_zt_open = d["is_one_word_zt"], d["is_zt_open"]
    streak = d["streak"]
    amt, turn, fmv = d["amt"], d["turn"], d["float_mv"]
    ret1, open_gap = d["ret1"], d["open_gap"]
    pos20, pos60 = d["pos20"], d["pos60"]
    r3, r5, r10, r20 = d["r3"], d["r5"], d["r10"], d["r20"]
    ma5, ma10, ma20 = d["ma5"], d["ma10"], d["ma20"]
    vol_pr, vol_m20 = d["vol_prev_ratio"], d["vol_ma20_ratio"]
    zt20d, zt60d = d["zt_cnt_20d"], d["zt_cnt_60d"]
    clv, upsh = d["clv"], d["upper_shadow_ratio"]
    board_id, is_20_mat = d["board_id"], d["is_20_mat"]
    sw2_rk20 = d["sw2_ret20_rank"]

    kpl_by_date = d["kpl_by_date"]
    c2j = d["c2j"]
    zt_tape_map = d["zt_tape_map"]
    lhb_map = d["lhb_map"]
    biz_by_code = d["biz_by_code"]
    tox_map, reg_map = d["tox_dt_by_code"], d["reg_dt_by_code"]
    xq_map, gb_map = d["comm_xq_by_code"], d["comm_gb_by_code"]

    # Track KPL rolling plate heat (1d/5d/20d) strictly chronologically
    zt_px_adj_mat = np.where(d["qfq"] > 0, zt_px / d["qfq"], np.nan).astype(np.float32)
    sellable_close_mat = has_trade & (~is_locked_dt) & np.isfinite(ac) & (ac > 0)
    sellable_open_mat = has_trade & np.isfinite(dt_px) & (oraw > dt_px + 0.005) & np.isfinite(ao) & (ao > 0)
    mkt_dt20_arr = np.sum(is_dt & is_20_mat & (~is_st), axis=1).astype(np.int32)
    plate_hist: dict[str, deque[tuple[int, int]]] = defaultdict(deque)
    hr10_cache: dict[tuple[int, int], tuple[float, float]] = {}

    def get_hr10(ti_q: int, j_q: int) -> tuple[float, float]:
        key = (ti_q, j_q)
        if key not in hr10_cache:
            hr10_cache[key] = dl.compute_hr10_at(d, ti_q, j_q)
        return hr10_cache[key]

    i_start = int(np.searchsorted(dates, "2018-04-03", side="left"))
    i_end = T - 2  # need at least T+1 (and T+2 ideally; if T+1==T-1 we check later)
    if end_cutoff:
        i_end = min(i_end, int(np.searchsorted(dates, end_cutoff, side="right")) - 2)

    rows = []
    print(f"[E3 Extract] Scanning {dates[i_start]} .. {dates[i_end]} across KPL plates...", flush=True)

    for ti in range(i_start, i_end + 1):
        t_ds = str(dates[ti])
        t1 = ti + 1
        t1_ds = str(dates[t1])
        kpl_t = kpl_by_date.get(t_ds)
        if not kpl_t:
            continue

        # Advance plate_hist for rolling 5d/20d KPL plate heat
        today_plates = kpl_t["plates"]
        for pn, (_, cnt_k, _) in today_plates.items():
            plate_hist[pn].append((ti, cnt_k))
        if ti % 20 == 0:
            for pn, dq in list(plate_hist.items()):
                while dq and dq[0][0] <= ti - 20:
                    dq.popleft()
                if not dq:
                    del plate_hist[pn]

        # Compute today's KPL 5d rank (for DoubleHotTrap check)
        pl_5d_list = []
        for pn, dq in plate_hist.items():
            while dq and dq[0][0] <= ti - 20:
                dq.popleft()
            c5 = sum(cnt for tk, cnt in dq if tk >= ti - 4)
            c1 = today_plates[pn][1] if pn in today_plates else 0
            if c5 > 0:
                pl_5d_list.append((c5, c1, pn))
        pl_5d_list.sort(reverse=True)
        kpl_5d_rk_map = {pn: idx + 1 for idx, (_, _, pn) in enumerate(pl_5d_list)}

        kpl_prev = kpl_by_date.get(str(dates[ti - 1])) if ti >= 1 else None
        prev_plates = kpl_prev["plates"] if kpl_prev else {}

        # Market-wide max streak on T (non-ST)
        non_st_t = has_trade[ti] & (~is_st[ti]) & (dl_mat[ti] >= 2)
        mkt_max_streak = int(np.max(streak[ti, non_st_t])) if non_st_t.any() else 0
        mkt_ge4_cnt = int(np.sum(non_st_t & (streak[ti] >= 4)))
        mkt_zt10_t = int(d["mkt_zt10"][ti])
        mkt_zt20_t = int(d["mkt_zt20"][ti])

        # Precompute date strings for notice & community windows
        ts_t_1500 = t_ds + " 15:00:00"
        ts_t1_0925 = t1_ds + " 09:25:00"
        d_m90 = (pd.Timestamp(t1_ds) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        d_m10 = (pd.Timestamp(t1_ds) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        d_m5 = (pd.Timestamp(t_ds) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        d_m20 = (pd.Timestamp(t_ds) - pd.Timedelta(days=20)).strftime("%Y-%m-%d")

        # Evaluate each active plate on day T with >= 3 KPL / ZT stocks
        # Keep best (highest leader streak, then highest plate ZT count) per candidate j on day T
        best_per_j: dict[int, tuple[tuple, dict[str, Any]]] = {}

        for pname, (p_rk1, p_kpl_cnt, c_set) in today_plates.items():
            js_in_p = [c2j[c6] for c6 in c_set if c6 in c2j]
            if not js_in_p:
                continue
            # Actual traded non-ST ZT stocks in plate P on day T
            zt_js = [j for j in js_in_p if has_trade[ti, j] and (not is_st[ti, j]) and is_zt[ti, j]]
            p_zt_cnt = len(zt_js)
            if p_zt_cnt < 3:
                continue

            # Tier counts inside plate P on T
            s_vals = [(int(streak[ti, j]), int(is_ow_zt[ti, j]), float(amt[ti, j]), j) for j in zt_js]
            s_vals.sort(reverse=True)
            top_s_T, _, _, top_j_T = s_vals[0]
            has_1b = any(s == 1 for s, _, _, _ in s_vals)
            has_2b = any(s == 2 for s, _, _, _ in s_vals)
            has_3b = any(s == 3 for s, _, _, _ in s_vals)
            n_ge2b = sum(1 for s, _, _, _ in s_vals if s >= 2)
            tier_completeness = int(has_1b) + int(has_2b) + int(has_3b) + (1 if top_s_T >= 4 else 0)

            # Check W1 / W2 from active leader on T (top_s_T >= 4)
            w1_t_yizi, w1_t1_yizi, w2_hr10, w2_5b = False, False, False, False
            ldr_j_active = -1
            ldr_s_active = 0
            ldr_hr10_active = 100.0
            ldr_dev10_active = 0.0
            ldr_t1_susp = False
            if top_s_T >= 4:
                ldr_j_active = top_j_T
                ldr_s_active = top_s_T
                ldr_dev10_active, ldr_hr10_active = get_hr10(ti, ldr_j_active)
                w1_t_yizi = bool(is_ow_zt[ti, ldr_j_active])
                if has_trade[t1, ldr_j_active]:
                    w1_t1_yizi = bool(is_zt_open[t1, ldr_j_active])
                else:
                    ldr_t1_susp = True
                w2_hr10 = bool(ldr_hr10_active < 15.0)
                w2_5b = bool(ldr_s_active >= 5)

            # Check W3 from previous day's leader in same plate P (streak[T-1, L] >= 4 and ~is_zt[T, L])
            w3_break = False
            w3_strict = False
            ldr_j_break = -1
            ldr_s_break = 0
            ldr_break_ret1 = 0.0
            ldr_break_touched_zt = False
            ldr_break_is_dt = False
            if pname in prev_plates:
                _, _, prev_cset = prev_plates[pname]
                prev_js = [c2j[c6] for c6 in prev_cset if c6 in c2j]
                prev_cands = [
                    (int(streak[ti - 1, j]), float(amt[ti - 1, j]), j)
                    for j in prev_js
                    if has_trade[ti - 1, j] and (not is_st[ti - 1, j]) and streak[ti - 1, j] >= 4
                ]
                if prev_cands:
                    prev_cands.sort(reverse=True)
                    p_s, _, p_j = prev_cands[0]
                    # Check if p_j failed to close ZT on day T (and traded on T!)
                    if has_trade[ti, p_j] and (not is_zt[ti, p_j]):
                        w3_break = True
                        w3_strict = (top_s_T < p_s)  # no surviving >= p_s dragon still ZT on T
                        ldr_j_break = p_j
                        ldr_s_break = p_s
                        ldr_break_ret1 = float(ret1[ti, p_j]) if np.isfinite(ret1[ti, p_j]) else 0.0
                        ldr_break_touched_zt = bool(touched_zt[ti, p_j])
                        ldr_break_is_dt = bool(is_dt[ti, p_j])

            if not (w1_t_yizi or w1_t1_yizi or w2_hr10 or w2_5b or w3_break):
                continue

            # Assign representative leader for this plate event (active if W1/W2, else broken leader)
            rep_ldr_j = ldr_j_active if ldr_j_active >= 0 else ldr_j_break
            rep_ldr_s = ldr_s_active if ldr_j_active >= 0 else ldr_s_break
            if ldr_j_active >= 0:
                rep_ldr_hr10 = ldr_hr10_active
                rep_ldr_dev10 = ldr_dev10_active
            else:
                rep_ldr_dev10, rep_ldr_hr10 = get_hr10(ti, ldr_j_break)
            rep_ldr_fmv = float(fmv[ti, rep_ldr_j]) if np.isfinite(fmv[ti, rep_ldr_j]) else 50.0
            rep_ldr_c6 = str(codes[rep_ldr_j])

            # Plate 5d stats
            p_dq = plate_hist.get(pname)
            p_zt5 = sum(cnt for tk, cnt in p_dq if tk >= ti - 4) if p_dq else p_zt_cnt
            p_days5 = sum(1 for tk, cnt in p_dq if tk >= ti - 4 and cnt >= 2) if p_dq else 1
            p_rk5 = kpl_5d_rk_map.get(pname, 999)

            # Now inspect candidate catch-up stocks in zt_js
            for j in zt_js:
                if j == rep_ldr_j or j == ldr_j_active or j == ldr_j_break:
                    continue
                is20 = bool(is_20_mat[ti, j])
                b_id = int(board_id[j])
                stk_j = int(streak[ti, j])

                if is20:
                    if stk_j != 1:
                        continue
                    pool_type = "20cm_1B"
                elif b_id == 1:
                    if stk_j == 1:
                        pool_type = "10cm_1B"
                    elif stk_j == 2:
                        pool_type = "10cm_2B"
                    else:
                        continue
                else:
                    continue

                if dl_mat[ti, j] < 20 or cr[ti, j] < 2.0 or amt[ti, j] < 3e7:
                    continue

                # Priority key to resolve multi-plate membership for same (ti, j)
                prio_key = (
                    int(w1_t_yizi or w1_t1_yizi) + int(w2_hr10 or w2_5b),
                    rep_ldr_s,
                    p_zt_cnt,
                    -p_rk1,
                )
                if j in best_per_j and prio_key <= best_per_j[j][0]:
                    continue

                c6 = str(codes[j])
                n_plates_c = len(kpl_t["code_plates"].get(c6, []))
                mtag = kpl_t["multi_tag"].get(c6, "")
                has_plus_tag = ("+" in mtag)
                rev_match_pct, biz_concept_match, n_mainop_match = _match_biz_purity(biz_by_code.get(c6), pname, t_ds)

                # ZT micro tape (first_seal_time, seal_amount, open_board_count)
                tape = zt_tape_map.get((t_ds, c6))
                if tape is not None:
                    _, obc_t, samt_t, fst_t = tape
                    fst_sec = _parse_hhmmss_to_sec(fst_t)
                    seal_amt_ratio = (samt_t / float(amt[ti, j])) if amt[ti, j] > 0 else 0.0
                    has_tape = 1
                else:
                    obc_t, samt_t, fst_sec, seal_amt_ratio, has_tape = 0, 0.0, 99999, np.nan, 0

                # LHB at T
                lhb_t = lhb_map.get((t_ds, c6))
                if lhb_t is not None:
                    lhb_inst_net, lhb_lhasa_cnt, lhb_lhasa_share = lhb_t
                    has_lhb = 1
                else:
                    lhb_inst_net, lhb_lhasa_cnt, lhb_lhasa_share, has_lhb = 0.0, 0, 0.0, 0

                # Community counts (strictly <= T+1 09:25:00)
                xq_5d = _cnt_posts_window(xq_map.get(c6), d_m5, ts_t1_0925)
                xq_pre_open = _cnt_posts_window(xq_map.get(c6), ts_t_1500, ts_t1_0925)
                gb_5d = _cnt_posts_window(gb_map.get(c6), d_m5, ts_t1_0925)

                # Toxic / Regulatory veto strictly <= T+1 09:25:00
                tox_90 = _has_notice_between(tox_map.get(c6), d_m90, ts_t1_0925)
                reg_10 = _has_notice_between(reg_map.get(c6), d_m10, ts_t1_0925)
                veto_t1 = int(tox_90 or reg_10)

                # Candidate's own 10d headroom
                _, cand_hr10 = get_hr10(ti, j)
                fmv_j = float(fmv[ti, j]) if np.isfinite(fmv[ti, j]) else 50.0
                rel_fmv_ratio = fmv_j / max(rep_ldr_fmv, 1.0)

                # T+1 tradability & gap
                t1_ht = bool(has_trade[t1, j])
                t1_st = bool(is_st[t1, j])
                t1_zt_op = bool(is_zt_open[t1, j]) if t1_ht else True
                t1_ow_zt = bool(is_ow_zt[t1, j]) if t1_ht else True
                t1_ldt = bool(is_locked_dt[t1, j]) if t1_ht else True
                gap_t1 = float(open_gap[t1, j]) if (t1_ht and np.isfinite(open_gap[t1, j])) else np.nan
                buyable_open_t1 = bool(t1_ht and (not t1_st) and (not t1_zt_op) and (not t1_ow_zt) and (not t1_ldt) and np.isfinite(ao[t1, j]) and ao[t1, j] > 0)

                # Check T+1 intraday breakout triggers (with ALL failed boards in denominator!)
                # 1) 10cm +6.5% / 20cm +12% breakout
                brk_thr = 0.12 if is20 else 0.065
                brk_px_raw = max(float(oraw[t1, j]), float(d["ref_prev_c"][t1, j]) * (1.0 + brk_thr)) if (t1_ht and np.isfinite(d["ref_prev_c"][t1, j])) else np.nan
                hit_brk65 = bool(
                    t1_ht and (not t1_st) and (not t1_zt_op) and (not t1_ow_zt)
                    and np.isfinite(brk_px_raw) and (hraw[t1, j] >= brk_px_raw - 1e-4)
                )
                if hit_brk65:
                    if oraw[t1, j] >= brk_px_raw:
                        p_in_brk65 = float(ao[t1, j])
                    else:
                        # Conservative +0.30% breakout slip capped at zt_px_adj
                        p_in_brk65 = min(float(zt_px[t1, j] / d["qfq"][t1, j]), float((brk_px_raw / d["qfq"][t1, j]) * 1.003))
                else:
                    p_in_brk65 = np.nan

                # 2) Intraday ZT seal touch (打板): open < zt_px and high >= zt_px
                hit_brk_zt = bool(
                    t1_ht and (not t1_st) and (not t1_zt_op) and (not t1_ow_zt)
                    and np.isfinite(zt_px[t1, j]) and (hraw[t1, j] >= zt_px[t1, j] - 0.005)
                )
                p_in_zt = float(zt_px[t1, j] / d["qfq"][t1, j]) if hit_brk_zt else np.nan

                # DoubleHotTrap indicator (SW2 top 15% & KPL 5d top 8)
                sw2_rk_j = float(sw2_rk20[ti, j])
                double_hot = int((sw2_rk_j >= 0.85) and (p_rk5 <= 8))

                # Exit simulations (for T+1 Open buy, plus Brk65 and BrkZT when triggered)
                p_in_open = float(ao[t1, j]) if buyable_open_t1 else np.nan
                ex_open = {}
                if buyable_open_t1 and t1 + 1 < T:
                    for xm in ("X_T2_CLOSE", "X_ZT_RIDE", "X_3TO4_TREE", "X_20CM_TREE", "X_LEADER_LINK"):
                        g, eti, ers = _sim_single_exit(d, t1, j, p_in_open, xm, leader_j=rep_ldr_j, d1_breakout=False, zt_px_adj_j=zt_px_adj_mat[:, j], sellable_close_j=sellable_close_mat[:, j], sellable_open_j=sellable_open_mat[:, j], mkt_dt20_arr=mkt_dt20_arr)
                        ex_open[xm] = (g, eti, ers)
                else:
                    for xm in ("X_T2_CLOSE", "X_ZT_RIDE", "X_3TO4_TREE", "X_20CM_TREE", "X_LEADER_LINK"):
                        ex_open[xm] = (np.nan, -1, "UNBUYABLE")

                if hit_brk65 and t1 + 1 < T:
                    xm_b = "X_20CM_TREE" if is20 else "X_3TO4_TREE"
                    g_b65, eti_b65, ers_b65 = _sim_single_exit(d, t1, j, p_in_brk65, xm_b, leader_j=rep_ldr_j, d1_breakout=True, zt_px_adj_j=zt_px_adj_mat[:, j], sellable_close_j=sellable_close_mat[:, j], sellable_open_j=sellable_open_mat[:, j], mkt_dt20_arr=mkt_dt20_arr)
                    g_b65_t2c, eti_b65_t2c, _ = _sim_single_exit(d, t1, j, p_in_brk65, "X_T2_CLOSE", leader_j=rep_ldr_j, d1_breakout=True, zt_px_adj_j=zt_px_adj_mat[:, j], sellable_close_j=sellable_close_mat[:, j], sellable_open_j=sellable_open_mat[:, j], mkt_dt20_arr=mkt_dt20_arr)
                else:
                    g_b65, eti_b65, ers_b65, g_b65_t2c, eti_b65_t2c = np.nan, -1, "", np.nan, -1

                if hit_brk_zt and t1 + 1 < T:
                    xm_z = "X_20CM_TREE" if is20 else "X_3TO4_TREE"
                    g_bzt, eti_bzt, _ = _sim_single_exit(d, t1, j, p_in_zt, xm_z, leader_j=rep_ldr_j, d1_breakout=True, zt_px_adj_j=zt_px_adj_mat[:, j], sellable_close_j=sellable_close_mat[:, j], sellable_open_j=sellable_open_mat[:, j], mkt_dt20_arr=mkt_dt20_arr)
                    g_bzt_t2c, eti_bzt_t2c, _ = _sim_single_exit(d, t1, j, p_in_zt, "X_T2_CLOSE", leader_j=rep_ldr_j, d1_breakout=True, zt_px_adj_j=zt_px_adj_mat[:, j], sellable_close_j=sellable_close_mat[:, j], sellable_open_j=sellable_open_mat[:, j], mkt_dt20_arr=mkt_dt20_arr)
                else:
                    g_bzt, eti_bzt, g_bzt_t2c, eti_bzt_t2c = np.nan, -1, np.nan, -1

                bm5_j = float(ac[ti, j] / ma5[ti, j] - 1.0) if (np.isfinite(ma5[ti, j]) and ma5[ti, j] > 0) else 0.0
                row = {
                    "ti": ti, "t1": t1, "j": j, "sig_date": t_ds, "buy_date": t1_ds,
                    "code": c6, "ticker": str(tickers[j]), "pool": pool_type, "is_20": int(is20),
                    "plate": pname, "plate_rk1": int(p_rk1), "plate_rk5": int(p_rk5),
                    "plate_zt_cnt": int(p_zt_cnt), "plate_kpl_cnt": int(p_kpl_cnt),
                    "plate_zt5": int(p_zt5), "plate_days5": int(p_days5),
                    "plate_tier_comp": int(tier_completeness), "plate_ge2b": int(n_ge2b),
                    # Windows
                    "W1_T_yizi": int(w1_t_yizi), "W1_T1_yizi": int(w1_t1_yizi),
                    "W1_any_yizi": int(w1_t_yizi or w1_t1_yizi),
                    "W2_hr10": int(w2_hr10), "W2_5B": int(w2_5b), "W2_any": int(w2_hr10 or w2_5b),
                    "W3_break": int(w3_break), "W3_strict": int(w3_strict),
                    # Leader features
                    "ldr_code": rep_ldr_c6, "ldr_streak": int(rep_ldr_s),
                    "ldr_hr10_pit": round(float(rep_ldr_hr10), 2),
                    "ldr_dev10_pit": round(float(rep_ldr_dev10), 2),
                    "ldr_fmv_yi": round(rep_ldr_fmv, 2),
                    "ldr_t1_susp": int(ldr_t1_susp),
                    "ldr_break_ret1": round(float(ldr_break_ret1) * 100.0, 2),
                    "ldr_break_touched_zt": int(ldr_break_touched_zt),
                    "ldr_break_is_dt": int(ldr_break_is_dt),
                    # Candidate features (<= T or <= T+1 09:25)
                    "cand_streak": stk_j,
                    "cand_is_ow_t": int(is_ow_zt[ti, j]),
                    "cand_open_t_pct": round(float(open_gap[ti, j]) * 100.0, 2) if np.isfinite(open_gap[ti, j]) else 0.0,
                    "cand_close_raw": float(cr[ti, j]),
                    "cand_fmv_yi": round(fmv_j, 2),
                    "cand_rel_fmv_ldr": round(rel_fmv_ratio, 3),
                    "cand_amt_yi": round(float(amt[ti, j] / 1e8), 2),
                    "cand_turn_pct": round(float(turn[ti, j]), 2) if np.isfinite(turn[ti, j]) else np.nan,
                    "cand_vol_prev_r": round(float(vol_pr[ti, j]), 2) if np.isfinite(vol_pr[ti, j]) else np.nan,
                    "cand_vol_ma20_r": round(float(vol_m20[ti, j]), 2) if np.isfinite(vol_m20[ti, j]) else np.nan,
                    "cand_pos20": round(float(pos20[ti, j]), 3),
                    "cand_pos60": round(float(pos60[ti, j]), 3),
                    "cand_r5_pct": round(float(r5[ti, j]) * 100.0, 2) if np.isfinite(r5[ti, j]) else np.nan,
                    "cand_r20_pct": round(float(r20[ti, j]) * 100.0, 2) if np.isfinite(r20[ti, j]) else np.nan,
                    "cand_bm5_pct": round(bm5_j * 100.0, 2),
                    "cand_zt20d": int(zt20d[ti, j]),
                    "cand_zt60d": int(zt60d[ti, j]),
                    "cand_hr10_pit": round(float(cand_hr10), 2),
                    # Concept / Purity / Tape / LHB / Community / Regime
                    "n_kpl_plates": int(n_plates_c),
                    "has_kpl_plus_tag": int(has_plus_tag),
                    "biz_max_rev_pct": round(rev_match_pct * 100.0, 2),
                    "biz_concept_match": int(biz_concept_match),
                    "biz_mainop_cnt": int(n_mainop_match),
                    "has_tape": int(has_tape),
                    "fst_sec": int(fst_sec),
                    "seal_amt_ratio": round(float(seal_amt_ratio), 4) if np.isfinite(seal_amt_ratio) else np.nan,
                    "open_board_cnt": int(obc_t),
                    "has_lhb": int(has_lhb),
                    "lhb_inst_net_wan": round(float(lhb_inst_net), 1),
                    "lhb_lhasa_cnt": int(lhb_lhasa_cnt),
                    "lhb_lhasa_share": round(float(lhb_lhasa_share), 3),
                    "xq_5d": int(xq_5d),
                    "xq_pre_open": int(xq_pre_open),
                    "gb_5d": int(gb_5d),
                    "veto_t1": int(veto_t1),
                    "tox_90": int(tox_90),
                    "reg_10": int(reg_10),
                    "sw2_rk20": round(sw2_rk_j, 3),
                    "double_hot_trap": int(double_hot),
                    "mkt_zt10": mkt_zt10_t,
                    "mkt_zt20": mkt_zt20_t,
                    "mkt_max_streak": mkt_max_streak,
                    "mkt_ge4_cnt": mkt_ge4_cnt,
                    "mkt_up_ratio": round(float(d["mkt_up_ratio"][ti]), 3),
                    "csi300_r5_pct": round(float(d["csi300_r5"][ti]) * 100.0, 2),
                    "weekday_t1": int(pd.Timestamp(t1_ds).weekday()),
                    # Entry & Exits
                    "buyable_open_t1": int(buyable_open_t1),
                    "gap_t1_pct": round(float(gap_t1) * 100.0, 2) if np.isfinite(gap_t1) else np.nan,
                    "t1_zt_seal": int(is_zt[t1, j]) if t1_ht else 0,
                    "t1_touched_zt": int(touched_zt[t1, j]) if t1_ht else 0,
                    "hit_brk65": int(hit_brk65),
                    "hit_brk_zt": int(hit_brk_zt),
                    "g_t2c": float(ex_open["X_T2_CLOSE"][0]),
                    "ex_t2c": int(ex_open["X_T2_CLOSE"][1]),
                    "g_ztr": float(ex_open["X_ZT_RIDE"][0]),
                    "ex_ztr": int(ex_open["X_ZT_RIDE"][1]),
                    "g_3t4": float(ex_open["X_3TO4_TREE"][0]),
                    "ex_3t4": int(ex_open["X_3TO4_TREE"][1]),
                    "rs_3t4": str(ex_open["X_3TO4_TREE"][2]),
                    "g_20cm": float(ex_open["X_20CM_TREE"][0]),
                    "ex_20cm": int(ex_open["X_20CM_TREE"][1]),
                    "rs_20cm": str(ex_open["X_20CM_TREE"][2]),
                    "g_ll": float(ex_open["X_LEADER_LINK"][0]),
                    "ex_ll": int(ex_open["X_LEADER_LINK"][1]),
                    "rs_ll": str(ex_open["X_LEADER_LINK"][2]),
                    "g_brk65_tree": float(g_b65),
                    "ex_brk65_tree": int(eti_b65),
                    "g_brk65_t2c": float(g_b65_t2c),
                    "ex_brk65_t2c": int(eti_b65_t2c),
                    "g_brkzt_tree": float(g_bzt),
                    "ex_brkzt_tree": int(eti_bzt),
                    "g_brkzt_t2c": float(g_bzt_t2c),
                    "ex_brkzt_t2c": int(eti_bzt_t2c),
                }
                best_per_j[j] = (prio_key, row)

        for _, row in best_per_j.values():
            rows.append(row)

    df = pd.DataFrame(rows)
    print(f"[E3 Extract Done] Extracted {len(df):,} candidate events in {time.time() - t0:.1f}s.", flush=True)
    return df


if __name__ == "__main__":
    d = dl.load_8y_pit_data(use_cache=True)
    df = extract_all_candidates(d)
    out_pq = dl.CACHE_DIR / "e3_candidates_8y.parquet"
    df.to_parquet(out_pq, index=False)
    print("Saved:", out_pq, "shape:", df.shape)
    print("Pool x Window counts (buyable_open_t1==1, veto_t1==0):")
    sub = df[(df["buyable_open_t1"] == 1) & (df["veto_t1"] == 0)]
    for p in ["10cm_1B", "10cm_2B", "20cm_1B"]:
        sp = sub[sub["pool"] == p]
        print(f"  {p}: total={len(sp)}, W1_T={int(sp['W1_T_yizi'].sum())}, W1_T1={int(sp['W1_T1_yizi'].sum())}, "
              f"W2_hr10={int(sp['W2_hr10'].sum())}, W2_5B={int(sp['W2_5B'].sum())}, W3={int(sp['W3_break'].sum())}")

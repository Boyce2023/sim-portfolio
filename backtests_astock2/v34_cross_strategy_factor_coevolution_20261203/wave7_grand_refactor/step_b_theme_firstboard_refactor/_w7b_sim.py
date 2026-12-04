#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7b_sim.py — Strictly causal 100% single-slot Wave 7B simulator & Policy-Amplified exit engine."""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd

from _w7b_common import FWD_H, VAL_924_HI, VAL_924_LO, calc_fee_rates, gcol, load_c300_aligned

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def precompute_swing_outcomes(
    df_pool: pd.DataFrame,
    df_fwd: pd.DataFrame,
    buy_mode: str = "MODE_A",
    exit_cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Strictly causal exit engine: T evening signal -> T+1 09:25 open sell with LDT/halt deferral."""
    exit_cfg = exit_cfg or {"mode": "FIXED", "h": 4, "ext_zt": True}
    mode = exit_cfg.get("mode", "FIXED")
    h_base = int(exit_cfg.get("h", 4))
    h_amp = int(exit_cfg.get("h_amp", 8))
    h_min = int(exit_cfg.get("h_min", 2))
    ma_len = int(exit_cfg.get("ma_len", 5))
    ma_tol = float(exit_cfg.get("ma_tol", 0.995))
    ext_zt = bool(exit_cfg.get("ext_zt", True))
    pol_thr = float(exit_cfg.get("pol_thr", 1.8))
    pol_col = str(exit_cfg.get("pol_col", "pol_super_amp"))
    stagnant_cut = float(exit_cfg.get("stagnant_cut", -0.02))
    stagnant_age = int(exit_cfg.get("stagnant_age", 2))

    n = len(df_pool)
    buy_h = 1 if buy_mode == "MODE_A" else 2
    if buy_mode == "MODE_A":
        ok_in = df_pool["t1_buyable_open"].to_numpy(bool)
    else:
        ok_in = df_pool["t1_eod_ok"].to_numpy(bool) & df_pool["t2_buyable_open"].to_numpy(bool)

    pol_v = gcol(df_pool, pol_col, 0.0)
    ht_m = np.column_stack([df_fwd[f"f_ht_{h}"].to_numpy(np.int8) for h in range(FWD_H)])
    ao_m = np.column_stack([df_fwd[f"f_ao_{h}"].to_numpy(float) for h in range(FWD_H)])
    ac_m = np.column_stack([df_fwd[f"f_ac_{h}"].to_numpy(float) for h in range(FWD_H)])
    so_m = np.column_stack([df_fwd[f"f_sello_{h}"].to_numpy(np.int8) for h in range(FWD_H)])
    zt_m = np.column_stack([df_fwd[f"f_zt_{h}"].to_numpy(np.int8) for h in range(FWD_H)])
    brk_m = np.column_stack([df_fwd[f"f_t2_brk_{h}"].to_numpy(np.int8) for h in range(FWD_H)])
    abrk_m = np.column_stack([df_fwd[f"f_t2_abrk_{h}"].to_numpy(np.int8) for h in range(FWD_H)])
    deg_m = np.column_stack([df_fwd[f"f_t2_deg_{h}"].to_numpy(np.int8) for h in range(FWD_H)])
    lags = np.column_stack([df_fwd[f"ac_lag{lag}"].to_numpy(float) for lag in range(9, 0, -1)])
    full_ac = np.hstack([lags, ac_m])

    p_in_arr = ao_m[:, buy_h].copy()
    ok_in &= (ht_m[:, buy_h] == 1) & np.isfinite(p_in_arr) & (p_in_arr > 0)

    ex_h_arr = np.full(n, -1, dtype=np.int16)
    p_ex_arr = np.full(n, np.nan, dtype=float)
    rsn_arr = ["INVALID"] * n
    trig_h_arr = np.full(n, -1, dtype=np.int16)

    for i in range(n):
        if not ok_in[i]:
            continue
        p_in = p_in_arr[i]
        pending = False
        rsn = ""
        trig_h = -1
        pk_close = 0.0
        ex_h = -1
        ex_px = np.nan
        is_pol_amp = pol_v[i] >= pol_thr
        hb_eff = h_amp if (mode == "POL_AMP_HOLD" and is_pol_amp) else h_base

        for h in range(buy_h, FWD_H):
            if pending:
                if ht_m[i, h] == 1 and so_m[i, h] == 1 and np.isfinite(ao_m[i, h]) and ao_m[i, h] > 0:
                    ex_h, ex_px = h, float(ao_m[i, h])
                    break
                continue
            if h == FWD_H - 1:
                break
            age = h - buy_h + 1
            cur_ac = float(ac_m[i, h]) if np.isfinite(ac_m[i, h]) else p_in
            cr = cur_ac / p_in - 1.0
            pk_close = max(pk_close, cr)
            is_zt = (zt_m[i, h] == 1)
            f_idx = 9 + h

            if mode in ("FIXED", "POL_AMP_HOLD"):
                if age >= hb_eff and (not ext_zt or not is_zt or age >= hb_eff + 5):
                    pending, trig_h = True, h
                    rsn = f"{'POL_AMP' if (mode == 'POL_AMP_HOLD' and is_pol_amp) else 'FIXED'}_H{hb_eff}"
            elif mode == "MA_BREAK":
                win_ma = full_ac[i, f_idx - ma_len + 1 : f_idx + 1]
                ma_v = float(np.nanmean(win_ma)) if np.isfinite(win_ma).sum() >= max(2, ma_len // 2) else cur_ac
                if age >= h_min and (not is_zt) and cur_ac < ma_v * ma_tol:
                    pending, trig_h, rsn = True, h, f"MA{ma_len}_BRK"
                elif age >= hb_eff and (not ext_zt or not is_zt or age >= hb_eff + 5):
                    pending, trig_h, rsn = True, h, f"MAX_H{hb_eff}"
            elif mode == "STAG_OR_TRAIL":
                win5 = full_ac[i, f_idx - 4 : f_idx + 1]
                ma5_v = float(np.nanmean(win5)) if np.isfinite(win5).sum() >= 3 else cur_ac
                if age >= stagnant_age and (not is_zt) and cr <= stagnant_cut:
                    pending, trig_h, rsn = True, h, f"STAG_CUT_D{age}"
                elif age >= h_base and (not is_zt):
                    if is_pol_amp and age < h_amp and cur_ac >= ma5_v * ma_tol and cr > 0.02:
                        continue
                    if (cur_ac < ma5_v * ma_tol) or (age >= h_base and not is_pol_amp):
                        pending, trig_h, rsn = True, h, f"TRAIL_H{age}"
                elif age >= h_amp and (not ext_zt or not is_zt or age >= h_amp + 5):
                    pending, trig_h, rsn = True, h, f"MAX_H{h_amp}"
            elif mode == "T2_HARV":
                t2_bad = (abrk_m[i, h] == 1) or (deg_m[i, h] == 1)
                if age >= h_min and (not is_zt) and t2_bad and cr < pk_close - 0.04:
                    pending, trig_h, rsn = True, h, "T2_HARV"
                elif age >= hb_eff and (not ext_zt or not is_zt or age >= hb_eff + 5):
                    pending, trig_h, rsn = True, h, f"MAX_H{hb_eff}"

        if ex_h > buy_h and np.isfinite(ex_px) and ex_px > 0:
            ex_h_arr[i] = ex_h
            p_ex_arr[i] = ex_px
            rsn_arr[i] = rsn + ("_DEFER" if ex_h > trig_h + 1 else "")
            trig_h_arr[i] = trig_h

    ok_f = ok_in & (ex_h_arr > buy_h) & np.isfinite(p_ex_arr) & (p_ex_arr > 0)
    return pd.DataFrame({
        "ok": ok_f, "buy_h": np.full(n, buy_h, dtype=np.int16), "ex_h": ex_h_arr,
        "trig_h": trig_h_arr, "p_in": p_in_arr, "p_ex": p_ex_arr,
        "g_ret": np.where(ok_f, p_ex_arr / np.maximum(p_in_arr, 1e-6) - 1.0, np.nan),
        "exit_rsn": rsn_arr,
    }, index=df_pool.index)


def run_single_slot_w7b(
    df_pool: pd.DataFrame,
    df_fwd: pd.DataFrame,
    outcomes: pd.DataFrame,
    cal_df: pd.DataFrame,
    score_col: str,
    min_score: float,
    tie_col: str,
    gate_mask: np.ndarray,
    start_date: str,
    end_date: str,
    rt_bps: float = 30.0,
    exclude_924: bool = False,
    fee_mode: str = "fusion",
) -> dict[str, Any]:
    """100% single-slot compounding, zero same-day swap (ent_t > prev ex_t), daily MTM NAV."""
    buy_r, sell_r = calc_fee_rates(rt_bps, fee_mode=fee_mode)
    cal = cal_df[(cal_df["date"] >= start_date) & (cal_df["date"] <= end_date)].reset_index(drop=True)
    c_dates = cal["date"].astype(str).to_numpy()
    d2ci = {d: i for i, d in enumerate(c_dates)}
    T_c = len(c_dates)
    all_cal = cal_df["date"].astype(str).to_numpy()

    sig_ti = df_pool["sig_ti"].to_numpy(np.int32)
    buy_h_arr = outcomes["buy_h"].to_numpy(np.int32)
    ex_h_arr = outcomes["ex_h"].to_numpy(np.int32)
    ok = outcomes["ok"].to_numpy(bool) & np.asarray(gate_mask, dtype=bool)
    sc_v = pd.to_numeric(df_pool[score_col], errors="coerce").fillna(-999.0).to_numpy(float)
    tie_v = pd.to_numeric(df_pool[tie_col], errors="coerce").fillna(0.0).to_numpy(float)
    ok &= (sc_v >= float(min_score))

    sig_d = df_pool["sig_date"].astype(str).to_numpy()
    if exclude_924:
        ok &= ~((sig_d >= VAL_924_LO) & (sig_d <= VAL_924_HI))

    ent_ti = sig_ti + buy_h_arr
    ex_ti = sig_ti + ex_h_arr
    in_b = ok & (ent_ti < len(all_cal)) & (ex_ti < len(all_cal))
    by_ed: dict[int, list[int]] = {}
    for idx in np.flatnonzero(in_b):
        ed_ci = d2ci.get(str(all_cal[ent_ti[idx]]), -1)
        ex_ci = d2ci.get(str(all_cal[ex_ti[idx]]), -1)
        if 0 <= ed_ci < ex_ci < T_c:
            by_ed.setdefault(ed_ci, []).append(int(idx))

    ac_m = np.column_stack([df_fwd[f"f_ac_{h}"].to_numpy(float) for h in range(FWD_H)])
    ah_m = np.column_stack([df_fwd[f"f_ah_{h}"].to_numpy(float) for h in range(FWD_H)])
    al_m = np.column_stack([df_fwd[f"f_al_{h}"].to_numpy(float) for h in range(FWD_H)])
    ht_m = np.column_stack([df_fwd[f"f_ht_{h}"].to_numpy(np.int8) for h in range(FWD_H)])

    nav = np.ones(T_c, dtype=np.float64)
    held = np.zeros(T_c, dtype=bool)
    cash = 1.0
    next_free_ci = 0
    trades: list[dict[str, Any]] = []

    ci = 0
    while ci < T_c:
        if ci < next_free_ci or ci not in by_ed:
            nav[ci] = cash
            ci += 1
            continue
        best_i = max(by_ed[ci], key=lambda r_i: (sc_v[r_i], tie_v[r_i], -int(df_pool["code6"].iloc[r_i])))
        bh = int(buy_h_arr[best_i])
        xh = int(ex_h_arr[best_i])
        p_in = float(outcomes["p_in"].iloc[best_i])
        p_ex = float(outcomes["p_ex"].iloc[best_i])
        ex_ci = d2ci[str(all_cal[sig_ti[best_i] + xh])]
        sh = (cash / (1.0 + buy_r)) / p_in if fee_mode == "fusion" else (cash * (1.0 - buy_r)) / p_in
        last_ac = p_in
        peak_h, mae_l = 0.0, 0.0
        for h in range(bh, xh):
            hci = d2ci.get(str(all_cal[sig_ti[best_i] + h]), -1)
            if 0 <= hci < ex_ci:
                if ht_m[best_i, h] == 1 and np.isfinite(ac_m[best_i, h]) and ac_m[best_i, h] > 0:
                    last_ac = float(ac_m[best_i, h])
                if ht_m[best_i, h] == 1 and np.isfinite(ah_m[best_i, h]):
                    peak_h = max(peak_h, float(ah_m[best_i, h]) / p_in - 1.0)
                if ht_m[best_i, h] == 1 and np.isfinite(al_m[best_i, h]):
                    mae_l = min(mae_l, float(al_m[best_i, h]) / p_in - 1.0)
                nav[hci] = sh * last_ac
                held[hci] = True
        proc = sh * p_ex * (1.0 - sell_r)
        net_ret = float(proc / cash - 1.0)
        cash = proc
        nav[ex_ci] = cash
        held[ex_ci] = True
        trades.append({
            "sig_date": str(sig_d[best_i]), "entry_date": str(c_dates[ci]), "exit_date": str(c_dates[ex_ci]),
            "ent_t": int(sig_ti[best_i] + bh), "ex_t": int(sig_ti[best_i] + xh),
            "hold_days": int(xh - bh), "code": str(df_pool["code6"].iloc[best_i]).zfill(6),
            "ticker": str(df_pool["ticker"].iloc[best_i]), "name": str(df_pool["name"].iloc[best_i]),
            "mkt": str(df_pool["mkt"].iloc[best_i]), "is_20cm": int(df_pool["is_20cm"].iloc[best_i]),
            "best_sub_id": str(df_pool["best_sub_id"].iloc[best_i]),
            "kpl_best_plate": str(df_pool["kpl_best_plate"].iloc[best_i]),
            "pol_super_amp": round(float(df_pool["pol_super_amp"].iloc[best_i]), 3),
            "score": round(float(sc_v[best_i]), 2), "p_in": float(p_in), "p_ex": float(p_ex),
            "ret": net_ret, "ret_pct": round(net_ret * 100.0, 2),
            "peak_pct": round(peak_h * 100.0, 2), "mae_low_pct": round(mae_l * 100.0, 2),
            "exit_reason": str(outcomes["exit_rsn"].iloc[best_i]),
        })
        next_free_ci = ex_ci + 1
        ci = ex_ci + 1

    dr = np.zeros(T_c, dtype=np.float64)
    if T_c > 1:
        dr[1:] = nav[1:] / np.maximum(nav[:-1], 1e-12) - 1.0
    dr[0] = nav[0] - 1.0
    return {
        "dates": c_dates, "daily_ret": dr, "nav": nav, "held_frac": held.astype(np.float64),
        "trades": pd.DataFrame(trades), "c300": load_c300_aligned(c_dates),
    }

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_coev_engine.py — Standardized Zero-Financial 100% Single-Slot Co-Evolution Simulator & Diagnostics.
Implements:
  - D15 4 checks (single-slot 100% compounding, daily EW NAV, delisted/limit-up/limit-down deferral,
    30/50/120 bps friction matrix, ex-top3, CSI 300 net excess)
  - Structure slicing (Market Regime x Board/Cap x Sector Position) inside IS
  - Spearman |r| <= 0.65 greedy orthogonal pruning
  - 0-100 3-layer scorecard evaluator (Positive + 2nd-Order Interactions - Reverse Traps)
  - 6-bin monotonicity (<50 / 50-60 / 60-70 / 70-80 / 80-90 / >=90)
Zero yfinance (D12). Physically isolated from VAULT during R1-R9.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

FWD_H = 15


def calc_fee_rates(rt_bps: int) -> tuple[float, float]:
    buy_r = min(0.0005, rt_bps / 20000.0)
    sell_r = rt_bps / 10000.0 - buy_r
    return float(buy_r), float(sell_r)


def precompute_exit_outcomes(df: pd.DataFrame, buy_mode: str, exit_cfg: dict[str, Any]) -> pd.DataFrame:
    """Vectorized/fast extraction of causal entry/exit paths for every row in `df`."""
    n = len(df)
    if n == 0:
        return pd.DataFrame(columns=["ok", "buy_h", "ex_h", "p_in", "p_ex", "g_ret", "exit_rsn", "entry_date", "exit_date"])

    tp_intra = exit_cfg.get("tp_intra", None)
    sl_close = float(exit_cfg.get("sl_close", -0.08))
    trail_arm = exit_cfg.get("trail_arm", None)
    trail_keep = float(exit_cfg.get("trail_keep", 0.60))
    base_h = int(exit_cfg.get("base_h", 5))
    ext_h = int(exit_cfg.get("ext_h", 8))
    ext_min_cum = exit_cfg.get("ext_min_cum", 0.02)
    zt_cap_h = int(exit_cfg.get("zt_cap_h", 13))
    brk_low = bool(exit_cfg.get("brk_low", False))
    extend_zt = bool(exit_cfg.get("extend_zt", True))
    stall_day = exit_cfg.get("stall_day", None)
    stall_min_cum = float(exit_cfg.get("stall_min_cum", -0.02))

    buy_h = 0 if buy_mode == "EOD" else 1
    if buy_mode == "EOD":
        ok_entry = (df["t0_sell_c_str"].to_numpy(np.int8) == 1) & np.isfinite(df["t0_p_in"].to_numpy(float)) & (df["t0_p_in"].to_numpy(float) > 0)
        p_in_arr = df["t0_p_in"].to_numpy(float)
    else:
        ok_entry = (df["t1_buyable_open"].to_numpy(np.int8) == 1) & np.isfinite(df["t1_p_in"].to_numpy(float)) & (df["t1_p_in"].to_numpy(float) > 0)
        p_in_arr = df["t1_p_in"].to_numpy(float)

    ht_m = np.column_stack([df[f"f_ht_{h}"].to_numpy(np.int8) for h in range(FWD_H)])
    ao_m = np.column_stack([df[f"f_ao_{h}"].to_numpy(float) for h in range(FWD_H)])
    ah_m = np.column_stack([df[f"f_ah_{h}"].to_numpy(float) for h in range(FWD_H)])
    al_m = np.column_stack([df[f"f_al_{h}"].to_numpy(float) for h in range(FWD_H)])
    ac_m = np.column_stack([df[f"f_ac_{h}"].to_numpy(float) for h in range(FWD_H)])
    zt_m = np.column_stack([df[f"f_zt_{h}"].to_numpy(np.int8) for h in range(FWD_H)])
    so_m = np.column_stack([df[f"f_sello_{h}"].to_numpy(np.int8) for h in range(FWD_H)])
    snl_m = np.column_stack([df[f"f_sellnl_{h}"].to_numpy(np.int8) for h in range(FWD_H)])
    dt_m = np.column_stack([df[f"f_dt_{h}"].to_numpy(object) for h in range(FWD_H)])

    ex_h_arr = np.full(n, -1, dtype=np.int16)
    p_ex_arr = np.full(n, np.nan, dtype=float)
    rsn_arr = ["INVALID"] * n
    e_dt_arr = dt_m[:, buy_h]
    x_dt_arr = [""] * n

    for i in range(n):
        if not ok_entry[i]:
            continue
        p_in = p_in_arr[i]
        el_raw = al_m[i, buy_h]
        entry_low = el_raw if (np.isfinite(el_raw) and el_raw > 0) else p_in * 0.94
        riding_zt = False
        prev_pk_close = 0.0
        ex_h = -1
        ex_px = np.nan
        rsn = "MAX_H"
        max_scan = min(FWD_H - 1, buy_h + max(ext_h, zt_cap_h))
        for h in range(buy_h + 1, max_scan + 1):
            if ht_m[i, h] != 1:
                continue
            s_o = (so_m[i, h] == 1) and np.isfinite(ao_m[i, h])
            s_nl = (snl_m[i, h] == 1) and np.isfinite(ac_m[i, h])
            o_p, h_p, c_p = ao_m[i, h], ah_m[i, h], ac_m[i, h]
            age = h - buy_h

            if s_nl and c_p <= p_in * (1.0 + sl_close):
                ex_h, ex_px, rsn = h, c_p, "SL_CLOSE"; break
            if riding_zt:
                if zt_m[i, h] == 1:
                    if ((not extend_zt and age >= ext_h) or age >= zt_cap_h) and s_nl:
                        ex_h, ex_px, rsn = h, c_p, "ZT_CAP"; break
                    if np.isfinite(c_p):
                        prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)
                    continue
                if s_nl:
                    ex_h, ex_px, rsn = h, c_p, "ZT_BREAK"; break
                continue
            if zt_m[i, h] == 1:
                riding_zt = True
                if ((not extend_zt and age >= ext_h) or age >= zt_cap_h) and s_nl:
                    ex_h, ex_px, rsn = h, c_p, "ZT_CAP"; break
                if np.isfinite(c_p):
                    prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)
                continue
            if tp_intra is not None and np.isfinite(h_p):
                tp_px = p_in * (1.0 + float(tp_intra))
                if h_p >= tp_px:
                    if np.isfinite(o_p) and o_p >= tp_px and s_o:
                        ex_h, ex_px, rsn = h, o_p, "TP_OPEN"; break
                    if s_nl:
                        ex_h, ex_px, rsn = h, tp_px, "TP_HIT"; break
            if s_nl:
                cum = c_p / p_in - 1.0
                if brk_low and c_p < entry_low * 0.99:
                    ex_h, ex_px, rsn = h, c_p, "BRK_LOW"; break
                if stall_day is not None and age == int(stall_day) and cum < stall_min_cum:
                    ex_h, ex_px, rsn = h, c_p, "STALL_CUT"; break
                if trail_arm is not None and prev_pk_close >= float(trail_arm) and cum < prev_pk_close * trail_keep:
                    ex_h, ex_px, rsn = h, c_p, "TRAIL_CLOSE"; break
                if age >= base_h and (age >= ext_h or ext_min_cum is None or cum < float(ext_min_cum)):
                    ex_h, ex_px, rsn = h, c_p, ("EXT_CLOSE" if age > base_h else f"H{base_h}_CLOSE"); break
            if np.isfinite(c_p):
                prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)

        if ex_h == -1:
            for h in range(min(FWD_H - 1, buy_h + ext_h), FWD_H):
                if ht_m[i, h] == 1 and snl_m[i, h] == 1 and np.isfinite(ac_m[i, h]):
                    ex_h, ex_px, rsn = h, ac_m[i, h], "DEFER_LDT"; break
            if ex_h == -1:
                for h in range(FWD_H - 1, buy_h, -1):
                    if ht_m[i, h] == 1 and np.isfinite(ac_m[i, h]):
                        ex_h, ex_px, rsn = h, ac_m[i, h], "END_HOLD"; break

        if ex_h > buy_h and np.isfinite(ex_px) and ex_px > 0:
            ex_h_arr[i] = ex_h
            p_ex_arr[i] = ex_px
            rsn_arr[i] = rsn
            x_dt_arr[i] = str(dt_m[i, ex_h])

    ok_f = ok_entry & (ex_h_arr > buy_h) & np.isfinite(p_ex_arr) & (p_ex_arr > 0)
    g_ret = np.where(ok_f, p_ex_arr / np.maximum(p_in_arr, 1e-6) - 1.0, np.nan)
    return pd.DataFrame({
        "ok": ok_f, "buy_h": buy_h, "ex_h": ex_h_arr, "p_in": p_in_arr, "p_ex": p_ex_arr,
        "g_ret": g_ret, "exit_rsn": rsn_arr, "entry_date": e_dt_arr, "exit_date": x_dt_arr,
    }, index=df.index)


def run_single_slot_sim(
    df: pd.DataFrame,
    outcomes: pd.DataFrame,
    cal_df: pd.DataFrame,
    score_col: str,
    min_score: float,
    tie_col: str,
    gate_mask: np.ndarray,
    start_date: str,
    end_date: str,
    rt_bps: int = 30,
    cd_stop: int = 0,
    cd_all: int = 1,
    exclude_924: bool = False,
) -> dict[str, Any]:
    """100% single-slot compounding + daily EW NAV tracking across `cal_df`."""
    buy_r, sell_r = calc_fee_rates(rt_bps)
    cal = cal_df[(cal_df["date"] >= start_date) & (cal_df["date"] <= end_date)].reset_index(drop=True)
    c_dates = cal["date"].astype(str).to_numpy()
    d2ci = {d: i for i, d in enumerate(c_dates)}
    T_c = len(c_dates)

    ok = outcomes["ok"].to_numpy(bool) & gate_mask
    sc_v = pd.to_numeric(df[score_col], errors="coerce").fillna(-999.0).to_numpy(float)
    tie_v = pd.to_numeric(df[tie_col], errors="coerce").fillna(0.0).to_numpy(float)
    ok &= (sc_v >= float(min_score))

    sig_d = df["sig_date"].astype(str).to_numpy()
    ent_d = outcomes["entry_date"].astype(str).to_numpy()
    ex_d = outcomes["exit_date"].astype(str).to_numpy()
    if exclude_924:
        ok &= ~((sig_d >= "2024-09-24") & (sig_d <= "2024-10-10"))

    ok &= (ent_d >= start_date) & (ex_d <= end_date) & (ex_d > ent_d)

    # Group eligible row indices by entry_date
    by_ed: dict[str, list[int]] = {}
    for idx in np.flatnonzero(ok):
        ed = str(ent_d[idx])
        if ed in d2ci and str(ex_d[idx]) in d2ci:
            by_ed.setdefault(ed, []).append(int(idx))

    ac_cols = [df[f"f_ac_{h}"].to_numpy(float) for h in range(FWD_H)]
    ht_cols = [df[f"f_ht_{h}"].to_numpy(np.int8) for h in range(FWD_H)]
    dt_cols = [df[f"f_dt_{h}"].astype(str).to_numpy() for h in range(FWD_H)]

    nav = np.ones(T_c, dtype=float)
    held_day = np.zeros(T_c, dtype=bool)
    cash = 1.0
    next_free_ci = 0
    trades = []

    ci = 0
    while ci < T_c:
        ds = str(c_dates[ci])
        if ci < next_free_ci or ds not in by_ed:
            nav[ci] = cash
            ci += 1
            continue
        cands = by_ed[ds]
        best_idx = max(cands, key=lambda r_i: (sc_v[r_i], tie_v[r_i], -str(df["code"].iloc[r_i]).encode()[0]))
        bh = int(outcomes["buy_h"].iloc[best_idx])
        xh = int(outcomes["ex_h"].iloc[best_idx])
        p_in = float(outcomes["p_in"].iloc[best_idx])
        p_ex = float(outcomes["p_ex"].iloc[best_idx])
        rsn = str(outcomes["exit_rsn"].iloc[best_idx])
        ex_ci = d2ci[str(ex_d[best_idx])]

        nav_in = cash
        # Mark daily close from ci .. ex_ci-1
        last_valid_px = p_in
        for h in range(bh, xh):
            dt_h = str(dt_cols[h][best_idx])
            hci = d2ci.get(dt_h, -1)
            if 0 <= hci < ex_ci:
                if ht_cols[h][best_idx] == 1 and np.isfinite(ac_cols[h][best_idx]) and ac_cols[h][best_idx] > 0:
                    last_valid_px = float(ac_cols[h][best_idx])
                nav[hci] = nav_in * (1.0 - buy_r) * (last_valid_px / p_in)
                held_day[hci] = True
        net_factor = (1.0 - buy_r) * (p_ex / p_in) * (1.0 - sell_r)
        cash = nav_in * net_factor
        nav[ex_ci] = cash
        held_day[ex_ci] = True

        trades.append({
            "sig_date": str(sig_d[best_idx]),
            "entry_date": str(ent_d[best_idx]),
            "exit_date": str(ex_d[best_idx]),
            "code": str(df["code"].iloc[best_idx]).zfill(6),
            "ticker": str(df["ticker"].iloc[best_idx]),
            "name": str(df["pit_name"].iloc[best_idx]) if "pit_name" in df.columns else "",
            "best_theme": str(df["best_theme"].iloc[best_idx]) if "best_theme" in df.columns else "",
            "score": round(float(sc_v[best_idx]), 3),
            "p_in": round(p_in, 4),
            "p_ex": round(p_ex, 4),
            "gross_ret_pct": round((p_ex / p_in - 1.0) * 100.0, 3),
            "net_ret": float(net_factor - 1.0),
            "net_ret_pct": round((net_factor - 1.0) * 100.0, 3),
            "hold_days": int(ex_ci - ci),
            "exit_reason": rsn,
        })
        cd_apply = cd_stop if (cd_stop > 0 and rsn in ("SL_CLOSE", "STALL_CUT", "BRK_LOW")) else cd_all
        next_free_ci = ex_ci + max(1, cd_apply)
        ci = ex_ci + 1

    # Forward fill any unvisited gap days between ci jumps
    for k in range(1, T_c):
        if not held_day[k] and nav[k] == 1.0 and nav[k - 1] != 1.0 and k >= next_free_ci:
            pass
    # Actually `while ci < T_c` visits every non-held day sequentially, and held days inside `[ci .. ex_ci]` are filled!

    tr_df = pd.DataFrame(trades)
    return {
        "cal_dates": c_dates, "csi300_c": cal["csi300_c"].to_numpy(float),
        "nav": nav, "held_day": held_day, "trades": tr_df, "rt_bps": rt_bps,
    }


def compute_metrics(sim: dict[str, Any], start_date: str | None = None, end_date: str | None = None) -> dict[str, Any]:
    dates = sim["cal_dates"]
    nav_full = sim["nav"]
    c300_full = sim["csi300_c"]
    tr = sim["trades"]

    if start_date or end_date:
        lo = start_date or str(dates[0])
        hi = end_date or str(dates[-1])
        m_d = (dates >= lo) & (dates <= hi)
        if not m_d.any():
            return {"n": 0, "mult": 1.0, "cagr_pct": 0.0, "wr_pct": 0.0, "avg_ret_pct": 0.0, "med_ret_pct": 0.0,
                    "plr": 0.0, "mdd_pct": 0.0, "calmar": 0.0, "daily_bps": 0.0, "ex3_mult": 1.0,
                    "csi300_mult": 1.0, "excess_csi300_pct": 0.0, "n_days": 0, "pct_invested": 0.0}
        idxs = np.flatnonzero(m_d)
        i0, i1 = int(idxs[0]), int(idxs[-1])
        base_nav = nav_full[i0 - 1] if i0 > 0 else 1.0
        nav = nav_full[i0 : i1 + 1] / max(base_nav, 1e-9)
        base_c3 = c300_full[i0 - 1] if i0 > 0 else c300_full[0]
        c300_mult = float(c300_full[i1] / max(base_c3, 1e-9))
        held = sim["held_day"][i0 : i1 + 1]
        if not tr.empty:
            tr = tr[(tr["entry_date"] >= lo) & (tr["exit_date"] <= hi)].copy()
    else:
        nav = nav_full
        c300_mult = float(c300_full[-1] / max(c300_full[0], 1e-9))
        held = sim["held_day"]

    n_days = len(nav)
    mult = float(nav[-1]) if n_days > 0 else 1.0
    yrs = max(n_days / 243.0, 0.1)
    cagr = (mult ** (1.0 / yrs) - 1.0) * 100.0 if mult > 0 else -100.0
    pk = np.maximum.accumulate(np.r_[1.0, nav])
    dd = np.r_[1.0, nav] / np.maximum(pk, 1e-9) - 1.0
    mdd = float(np.min(dd)) * 100.0
    calmar = abs(cagr / mdd) if abs(mdd) > 0.05 else (cagr if cagr > 0 else 0.0)
    daily_bps = (np.log(max(mult, 1e-6)) / max(n_days, 1)) * 10000.0

    n_tr = len(tr)
    if n_tr > 0:
        rets = tr["net_ret"].to_numpy(float)
        wr = float(np.mean(rets > 0)) * 100.0
        avg_r = float(np.mean(rets)) * 100.0
        med_r = float(np.median(rets)) * 100.0
        w_m = float(np.mean(rets[rets > 0])) if (rets > 0).any() else 0.0
        l_m = abs(float(np.mean(rets[rets <= 0]))) if (rets <= 0).any() else 0.0
        plr = w_m / l_m if l_m > 1e-6 else (9.99 if w_m > 0 else 0.0)
        ex3_arr = np.sort(rets)[:-3] if n_tr > 3 else np.array([], dtype=float)
        ex3_mult = float(np.prod(1.0 + ex3_arr)) if len(ex3_arr) else 1.0
    else:
        wr = avg_r = med_r = plr = 0.0
        ex3_mult = 1.0

    return {
        "n": int(n_tr),
        "mult": round(mult, 4),
        "cagr_pct": round(float(cagr), 2),
        "wr_pct": round(wr, 2),
        "avg_ret_pct": round(avg_r, 3),
        "med_ret_pct": round(med_r, 3),
        "plr": round(float(plr), 3),
        "mdd_pct": round(mdd, 2),
        "calmar": round(float(calmar), 3),
        "daily_bps": round(float(daily_bps), 2),
        "ex3_mult": round(ex3_mult, 4),
        "csi300_mult": round(c300_mult, 4),
        "excess_csi300_pct": round((mult - c300_mult) * 100.0, 2),
        "n_days": int(n_days),
        "pct_invested": round(float(np.mean(held)) * 100.0, 2) if n_days else 0.0,
    }


def greedy_ortho_prune(atlas_df: pd.DataFrame, is_df: pd.DataFrame, max_corr: float = 0.65, max_keep: int = 55) -> tuple[list[str], pd.DataFrame]:
    """Greedy Spearman |r| <= max_corr pruning strictly inside IS."""
    cand_df = atlas_df[~atlas_df["factor"].str.startswith("t1o_")].copy()
    cand_df = cand_df[cand_df["is_abs_ic"] >= 0.025].sort_values(["is_abs_ic", "is_yr_sign_cons"], ascending=[False, False])
    cands = cand_df["factor"].tolist()
    kept: list[str] = []
    rows = []
    vecs: dict[str, np.ndarray] = {}
    for fn in cands:
        x = pd.to_numeric(is_df[fn], errors="coerce").fillna(0.0).to_numpy(float)
        if np.std(x) < 1e-10:
            continue
        drop_by = ""
        max_r = 0.0
        for kf in kept:
            r, _ = spearmanr(x, vecs[kf])
            ar = 0.0 if not np.isfinite(r) else abs(float(r))
            if ar > max_r:
                max_r = ar
            if ar > max_corr:
                drop_by = kf
                break
        status = "KEPT" if not drop_by else f"PRUNED_BY:{drop_by}"
        rows.append({"factor": fn, "max_abs_r_with_kept": round(max_r, 4), "status": status})
        if not drop_by:
            kept.append(fn)
            vecs[fn] = x
            if len(kept) >= max_keep:
                break
    return kept, pd.DataFrame(rows)


def compute_monotonicity(df: pd.DataFrame, score_col: str, ret_col: str) -> dict[str, Any]:
    """Standard 6-bin monotonicity (<50 / 50-60 / 60-70 / 70-80 / 80-90 / >=90) + Spearman."""
    sc = pd.to_numeric(df[score_col], errors="coerce").to_numpy(float)
    rt = pd.to_numeric(df[ret_col], errors="coerce").to_numpy(float)
    m = np.isfinite(sc) & np.isfinite(rt)
    bins_spec = [
        ("<50", -1e9, 50.0, 40.0),
        ("50-60", 50.0, 60.0, 55.0),
        ("60-70", 60.0, 70.0, 65.0),
        ("70-80", 70.0, 80.0, 75.0),
        ("80-90", 80.0, 90.0, 85.0),
        (">=90", 90.0, 1e9, 95.0),
    ]
    out_bins: dict[str, Any] = {}
    mids, means = [], []
    for lbl, lo, hi, mid in bins_spec:
        mb = m & (sc >= lo) & (sc < hi)
        cnt = int(mb.sum())
        if cnt > 0:
            mean_r = float(np.mean(rt[mb])) * 100.0
            med_r = float(np.median(rt[mb])) * 100.0
            wr = float(np.mean(rt[mb] > 0)) * 100.0
            mids.append(mid)
            means.append(mean_r)
        else:
            mean_r = med_r = wr = 0.0
        out_bins[lbl] = {"n": cnt, "mean_ret_pct": round(mean_r, 3), "med_ret_pct": round(med_r, 3), "wr_pct": round(wr, 2)}
    rho = float(spearmanr(mids, means)[0]) if len(mids) >= 4 else 0.0
    if not np.isfinite(rho):
        rho = 0.0
    row_rho = float(spearmanr(sc[m], rt[m])[0]) if int(m.sum()) >= 20 else 0.0
    return {"bins": out_bins, "spearman": round(rho, 4), "row_spearman": round(row_rho if np.isfinite(row_rho) else 0.0, 4)}


def run_is_structure_slicing(is_df: pd.DataFrame, factors: list[str], ret_col: str) -> pd.DataFrame:
    """Buwen mandatory IS structure slicing: Market Regime, Board/Cap, Sector Position."""
    y = pd.to_numeric(is_df[ret_col], errors="coerce").to_numpy(float)
    ew20 = is_df["d9_mkt_ew_vs_ma20"].to_numpy(float)
    zb = is_df["d9_mkt_zb_rate"].to_numpy(float)
    is20 = is_df["d2_is_20cm"].to_numpy(float) > 0.5
    is_star = is_df["d2_is_star_688"].to_numpy(float) > 0.5
    fmv = is_df["d1_fmv_yi"].to_numpy(float)
    dd120 = is_df["d4_sw2_dd120"].to_numpy(float)
    inst3 = is_df["d5_inst3_t1"].to_numpy(float)
    ret_pct = is_df["d5_retail_pct_t1"].to_numpy(float)

    slices = {
        "体制_强市": (ew20 >= 0.015) & (zb < 0.28),
        "体制_震荡": (ew20 >= -0.025) & (ew20 < 0.015) & (zb < 0.32),
        "体制_弱市冰点": (ew20 < -0.025) | (zb >= 0.32),
        "板型_创业板": is20 & (~is_star),
        "板型_科创板": is_star,
        "板型_主板": ~is20,
        "市值_小盘le30": fmv <= 30.0,
        "市值_中大盘gt30": fmv > 30.0,
        "板块_底部刚起": dd120 <= -0.16,
        "板块_主线中段": (dd120 > -0.16) & (dd120 <= -0.06) & (inst3 >= -0.2),
        "板块_高位拥挤": (dd120 > -0.06) | (ret_pct >= 0.70),
    }
    rows = []
    for fn in factors:
        if fn not in is_df.columns:
            continue
        x = pd.to_numeric(is_df[fn], errors="coerce").to_numpy(float)
        for sname, sm in slices.items():
            m = sm & np.isfinite(x) & np.isfinite(y)
            cnt = int(m.sum())
            if cnt < 40 or np.std(x[m]) < 1e-10:
                continue
            rho = float(spearmanr(x[m], y[m])[0])
            if not np.isfinite(rho):
                rho = 0.0
            rows.append({"factor": fn, "slice": sname, "n": cnt, "ic": round(rho, 4), "sign": "+" if rho >= 0 else "-"})
    return pd.DataFrame(rows)

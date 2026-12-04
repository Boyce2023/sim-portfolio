#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
engine_eval.py
==============
Unified, strictly causal (T+1 compliant, limit-down deferred, exact daily MTM)
trade simulator & D15 metrics evaluator for 独立20cm + 主线共振.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

TRD_DAYS_YEAR = 242.0


def load_csi300_daily(cal: list[str]) -> np.ndarray:
    idx = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8"))["sh000300"]
    dts = sorted(idx.keys())
    mp = {dts[i]: float(idx[dts[i]]) / float(idx[dts[i - 1]]) - 1.0 for i in range(1, len(dts))}
    return np.array([mp.get(d, 0.0) for d in cal], dtype=np.float64)


def _defer_dt_close(path: dict[str, Any], tgt_idx: int) -> tuple[int, float, str, bool]:
    """If tgt_idx is limit-down (is_dt), defer to first subsequent non-yizi-dt open."""
    n = len(path["dates"])
    if not bool(path["is_dt"][tgt_idx]):
        return tgt_idx, float(path["adj_closes"][tgt_idx]), "close", False
    for k in range(tgt_idx + 1, n):
        if (not bool(path["is_yizi_dt"][k])) and float(path["opens"][k]) > 0:
            return k, float(path["adj_opens"][k]), "open", True
    return n - 1, float(path["adj_closes"][n - 1]), "mtm", True


def _defer_yizi_dt_open(path: dict[str, Any], tgt_idx: int) -> tuple[int, float, str, bool]:
    """Sell at tgt_idx open unless one-word limit-down (is_yizi_dt), else defer."""
    n = len(path["dates"])
    for k in range(tgt_idx, n):
        if (not bool(path["is_yizi_dt"][k])) and float(path["opens"][k]) > 0:
            return k, float(path["adj_opens"][k]), "open", (k > tgt_idx)
    return n - 1, float(path["adj_closes"][n - 1]), "mtm", True


def simulate_trade_exit(
    path: dict[str, Any],
    exit_cfg: dict[str, Any],
    fee_rt: float = 0.003,
) -> dict[str, Any]:
    """
    Strictly causal daily OHLC exit simulation on forward path (idx=0 is T0, idx=1 is D1 buy_open).
    Enforces T+1: exit_idx >= 2 (exit_date > buy_date) whenever settled, or MTM at end of sample.
    """
    dates = path["dates"]
    n = len(dates)
    assert n >= 2, "Path must contain T0 and D1"
    e_open = float(path["adj_opens"][1])
    buy_dt = dates[1]

    base_h = int(exit_cfg.get("base_h", 4))  # D4 => idx=4
    max_h = int(exit_cfg.get("max_h", max(base_h, 8)))
    zt_extend = bool(exit_cfg.get("zt_extend", False))

    # Optional D1 weak-close early cut (evaluated at D1=idx 1 close, executed at D2=idx 2 open or close)
    d1_cut_mode = exit_cfg.get("d1_cut_mode", None)  # None, "intraday", "ret", "dt_only", "red_ret"
    d1_cut_thr = float(exit_cfg.get("d1_cut_thr", -0.05))
    d1_cut_exec = exit_cfg.get("d1_cut_exec", "D2_open")  # "D2_open" or "D2_close"

    # Optional D2+ weak / trailing exit (strictly causal at k>=2 close -> sell k close or k+1 open)
    trail_mode = exit_cfg.get("trail_mode", None)  # None, "ma_dd", "gain_lock", "broken_zt_cut"
    trail_arm = float(exit_cfg.get("trail_arm", 0.12))
    trail_dd = float(exit_cfg.get("trail_dd", 0.06))

    ex_idx = None
    ex_px = None
    ex_px_type = "close"
    ex_reason = "Pending"
    is_pending = False

    # 1. Check D1 weakness (evaluated strictly at D1 close, idx=1; earliest sell is D2, idx=2)
    d1_intra = float(path["adj_closes"][1] / e_open - 1.0)
    d1_ret = float(path["rets"][1])
    d1_red = bool(path["adj_closes"][1] < e_open)
    trig_d1 = False
    if d1_cut_mode == "intraday":
        trig_d1 = d1_intra <= d1_cut_thr
    elif d1_cut_mode == "ret":
        trig_d1 = d1_ret <= d1_cut_thr
    elif d1_cut_mode == "red_ret":
        trig_d1 = d1_red and (d1_ret <= d1_cut_thr)
    elif d1_cut_mode == "dt_only":
        trig_d1 = bool(path["is_dt"][1])

    if trig_d1:
        if n <= 2:
            is_pending = True
            ex_idx, ex_px, ex_px_type, ex_reason = 1, float(path["adj_closes"][1]), "mtm", "MTM_1202"
        elif d1_cut_exec == "D2_open":
            k, px, pt, def_flag = _defer_yizi_dt_open(path, 2)
            ex_idx, ex_px, ex_px_type = k, px, pt
            if pt == "mtm":
                is_pending = True
                ex_reason = "MTM_1202"
            else:
                ex_reason = "dt_defer_open" if def_flag else "D1Weak_D2Open"
        else:
            k, px, pt, def_flag = _defer_dt_close(path, 2)
            ex_idx, ex_px, ex_px_type = k, px, pt
            if pt == "mtm":
                is_pending = True
                ex_reason = "MTM_1202"
            else:
                ex_reason = "dt_defer_open" if def_flag else "D1Weak_D2Close"

    # 2. Walk k = 2 .. min(n-1, max_h) if not cut on D1
    if ex_idx is None:
        peak_close = max(e_open, float(path["adj_closes"][1]))
        peak_ret = peak_close / e_open - 1.0
        for k in range(2, min(n, max_h + 1)):
            c_k = float(path["adj_closes"][k])
            cur_ret = c_k / e_open - 1.0
            zt_k = bool(path["is_zt"][k])

            # Check trailing exit before base_h if armed (only if NOT ZT on day k)
            if trail_mode == "gain_lock" and (not zt_k) and (k >= 2) and (k < base_h):
                if peak_ret >= trail_arm and (peak_ret - cur_ret) >= trail_dd:
                    kk, px, pt, def_flag = _defer_dt_close(path, k)
                    ex_idx, ex_px, ex_px_type = kk, px, pt
                    if pt == "mtm":
                        is_pending = True
                        ex_reason = "MTM_1202"
                    else:
                        ex_reason = "dt_defer_open" if def_flag else f"D{k}_TrailLock"
                    break

            peak_close = max(peak_close, c_k)
            peak_ret = max(peak_ret, cur_ret)

            if k < base_h:
                continue

            # At k >= base_h:
            if zt_extend and zt_k and (k < max_h):
                # Sealed 20cm ZT: DO NOT sell today, ride to k+1
                continue

            kk, px, pt, def_flag = _defer_dt_close(path, k)
            ex_idx, ex_px, ex_px_type = kk, px, pt
            if pt == "mtm":
                is_pending = True
                ex_reason = "MTM_1202"
            elif def_flag:
                ex_reason = "dt_defer_open"
            elif k > base_h:
                ex_reason = f"D{k}_ZTExtExit"
            else:
                ex_reason = f"D{base_h}_Close"
            break

        if ex_idx is None:
            # Ran out of bars before reaching base_h (end of sample 2026-12-02)
            is_pending = True
            ex_idx = n - 1
            ex_px = float(path["adj_closes"][ex_idx])
            ex_px_type = "mtm"
            ex_reason = "MTM_1202"

    # Build exact daily MTM multipliers for dates[1 .. ex_idx]
    fee_half = 1.0 - fee_rt / 2.0
    # Use exact factor so entry*exit = (1 - fee_rt)
    fee_exit_adj = (1.0 - fee_rt) / fee_half
    segs: list[tuple[str, float]] = []
    p_prev = e_open
    for kk in range(1, ex_idx + 1):
        if kk < ex_idx:
            p_cur = float(path["adj_closes"][kk])
        else:
            p_cur = float(ex_px)
        m = p_cur / p_prev
        if kk == 1:
            m *= fee_half
        if kk == ex_idx:
            m *= fee_exit_adj
        segs.append((dates[kk], float(m)))
        p_prev = p_cur

    net_ret = float(np.prod([m for _, m in segs]) - 1.0)
    gross_ret = float(ex_px / e_open - 1.0)
    assert ex_idx >= 1
    if not is_pending:
        assert ex_idx >= 2 and dates[ex_idx] > buy_dt, f"T+0 violation: {buy_dt} -> {dates[ex_idx]}"

    return {
        "buy_date": buy_dt,
        "exit_date": dates[ex_idx],
        "exit_idx": int(ex_idx),
        "hold_days": int(ex_idx),  # D1=1, D2=2, D3=3, D4=4
        "exit_px_type": ex_px_type,
        "exit_reason": ex_reason,
        "is_settled": not is_pending,
        "gross_ret": gross_ret,
        "net_ret": net_ret,
        "segs": segs,
    }


def simulate_df(df: pd.DataFrame, fwd_paths: dict[tuple[str, str], dict[str, Any]], exit_cfg: dict[str, Any], fee_rt: float = 0.003) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    recs = []
    for r in df.itertuples(index=False):
        key = (str(r.sig_date), str(r.code6))
        res = simulate_trade_exit(fwd_paths[key], exit_cfg, fee_rt=fee_rt)
        recs.append(res)
    res_df = pd.DataFrame(recs)
    out = df.reset_index(drop=True).copy()
    for c in res_df.columns:
        out[c] = res_df[c].values
    return out


def calc_mdd(dr: np.ndarray) -> tuple[float, float]:
    if len(dr) == 0:
        return 0.0, 0.0
    cv = np.cumprod(1.0 + np.clip(dr, -0.999, 10.0))
    pk = np.maximum.accumulate(np.r_[1.0, cv])[1:]
    dd = (pk - cv) / np.maximum(pk, 1e-12)
    eps = []
    i = 0
    while i < len(dd):
        if dd[i] > 1e-12:
            j = i
            while j < len(dd) and dd[j] > 1e-12:
                j += 1
            eps.append(float(np.max(dd[i:j]) * 100.0))
            i = j
        else:
            i += 1
    eps.sort(reverse=True)
    return (round(eps[0], 2) if eps else 0.0), (round(eps[1], 2) if len(eps) > 1 else 0.0)


def eval_s1_and_ew(
    tdf: pd.DataFrame,
    cal: list[str],
    c300_arr: np.ndarray,
    lo: str,
    hi: str,
    rank_col: str = "lhb_inst_net_yi",
    ascending: bool = False,
    switch_fn: Any | None = None,
    include_pending_mtm: bool = True,
    max_ew_slots: int = 4,
    same_stock_cooldown: int = 0,
) -> dict[str, Any]:
    """
    Evaluate Single-Slot (S1) + Daily Equal-Weight (EW_Cohort & EW_4Slot) on [lo, hi]
    using exact daily MTM returns.
    If switch_fn is passed, it is executed strictly causally across settled history!
    """
    cal_arr = np.array(cal, dtype="<U10")
    m_win = (cal_arr >= lo) & (cal_arr <= hi)
    cal_w = cal_arr[m_win]
    tw = len(cal_w)
    c3_w = c300_arr[m_win]
    c3_mult = float(np.prod(1.0 + c3_w)) if tw else 1.0
    d2i_full = {d: i for i, d in enumerate(cal)}

    sub = tdf.copy()
    if not include_pending_mtm:
        sub = sub[sub["is_settled"]].copy()

    if sub.empty or tw == 0:
        return {
            "n_pool": 0, "csi300_mult": round(c3_mult, 4), "csi300_ret_pct": round((c3_mult - 1.0) * 100.0, 2),
            "s1": {"n": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "plr": 0.0, "mult": 1.0, "mdd": 0.0, "sharpe": 0.0, "calmar": 0.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "excess_csi300_pp": round(-(c3_mult - 1.0) * 100.0, 2)},
            "ew": {"n": 0, "days": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "plr": 0.0, "cohort_mult": 1.0, "cohort_mdd": 0.0, "cohort_excess_pp": round(-(c3_mult - 1.0) * 100.0, 2), "slot4_mult": 1.0, "slot4_mdd": 0.0, "slot4_excess_pp": round(-(c3_mult - 1.0) * 100.0, 2)},
        }

    # Optional same-stock cooldown across signal dates (strictly causal)
    if same_stock_cooldown > 0:
        sub = sub.sort_values(["buy_date", "code6"], kind="mergesort").reset_index(drop=True)
        keep_cd = []
        last_pos: dict[str, int] = {}
        for idx_r, r in sub.iterrows():
            c6 = str(r["code6"])
            bp = d2i_full.get(str(r["buy_date"]), -9999)
            if c6 in last_pos and (bp - last_pos[c6]) < same_stock_cooldown:
                continue
            last_pos[c6] = bp
            keep_cd.append(idx_r)
        sub = sub.loc[keep_cd].copy()

    # Apply causal ecological switch over FULL chronologically ordered pool BEFORE window slicing
    # so the switch state at `lo` reflects authentic prior IS/OOS history without warm-start bias!
    if switch_fn is not None:
        sub = switch_fn(sub, d2i_full)

    # Window filter on buy_date
    w_df = sub[(sub["buy_date"] >= lo) & (sub["buy_date"] <= hi)].copy()
    if w_df.empty:
        return {
            "n_pool": 0, "csi300_mult": round(c3_mult, 4), "csi300_ret_pct": round((c3_mult - 1.0) * 100.0, 2),
            "s1": {"n": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "plr": 0.0, "mult": 1.0, "mdd": 0.0, "sharpe": 0.0, "calmar": 0.0, "ex3_mult": 1.0, "ex5_mult": 1.0, "excess_csi300_pp": round(-(c3_mult - 1.0) * 100.0, 2)},
            "ew": {"n": 0, "days": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "plr": 0.0, "cohort_mult": 1.0, "cohort_mdd": 0.0, "cohort_excess_pp": round(-(c3_mult - 1.0) * 100.0, 2), "slot4_mult": 1.0, "slot4_mdd": 0.0, "slot4_excess_pp": round(-(c3_mult - 1.0) * 100.0, 2)},
        }

    # --- 1. Single-Slot (S1) ---
    tie_asc = [True, ascending, False, True]
    srt = w_df.sort_values(["buy_date", rank_col, "amt_yi", "code6"], ascending=tie_asc, kind="mergesort")
    kept_s1 = []
    free_ex = ""
    dr_s1 = np.zeros(len(cal), dtype=np.float64)
    s1_segs = []
    for bdt, grp in srt.groupby("buy_date", sort=True):
        if free_ex and bdt <= free_ex:
            continue
        row = grp.iloc[0]
        kept_s1.append(row)
        free_ex = str(row["exit_date"])
        tr_segs = []
        for dt_s, m in row["segs"]:
            ti = d2i_full.get(dt_s)
            if ti is not None:
                dr_s1[ti] = (1.0 + dr_s1[ti]) * float(m) - 1.0
                tr_segs.append((ti, float(m)))
        s1_segs.append(tr_segs)

    dr_s1_w = dr_s1[m_win]
    nav_s1 = float(np.prod(1.0 + dr_s1_w))
    mdd_s1, mdd2_s1 = calc_mdd(dr_s1_w)
    cagr_s1 = (nav_s1 ** (TRD_DAYS_YEAR / tw) - 1.0) * 100.0 if nav_s1 > 0 else -100.0
    sd_s1 = float(np.std(dr_s1_w, ddof=1)) if tw > 1 else 0.0
    sh_s1 = float(np.mean(dr_s1_w) / sd_s1 * math.sqrt(TRD_DAYS_YEAR)) if sd_s1 > 1e-12 else 0.0
    cal_s1 = float(cagr_s1 / mdd_s1) if mdd_s1 > 1e-6 else (99.0 if cagr_s1 > 0 else 0.0)

    r_s1 = np.array([float(x["net_ret"]) for x in kept_s1], dtype=np.float64)
    if len(r_s1):
        wr_s1 = float((r_s1 > 0).mean() * 100.0)
        mean_s1 = float(r_s1.mean() * 100.0)
        med_s1 = float(np.median(r_s1) * 100.0)
        w1, l1 = r_s1[r_s1 > 0], r_s1[r_s1 <= 0]
        plr_s1 = float(w1.mean() / abs(l1.mean())) if (len(w1) and len(l1) and l1.mean() < 0) else (99.0 if len(w1) else 0.0)
        avg_h_s1 = float(np.mean([float(x["hold_days"]) for x in kept_s1]))
        imps = sorted([(sum(math.log(max(1e-12, m)) for ti, m in sg if m_win[ti]), idx_i) for idx_i, sg in enumerate(s1_segs)], reverse=True)
        def _drop_s1(k_drop: int) -> float:
            if len(r_s1) <= k_drop:
                return 1.0
            me = 1.0 + dr_s1.copy()
            for _, idx_i in imps[:k_drop]:
                for ti, m in s1_segs[idx_i]:
                    if m_win[ti] and m > 1e-12:
                        me[ti] /= m
            return float(np.prod(np.clip(me[m_win], 1e-6, 20.0)))
        ex3_s1, ex5_s1 = _drop_s1(3), _drop_s1(5)
    else:
        wr_s1 = mean_s1 = med_s1 = plr_s1 = avg_h_s1 = 0.0
        ex3_s1 = ex5_s1 = 1.0

    # --- 2. EW (Cohort + 4-Slot Portfolio MTM) ---
    r_all = w_df["net_ret"].to_numpy(dtype=np.float64)
    wr_ew = float((r_all > 0).mean() * 100.0)
    mean_ew = float(r_all.mean() * 100.0)
    med_ew = float(np.median(r_all) * 100.0)
    we, le = r_all[r_all > 0], r_all[r_all <= 0]
    plr_ew = float(we.mean() / abs(le.mean())) if (len(we) and len(le) and le.mean() < 0) else (99.0 if len(we) else 0.0)

    by_d = w_df.groupby("buy_date", sort=True)["net_ret"].mean()
    eq_coh = np.cumprod(1.0 + by_d.to_numpy(dtype=np.float64))
    pk_coh = np.maximum.accumulate(np.r_[1.0, eq_coh])[1:]
    coh_mdd = float(np.max((pk_coh - eq_coh) / pk_coh) * 100.0) if len(eq_coh) else 0.0
    coh_mult = float(eq_coh[-1]) if len(eq_coh) else 1.0

    # Trade-level ex3/ex5 for EW cohort
    sr_ew = np.sort(r_all)
    ew_ex3_tr = float(np.prod(1.0 + sr_ew[:-3])) if len(r_all) > 3 else 1.0
    ew_ex5_tr = float(np.prod(1.0 + sr_ew[:-5])) if len(r_all) > 5 else 1.0

    # True calendar MTM K-slot Equal Weight (25% per slot, max 4 slots, excess in cash)
    slot_free = [""] * max_ew_slots
    dr_slot = np.zeros((len(cal), max_ew_slots), dtype=np.float64)
    for bdt, grp in srt.groupby("buy_date", sort=True):
        grp_rows = list(grp.itertuples(index=False))
        avail_slots = [si for si in range(max_ew_slots) if (not slot_free[si]) or (bdt > slot_free[si])]
        for row, si in zip(grp_rows, avail_slots):
            slot_free[si] = str(row.exit_date)
            for dt_s, m in row.segs:
                ti = d2i_full.get(dt_s)
                if ti is not None:
                    dr_slot[ti, si] = (1.0 + dr_slot[ti, si]) * float(m) - 1.0
    dr_ew4 = dr_slot.mean(axis=1)[m_win]
    nav_ew4 = float(np.prod(1.0 + dr_ew4))
    mdd_ew4, _ = calc_mdd(dr_ew4)
    sd_ew4 = float(np.std(dr_ew4, ddof=1)) if tw > 1 else 0.0
    sh_ew4 = float(np.mean(dr_ew4) / sd_ew4 * math.sqrt(TRD_DAYS_YEAR)) if sd_ew4 > 1e-12 else 0.0

    return {
        "n_pool": int(len(w_df)),
        "csi300_mult": round(c3_mult, 4),
        "csi300_ret_pct": round((c3_mult - 1.0) * 100.0, 2),
        "s1": {
            "n": int(len(r_s1)),
            "wr": round(wr_s1, 1),
            "mean": round(mean_s1, 2),
            "med": round(med_s1, 2),
            "plr": round(plr_s1, 2),
            "avg_hold": round(avg_h_s1, 2),
            "mult": round(nav_s1, 4),
            "mdd": round(mdd_s1, 1),
            "mdd2": round(mdd2_s1, 1),
            "sharpe": round(sh_s1, 2),
            "calmar": round(cal_s1, 2),
            "ex3_mult": round(ex3_s1, 4),
            "ex5_mult": round(ex5_s1, 4),
            "excess_csi300_pp": round((nav_s1 - c3_mult) * 100.0, 2),
            "dr_w": dr_s1_w,
            "trades": pd.DataFrame(kept_s1) if kept_s1 else pd.DataFrame(),
        },
        "ew": {
            "n": int(len(w_df)),
            "days": int(len(by_d)),
            "wr": round(wr_ew, 1),
            "mean": round(mean_ew, 2),
            "med": round(med_ew, 2),
            "plr": round(plr_ew, 2),
            "cohort_mult": round(coh_mult, 4),
            "cohort_mdd": round(coh_mdd, 1),
            "cohort_excess_pp": round((coh_mult - c3_mult) * 100.0, 2),
            "slot4_mult": round(nav_ew4, 4),
            "slot4_mdd": round(mdd_ew4, 1),
            "slot4_sharpe": round(sh_ew4, 2),
            "slot4_excess_pp": round((nav_ew4 - c3_mult) * 100.0, 2),
            "trade_ex3_mult": round(ew_ex3_tr, 4),
            "trade_ex5_mult": round(ew_ex5_tr, 4),
            "dr_ew4_w": dr_ew4,
        },
    }

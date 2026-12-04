#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w10_audit_helpers.py — Shared audit helpers for Daily-EW, 12-anchors, trunc parity, & raw parquet verification."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from w10_common import (
    ANCHORS_12, A_DAILY_PQ, A_DELIST_PQ, CUTOFF_924_HI, CUTOFF_924_LO,
    IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    calc_fee_rates, compute_quantile_mono, slice_d15_metrics,
)
from w10_common_scorers import score_l4_scheme
from w10_sim_engine import build_w10_queue, run_w10_sim


def eval_daily_ew_slice(
    sc: np.ndarray, gap: np.ndarray, ds: np.ndarray, br: np.ndarray, hold_arr: np.ndarray,
    fwd_cols: dict[int, np.ndarray], mkt_maps: dict[int, dict[str, float]],
    c3_map: dict[str, float], thr: float, spec: dict[str, Any], mask: np.ndarray,
) -> dict[str, Any]:
    """Compute Daily-EW metrics using matched holding horizon per row & 10d baseline."""
    gm = np.zeros(len(sc), dtype=bool)
    b_gaps = spec.get("branch_gaps", {})
    for b in np.unique(br):
        lo_g, hi_g = b_gaps.get(str(b), (spec.get("min_gap", -2.0), spec.get("max_gap", 4.5)))
        m_b = br == b
        if lo_g is not None:
            m_b &= gap >= lo_g
        if hi_g is not None:
            m_b &= gap <= hi_g
        gm |= m_b

    ok = mask & (sc >= thr) & gm
    # Horizon-matched forward outcome (5d, 8d, 10d, 15d, 20d)
    y_mat = np.full(len(sc), np.nan, dtype=np.float64)
    mk_h = np.full(len(sc), np.nan, dtype=np.float64)
    for h_val in (5, 8, 10, 15, 20):
        mh = ok & (hold_arr == h_val)
        if mh.any():
            y_mat[mh] = fwd_cols[h_val][mh]
            d_sub = ds[mh]
            mp = mkt_maps[h_val]
            mk_h[mh] = np.array([mp.get(str(d), np.nan) for d in d_sub], dtype=np.float64)

    ok_v = ok & np.isfinite(y_mat)
    if not ok_v.any():
        return {"n_sig": 0, "n_day": 0, "wr_pct": 0.0, "mean_pct": 0.0, "ex1_pct": 0.0, "alpha_mkt_pct": 0.0, "excess_c300_pct": 0.0}

    df_tmp = pd.DataFrame({"d": ds[ok_v], "y": y_mat[ok_v], "mk": mk_h[ok_v], "c3": [c3_map.get(str(d), np.nan) for d in ds[ok_v]]})
    g = df_tmp.groupby("d", sort=True).mean()
    arr = g["y"].to_numpy(float)
    ex1 = float(np.delete(arr, np.argmax(arr)).mean()) if len(arr) > 1 else float(arr.mean())
    alpha = float(np.nanmean(arr - g["mk"].to_numpy(float))) * 100.0
    exc3 = float(np.nanmean(arr - g["c3"].to_numpy(float))) * 100.0
    return {
        "n_sig": int(ok_v.sum()), "n_day": int(len(arr)),
        "wr_pct": round(float((y_mat[ok_v] > 0).mean() * 100.0), 2),
        "mean_pct": round(float(arr.mean() * 100.0), 2),
        "ex1_pct": round(ex1 * 100.0, 2),
        "alpha_mkt_pct": round(alpha, 2),
        "excess_c300_pct": round(exc3, 2),
    }


def branch_breakdown(tr: pd.DataFrame, lo: str, hi: str) -> dict[str, dict[str, Any]]:
    if tr.empty:
        return {}
    ed = tr["entry_date"].astype(str)
    sub = tr[(ed >= lo) & (ed <= hi)].copy()
    if sub.empty:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for br, g in sub.groupby("strat", sort=True):
        rets = g["ret"].to_numpy(float)
        out[str(br)] = {
            "n": int(len(g)), "wr_pct": round(float((rets > 0).mean() * 100.0), 1),
            "mean_pct": round(float(np.mean(rets) * 100.0), 2),
            "avg_hold": round(float(g["hold_days"].mean()), 1),
            "comp_mult": round(float(np.prod(1.0 + rets)), 3),
        }
    return out


def verify_raw_trades(tr: pd.DataFrame, rt_bps: float = 30.0) -> dict[str, Any]:
    """Verify every trade's entry/exit adj price, net return, and same-day 09:25 switch guard against raw parquets."""
    if tr.empty:
        return {"n_checked": 0, "max_px_diff": 0.0, "max_ret_diff": 0.0, "same_day_swaps": 0, "vol_violations": 0}
    c_buy, c_sell = calc_fee_rates(rt_bps)
    req_tk = set(tr["ticker"].astype(str).tolist())
    req_dt = set(tr["entry_date"].astype(str).tolist()) | set(tr["exit_date"].astype(str).tolist())
    raw_map: dict[tuple[str, str], tuple[float, float, float]] = {}
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        df_r = pd.read_parquet(pq_p, columns=["date", "ticker", "open", "close", "adj_close", "volume"])
        df_r["ds"] = pd.to_datetime(df_r["date"]).dt.strftime("%Y-%m-%d")
        df_r = df_r[df_r["ticker"].isin(req_tk) & df_r["ds"].isin(req_dt)]
        for r in df_r.itertuples(index=False):
            cl = float(r.close)
            ac = float(r.adj_close) if (np.isfinite(r.adj_close) and r.adj_close > 0) else cl
            ao_raw = float(r.open) * (ac / cl) if cl > 0 else np.nan
            raw_map[(str(r.ds), str(r.ticker))] = (ao_raw, ac, float(r.volume))

    max_px_d, max_ret_d, vol_v, same_sw = 0.0, 0.0, 0, 0
    prev_ex = -999
    for r in tr.itertuples(index=False):
        if int(r.ent_t) <= prev_ex:
            same_sw += 1
        prev_ex = int(r.ex_t)
        is_open_eod = str(r.exit_reason) == "HOLDING_OPEN_EOD"
        k_in = (str(r.entry_date), str(r.ticker))
        k_ex = (str(r.exit_date), str(r.ticker))
        if k_in in raw_map:
            ao_i, _, v_i = raw_map[k_in]
            max_px_d = max(max_px_d, abs(ao_i - float(r.entry_adj_px)))
            if v_i <= 0:
                vol_v += 1
        if k_ex in raw_map:
            ao_x, ac_x, v_x = raw_map[k_ex]
            px_x = ac_x if is_open_eod else ao_x
            max_px_d = max(max_px_d, abs(px_x - float(r.exit_adj_px)))
            if v_x <= 0:
                vol_v += 1
            if k_in in raw_map:
                ao_i = raw_map[k_in][0]
                raw_ret = (px_x * (1.0 - c_sell)) / (ao_i * (1.0 + c_buy)) - 1.0
                max_ret_d = max(max_ret_d, abs(raw_ret - float(r.ret)))
    return {
        "n_checked": int(len(tr)), "max_px_diff": round(max_px_d, 8),
        "max_ret_diff": round(max_ret_d, 8), "same_day_swaps": same_sw, "vol_violations": vol_v,
    }


def verify_trunc_parity(
    df_full: pd.DataFrame, feat_trunc: dict[str, Any], df_trunc: pd.DataFrame, px_trunc: dict[str, Any],
    full_trades_by_cid: dict[str, pd.DataFrame], specs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare <= 2024-12-31 trades on physically truncated pool vs full pool -> assert 0.00 drift."""
    out: dict[str, Any] = {}
    for cid in ("C0", "C2", "C5", "C6"):
        sp = specs[cid]
        sc, hd, br, rcnt = score_l4_scheme(feat_trunc, cid, sp)
        qd = build_w10_queue(
            df_trunc, px_trunc, sc, sp["thr"], hd, br,
            tie_arr=None if sp["use_code6_tie"] else feat_trunc["tie_ortho"],
            res_cnt_arr=rcnt, end_cutoff="2024-12-31", use_code6_tie=sp["use_code6_tie"],
        )
        rt = run_w10_sim(
            px_trunc, qd, IS_LO, "2024-12-31", 30.0, sp["thr"], sp["exit_cfg"], True,
            sp["min_gap"], sp["max_gap"], sp["branch_gaps"],
        )
        tr_t = rt["trades"]
        tr_t = tr_t[tr_t["exit_reason"] != "HOLDING_OPEN_EOD"] if not tr_t.empty else tr_t
        tr_f = full_trades_by_cid[cid]
        tr_f = tr_f[(tr_f["exit_date"].astype(str) <= "2024-12-31") & (tr_f["exit_reason"] != "HOLDING_OPEN_EOD")] if not tr_f.empty else tr_f
        same_n = len(tr_t) == len(tr_f)
        max_d = 0.0
        if same_n and len(tr_t) > 0:
            same_tk = bool((tr_t["code"].to_numpy() == tr_f["code"].to_numpy()).all())
            same_dt = bool((tr_t["entry_date"].to_numpy() == tr_f["entry_date"].to_numpy()).all())
            max_d = float(np.max(np.abs(tr_t["ret"].to_numpy(float) - tr_f["ret"].to_numpy(float))))
        else:
            same_tk, same_dt = False, False
        out[cid] = {"n_trunc": int(len(tr_t)), "n_full": int(len(tr_f)), "exact_match": bool(same_n and same_tk and same_dt and max_d < 1e-6), "max_ret_diff": round(max_d, 8)}
    return out

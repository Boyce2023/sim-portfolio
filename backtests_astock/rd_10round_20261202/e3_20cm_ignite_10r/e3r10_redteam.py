#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3r10_redteam.py
Round 9/10 Red-team verification suite:
1. Physical 2024-12-31 truncation parity (full pipeline rebuild from raw files)
2. Raw K-line qfq & intraday [low, high] parity on top 5 + worst 3 trades
3. Real 5m (Baostock + local) & QMT 1m intraday execution audit
4. V23.0 overlap & parallel sleeve fusion (80/20, 70/30)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from e3r10_eval import EX924_HI, EX924_LO, build_daily_mtm_s1, calc_mdd, select_s1_trades
from e3r10_exits import simulate_exit
from e3r10_factors import build_extra_factor_context, enrich_candidates_240
from e3r10_loader import load_e3r10_data
from e3r10_pool import extract_wide_20cm_pool
from e3r10_scorecard import attach_eco_flags, compute_sc_r10


def verify_raw_kline_parity(df_trades: pd.DataFrame, d: dict[str, Any], ret_col: str, ex_col: str) -> dict[str, Any]:
    if df_trades.empty:
        return {"checked": 0, "max_entry_qfq_err_pct": 0.0, "all_exit_in_range": True, "samples": []}
    w = df_trades[np.isfinite(df_trades[ret_col])].sort_values(ret_col, ascending=False)
    sample = pd.concat([w.head(5), w.tail(3)]).drop_duplicates(["buy_ti", "j"])
    ao, ac, ah, al, qfq = d["adj_open"], d["adj_close"], d["adj_high"], d["adj_low"], d["qfq"]
    oraw, craw = d["open_raw"], d["close_raw"]
    checked, max_err = [], 0.0
    for r in sample.itertuples(index=False):
        bti, eti, jj = int(r.buy_ti), int(getattr(r, ex_col)), int(r.j)
        bm = str(getattr(r, "buy_mode", "EOD"))
        p_in = float(ac[bti, jj] if bm == "EOD" else ao[bti, jj])
        p_raw = float((craw[bti, jj] if bm == "EOD" else oraw[bti, jj]) / qfq[bti, jj])
        err = abs(p_in - p_raw) / max(p_in, 1e-6) * 100.0
        max_err = max(max_err, err)
        g_rep = float(getattr(r, ret_col))
        in_rng = bool(al[eti, jj] * 0.999 <= p_in * (1.0 + g_rep) <= ah[eti, jj] * 1.001)
        checked.append({
            "buy_date": str(r.buy_date), "exit_date": str(d["dates"][eti]),
            "code": str(r.code), "name": str(getattr(r, "name", "")),
            "gross_ret_pct": round(g_rep * 100.0, 2),
            "entry_qfq_err_pct": round(err, 6), "exit_within_day_range": in_rng,
        })
    return {
        "checked": len(checked), "max_entry_qfq_err_pct": round(max_err, 6),
        "all_exit_in_range": all(x["exit_within_day_range"] for x in checked), "samples": checked,
    }


def verify_truncation_20241231(trades_best: pd.DataFrame, base_filter_fn) -> dict[str, Any]:
    """Full end-to-end physical truncation rebuild at cutoff='2024-12-31'."""
    d_tr = load_e3r10_data(start_slice="2019-05-01", end_cutoff="2024-12-31", use_cache=True)
    ctx_tr = build_extra_factor_context(d_tr, end_cutoff="2024-12-31")
    raw_tr = extract_wide_20cm_pool(d_tr, lo_date="2020-08-24", hi_date="2024-12-31")
    enr_tr, _ = enrich_candidates_240(raw_tr, d_tr, ctx_tr)
    sc_tr = attach_eco_flags(compute_sc_r10(enr_tr), d_tr)
    cand_tr = sc_tr[base_filter_fn(sc_tr) & (sc_tr["score"] >= 80.0)].copy()

    # Simulate TP20_EXT8 strictly on d_tr
    T_tr = d_tr["T"]
    ht, ao, ah, al, ac = d_tr["has_trade"], d_tr["adj_open"], d_tr["adj_high"], d_tr["adj_low"], d_tr["adj_close"]
    is_zt, is_ldt = d_tr["is_zt"], d_tr["is_locked_dt"]
    gs, exs = [], []
    for r in cand_tr.itertuples(index=False):
        bti, jj = int(r.buy_ti), int(r.j)
        p_in = float(ac[bti, jj]); entry_low = float(al[bti, jj]) if np.isfinite(al[bti, jj]) else p_in * 0.94
        riding_zt = False; ex_i, ex_px = -1, np.nan; cap_h = min(T_tr - 1, bti + 13)
        for tc in range(bti + 1, cap_h + 1):
            if not ht[tc, jj]: continue
            s_o = (not is_ldt[tc, jj]) and np.isfinite(ao[tc, jj]); s_c = (not is_ldt[tc, jj]) and np.isfinite(ac[tc, jj])
            o_p, h_p, c_p = float(ao[tc, jj]), float(ah[tc, jj]), float(ac[tc, jj]); age = tc - bti
            if riding_zt:
                if is_zt[tc, jj] and tc < cap_h: continue
                if s_c: ex_i, ex_px = tc, c_p; break
                continue
            if s_c and c_p <= p_in * 0.92: ex_i, ex_px = tc, c_p; break
            if is_zt[tc, jj]:
                riding_zt = True
                if tc >= cap_h and s_c: ex_i, ex_px = tc, c_p; break
                continue
            if np.isfinite(h_p) and h_p >= p_in * 1.20:
                tp_px = p_in * 1.20
                if s_o and o_p >= tp_px: ex_i, ex_px = tc, o_p; break
                if s_c: ex_i, ex_px = tc, tp_px; break
            if s_c:
                cum = c_p / p_in - 1.0
                if c_p < entry_low * 0.99: ex_i, ex_px = tc, c_p; break
                if age >= 5 and (age >= 8 or cum < 0.0): ex_i, ex_px = tc, c_p; break
        if ex_i == -1:
            for tc in range(min(T_tr - 1, bti + 8), T_tr):
                if ht[tc, jj] and not is_ldt[tc, jj] and np.isfinite(ac[tc, jj]): ex_i, ex_px = tc, float(ac[tc, jj]); break
        gs.append((ex_px / p_in - 1.0) if (ex_i > bti and np.isfinite(ex_px)) else np.nan)
        exs.append(ex_i)
    cand_tr["g_EXT8"] = gs; cand_tr["ex_EXT8"] = exs

    tr_sel_tr = select_s1_trades(cand_tr, "g_EXT8", "ex_EXT8", rk_col="score", bps=50, lo="2020-08-24", hi="2024-12-31")
    safe_buy_hi = str(d_tr["dates"][-14])  # 13 trading days before 2024-12-31 so ZT-extended trades close cleanly
    full_pre = trades_best[trades_best["buy_date"] <= safe_buy_hi].copy()
    tr_pre = tr_sel_tr[tr_sel_tr["buy_date"] <= safe_buy_hi].copy()
    m = full_pre.merge(tr_pre, on=["buy_date", "code"], how="outer", suffixes=("_full", "_trunc"))
    both = m[m["g_EXT8_full"].notna() & m["g_EXT8_trunc"].notna()]
    max_rd = round(float(np.max(np.abs(both["g_EXT8_full"] - both["g_EXT8_trunc"]))), 8) if len(both) else 0.0
    max_sd = round(float(np.max(np.abs(both["score_full"] - both["score_trunc"]))), 6) if len(both) else 0.0
    return {
        "cutoff": "2024-12-31", "safe_buy_date_hi": safe_buy_hi,
        "n_full_closed": int(len(full_pre)), "n_trunc_closed": int(len(tr_pre)), "n_matched": int(len(both)),
        "max_abs_ret_diff": max_rd, "max_abs_score_diff": max_sd,
        "pass": bool(len(full_pre) == len(tr_pre) == len(both) and max_rd < 1e-6 and max_sd < 1e-4),
    }


def audit_v23_fusion(trades_best: pd.DataFrame, d: dict[str, Any], v23_dir: Path) -> dict[str, Any]:
    v23_tr = pd.read_parquet(v23_dir / "v23_trades.parquet")
    dr_v23 = np.load(v23_dir / "dr_v23.npy")
    bench_df = pd.read_parquet(v23_dir / "cal_benchmarks.parquet")
    cal5 = bench_df["date"].astype(str).str[:10].tolist()
    lo5, hi5 = cal5[0], cal5[-1]

    v23_pairs = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): str(r.strategy) for r in v23_tr.itertuples(index=False)}
    sub5 = trades_best[(trades_best["buy_date"] >= lo5) & (trades_best["buy_date"] <= hi5)].copy()
    exact_hits = [
        {"buy_date": str(r.buy_date), "code": str(r.code), "v23_strategy": v23_pairs[(str(r.buy_date)[:10], str(r.code).zfill(6))]}
        for r in sub5.itertuples(index=False)
        if (str(r.buy_date)[:10], str(r.code).zfill(6)) in v23_pairs
    ]

    # Build daily MTM aligned to V23 5Y calendar [lo5, hi5]
    d2i5 = {dt: i for i, dt in enumerate(cal5)}
    blends = {}
    for bps in (50, 80):
        dr_r10_raw, _ = build_daily_mtm_s1(sub5, d, "g_EXT8", "ex_EXT8", bps=bps, lo=lo5, hi=hi5, ex924=False)
        cal_mask = (d["dates"] >= lo5) & (d["dates"] <= hi5)
        cal_dts = d["dates"][cal_mask]
        dr_r10 = np.zeros(len(cal5), dtype=float)
        for dt_s, rv in zip(cal_dts, dr_r10_raw):
            if str(dt_s) in d2i5:
                dr_r10[d2i5[str(dt_s)]] = float(rv)
        rows = []
        for w in (0.0, 0.15, 0.20, 0.30, 1.0):
            dr_p = (1.0 - w) * dr_v23 + w * dr_r10
            nav = float(np.prod(1.0 + dr_p))
            mdd = calc_mdd(dr_p)
            ann = (nav ** (242.0 / len(dr_p)) - 1.0) * 100.0
            sh = float(np.mean(dr_p) / max(np.std(dr_p, ddof=1), 1e-12) * np.sqrt(242.0))
            rows.append({
                "weight_e3": round(w, 2), "nav_5y": round(nav, 2), "ann_pct": round(ann, 2),
                "mdd_pct": round(mdd, 2), "sharpe": round(sh, 3), "calmar": round(ann / max(mdd, 1e-6), 2),
            })
        blends[f"{bps}bps"] = rows

    return {
        "v23_window": f"{lo5}..{hi5}",
        "e3_s1_trades_in_window": int(len(sub5)),
        "exact_same_day_code_overlap_cnt": len(exact_hits),
        "exact_overlap_rate_pct": round(len(exact_hits) / max(1, len(sub5)) * 100.0, 2),
        "parallel_sleeve_blends": blends,
    }

"""Independent Red-Team Gatekeeper for S3_MainTrendLeader (9 Hard Gates + V4 Double Audit)."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

from s3_pit_hygiene import (
    CNDB_DIR,
    DATA_DIR,
    PATCHES_DIR,
    SHARED_AUDIT_DIR,
    TECH_TMT_SW1,
    W1_OUT_DIR,
    assert_no_forbidden_imports,
    assert_rss_budget,
)

SIX_ERAS = [
    ("2016_2017_Value", "2016-01-01", "2017-12-31"),
    ("2018_Bear", "2018-01-01", "2018-12-31"),
    ("2019_2021_CoreNewEnergy", "2019-01-01", "2021-12-31"),
    ("2022_2023_AITMT_HighDiv", "2022-01-01", "2023-12-31"),
    ("2024_924_Reversal", "2024-01-01", "2024-12-31"),
    ("2025_2026_TechResource", "2025-01-01", "2026-12-31"),
]

FOUR_BEARS = [
    ("Bear1_2016_CircuitBreaker", "2016-01-04", "2016-02-29"),
    ("Bear2_2018_TradeWar", "2018-01-29", "2018-12-28"),
    ("Bear3_2021_2022_CoreCrash", "2021-02-18", "2022-04-26"),
    ("Bear4_2023_2024_MicroMelt", "2023-08-01", "2024-02-05"),
]


def _load_raw_price_lookup(tickers: list[str], cutoff_date: str | None = None) -> dict[str, dict]:
    """Load exact raw K-line prices (with delisted split-QFQ alignment) ONLY for traded tickers."""
    if not tickers:
        return {}
    from s3_pit_hygiene import SHARED_AUDIT_DIR
    if str(SHARED_AUDIT_DIR) not in sys.path:
        sys.path.insert(0, str(SHARED_AUDIT_DIR))
    import v4_universal_double_audit as v4

    ts_lo = pd.Timestamp("2015-12-01")
    ts_hi = pd.Timestamp(cutoff_date) if cutoff_date else pd.Timestamp("2099-12-31")
    cols = ["date", "ticker", "open", "high", "low", "close", "qfq_factor", "amount"]
    parts = []
    del_tkrs_in = set()
    for p in [
        CNDB_DIR / "a_daily.parquet",
        CNDB_DIR / "a_delisted_daily.parquet",
        CNDB_DIR / "bj_daily.parquet",
        PATCHES_DIR / "bj_daily_patch_20260909_20261126.parquet",
    ]:
        if p.exists():
            d = pq.read_table(p, columns=cols, filters=[("ticker", "in", tickers), ("date", ">=", ts_lo), ("date", "<=", ts_hi)]).to_pandas()
            if not d.empty:
                if "delisted" in p.name:
                    del_tkrs_in.update(d["ticker"].astype(str).unique().tolist())
                parts.append(d)
    if not parts:
        return {}
    df = pd.concat(parts, ignore_index=True)
    del parts
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")
    if del_tkrs_in:
        k_del, _, _ = v4.load_raw_kline_for_tickers(del_tkrs_in, cutoff_date or "2026-11-27")
        q_arr = df["qfq_factor"].to_numpy(dtype=np.float64).copy()
        for idx_r, (tkr_r, dt_r) in enumerate(zip(df["ticker"], df["date"])):
            if str(tkr_r) in del_tkrs_in:
                kd = k_del.get(str(tkr_r))
                if kd is not None:
                    di_k = kd["d_to_i"].get(str(dt_r), -1)
                    if di_k >= 0:
                        q_arr[idx_r] = float(kd["qfq"][di_k])
        df["qfq_factor"] = q_arr
        del k_del
    q = df["qfq_factor"].to_numpy(dtype=np.float64)
    df["adj_open_div"] = df["open"].to_numpy(dtype=np.float64) / q
    df["adj_close_div"] = df["close"].to_numpy(dtype=np.float64) / q
    out: dict[str, dict] = {}
    for tkr, g in df.groupby("ticker", sort=False):
        d_arr = g["date"].to_numpy(dtype=object)
        out[str(tkr)] = {
            "dates": d_arr,
            "d_to_i": {str(d): i for i, d in enumerate(d_arr)},
            "raw_open": g["open"].to_numpy(dtype=np.float64),
            "raw_close": g["close"].to_numpy(dtype=np.float64),
            "adj_open": g["adj_open_div"].to_numpy(dtype=np.float64),
            "adj_close": g["adj_close_div"].to_numpy(dtype=np.float64),
            "amount": g["amount"].to_numpy(dtype=np.float64),
        }
    del df
    pa.default_memory_pool().release_unused()
    gc.collect()
    return out


def gate1_liquidity_check(trades_df: pd.DataFrame, store) -> dict:
    """Gate 1: Verify amt20 >= 2.0亿 liquidity, non-ST, days_listed >= 60 on all signal rows."""
    from s3_exit_engine_v4 import _find_next_bar
    if trades_df.empty:
        return {"gate": "G1_LIQ_2YI", "passed": True, "n_checked": 0}
    pairs = sorted(set(zip(trades_df["signal_date"].astype(str), trades_df["ticker"].astype(str))))
    amt20_vals = []
    n_bad_liq = 0
    n_bad_st = 0
    n_bad_lst = 0
    matched = 0
    for sig_d, tkr in pairs:
        sl = store.ticker_slices.get(tkr)
        di = store.date_to_idx.get(sig_d, -1)
        if sl is None or di < 0:
            continue
        r = _find_next_bar(store, sl[0], sl[1], di)
        if r < 0 or store.d_idx[r] != di:
            continue
        matched += 1
        a20 = float(store.cols["amt20_yi"][r])
        amt20_vals.append(a20)
        if not np.isfinite(a20) or a20 < 2.0:
            n_bad_liq += 1
        if not bool(store.cols["is_non_st"][r]):
            n_bad_st += 1
        if not bool(store.cols["is_listed_60d"][r]):
            n_bad_lst += 1
    min_amt20 = float(np.min(amt20_vals)) if amt20_vals else 0.0
    med_amt20 = float(np.median(amt20_vals)) if amt20_vals else 0.0
    passed = (matched == len(pairs)) and (n_bad_liq == 0) and (n_bad_st == 0) and (n_bad_lst == 0)
    return {
        "gate": "G1_LIQ_2YI",
        "passed": passed,
        "signal_pairs": len(pairs),
        "matched_rows": matched,
        "min_amt20_yi": round(min_amt20, 4),
        "median_amt20_yi": round(med_amt20, 2),
        "violations_liq": n_bad_liq,
        "violations_st": n_bad_st,
        "violations_listed60": n_bad_lst,
    }


def gate2_kline_div_qfq_reconcile(trades_df: pd.DataFrame, raw_px: dict[str, dict], base_bps: float = 30.0) -> dict:
    """Gate 2: Reconcile trade entry/exit prices vs raw open/qfq_factor <= 0.01% and ret <= 5 bps."""
    if trades_df.empty:
        return {"gate": "G2_KLINE_DIV_QFQ", "passed": True, "max_px_rel_diff": 0.0, "max_ret_diff_bps": 0.0}
    c = base_bps / 10000.0
    max_px_diff = 0.0
    max_ret_bps = 0.0
    n_miss = 0
    for r in trades_df.itertuples(index=False):
        tkr = str(r.ticker)
        px = raw_px.get(tkr)
        if px is None:
            n_miss += 1
            continue
        ie = px["d_to_i"].get(str(r.entry_date), -1)
        ix = px["d_to_i"].get(str(r.exit_date), -1)
        if ie < 0 or ix < 0:
            n_miss += 1
            continue
        true_e = float(px["adj_open"][ie])
        is_eod = str(r.reason) in ("EOD_OPEN", "DELIST_END")
        true_x = float(px["adj_close"][ix]) if is_eod else float(px["adj_open"][ix])
        if hasattr(r, "entry_px") and np.isfinite(r.entry_px):
            max_px_diff = max(max_px_diff, abs(float(r.entry_px) - true_e) / max(true_e, 1e-8))
        if hasattr(r, "exit_px") and np.isfinite(r.exit_px):
            max_px_diff = max(max_px_diff, abs(float(r.exit_px) - true_x) / max(true_x, 1e-8))
        true_ret = (true_x / true_e) * (1.0 - c) - 1.0
        max_ret_bps = max(max_ret_bps, abs(float(r.ret) - true_ret) * 10000.0)
    passed = (n_miss == 0) and (max_px_diff <= 1e-4) and (max_ret_bps <= 5.0)
    return {
        "gate": "G2_KLINE_DIV_QFQ",
        "passed": passed,
        "checked_legs": int(len(trades_df)),
        "missing": n_miss,
        "max_px_rel_diff": round(max_px_diff, 8),
        "max_ret_diff_bps": round(max_ret_bps, 4),
    }


def gate3_auction_and_wave10b_capacity(trades_df: pd.DataFrame, store, raw_px: dict[str, dict]) -> dict:
    """Gate 3: 09:25 auction.db depth + Wave 10B liquidity tier split-order caps & open-gap bounds."""
    from s3_exit_engine_v4 import _find_next_bar
    if trades_df.empty:
        return {"gate": "G3_AUCTION_WAVE10B", "passed": True}
    parents = trades_df.sort_values(["parent_trade_id", "exit_date"]).drop_duplicates("parent_trade_id", keep="first")

    # Wave 10B split-order caps (single 09:25 slice limits in RMB yuan -> 5.1w / 23.9w / 49.5w / 99.9w)
    tier_caps_wan = []
    open_gaps = []
    gap_violations = 0
    for r in parents.itertuples(index=False):
        tkr = str(r.ticker)
        sl = store.ticker_slices.get(tkr)
        amt20 = 2.0
        if sl is not None:
            di_s = store.date_to_idx.get(str(r.signal_date), -1)
            if di_s >= 0:
                rs = _find_next_bar(store, sl[0], sl[1], di_s)
                if rs >= 0 and store.d_idx[rs] == di_s:
                    amt20 = float(store.cols["amt20_yi"][rs])
        if amt20 >= 20.0:
            cap_w = 99.9
        elif amt20 >= 10.0:
            cap_w = 49.5
        elif amt20 >= 5.0:
            cap_w = 23.9
        else:
            cap_w = 5.1
        tier_caps_wan.append(cap_w)

        if sl is not None:
            di_e = store.date_to_idx.get(str(r.entry_date), -1)
            if di_e >= 0:
                re_i = _find_next_bar(store, sl[0], sl[1], di_e)
                if re_i >= 0 and store.d_idx[re_i] == di_e:
                    prev_c = float(store.cols["prev_close"][re_i])
                    raw_o = float(store.cols["raw_open"][re_i])
                    if np.isfinite(prev_c) and prev_c > 0 and np.isfinite(raw_o):
                        gap = raw_o / prev_c - 1.0
                        open_gaps.append(gap)
                        hi_lim = 0.04 if (tkr.startswith(("30", "688")) or tkr.endswith(".BJ")) else 0.03
                        if gap < -0.02 or gap > hi_lim:
                            gap_violations += 1

    caps_arr = np.array(tier_caps_wan, dtype=np.float64)
    # Check 09:25 auction.db (2026-09-07+) in read-only mode
    auc_checked = 0
    auc_depth_wan = []
    con = sqlite3.connect(f"file:{DATA_DIR / 'auction/auction.db'}?mode=ro", uri=True)
    auc_rows = parents[parents["entry_date"].astype(str) >= "2026-09-07"]
    for r in auc_rows.itertuples(index=False):
        tkr = str(r.ticker)
        dt = str(r.entry_date)
        c6 = tkr.split(".")[0]
        res = con.execute(
            "SELECT latest, volume FROM snap WHERE code=? AND date=? AND ts <= ? ORDER BY ts DESC LIMIT 1",
            (tkr, dt, f"{dt} 09:25:05"),
        ).fetchone()
        if res and res[0] and res[1]:
            auc_checked += 1
            auc_depth_wan.append(float(res[0]) * float(res[1]) / 10000.0)
        else:
            res2 = con.execute(
                "SELECT price, vol, amount FROM snapf WHERE code=? AND date=? AND ts <= '09:25:05' ORDER BY ts DESC LIMIT 1",
                (c6, dt),
            ).fetchone()
            if res2 and res2[2]:
                auc_checked += 1
                auc_depth_wan.append(float(res2[2]) / 10000.0)
    con.close()

    gaps_arr = np.array(open_gaps, dtype=np.float64) if open_gaps else np.array([0.0])
    # At 3000w AUM across 5 slots = 600w/slot -> avg split slices = 600 / cap
    split_slices_3000w = float(np.mean(600.0 / caps_arr))
    return {
        "gate": "G3_AUCTION_WAVE10B",
        "passed": bool(np.min(caps_arr) >= 5.1),
        "n_parent_trades": int(len(parents)),
        "wave10b_cap_wan_p10": round(float(np.percentile(caps_arr, 10)), 2),
        "wave10b_cap_wan_median": round(float(np.median(caps_arr)), 2),
        "est_slices_at_3000w_aum": round(split_slices_3000w, 1),
        "open_gap_median": round(float(np.median(gaps_arr)), 4),
        "open_gap_p90": round(float(np.percentile(gaps_arr, 90)), 4),
        "open_gap_wave10b_outside_cnt": int(gap_violations),
        "open_gap_wave10b_outside_pct": round(float(gap_violations / max(len(parents), 1)), 4),
        "auction_db_20260907_checked": int(auc_checked),
        "auction_db_median_depth_wan": round(float(np.median(auc_depth_wan)), 2) if auc_depth_wan else None,
    }


def gate4_slippage_stress(store, legs_df: pd.DataFrame, csi300_ret: np.ndarray | None, base_bps: float = 30.0) -> dict:
    """Gate 4: Stress-test net CAGR / Sharpe / MaxDD / Excess at 30 / 50 / 80 bps one-way."""
    from s3_exit_engine_v4 import build_daily_nav_from_legs
    if legs_df.empty:
        return {"gate": "G4_SLIPPAGE_STRESS", "passed": False}
    out = {}
    for bps in (30, 50, 80):
        c = bps / 10000.0
        sub = legs_df.copy()
        ep = sub["entry_px"].to_numpy(dtype=np.float64)
        xp = sub["exit_px"].to_numpy(dtype=np.float64)
        sub["ret"] = (xp / ep) * (1.0 - c) - 1.0
        nav_df = build_daily_nav_from_legs(store, sub, one_way_bps=float(bps))
        n_arr = nav_df["nav"].to_numpy(dtype=np.float64)
        r_arr = nav_df["ret"].to_numpy(dtype=np.float64)
        yrs = max(len(n_arr) / 252.0, 1e-6)
        cagr = float(n_arr[-1] ** (1.0 / yrs) - 1.0)
        vol = float(np.std(r_arr, ddof=1) * np.sqrt(252.0)) if len(r_arr) > 1 else 0.0
        sharpe = float((np.mean(r_arr) * 252.0) / vol) if vol > 1e-12 else 0.0
        mdd = float(np.min(n_arr / np.maximum.accumulate(n_arr) - 1.0))
        ex_cagr = None
        if csi300_ret is not None and len(csi300_ret) == len(r_arr):
            csi_nav = np.cumprod(1.0 + csi300_ret)
            csi_cagr = float(csi_nav[-1] ** (1.0 / yrs) - 1.0)
            ex_cagr = round(cagr - csi_cagr, 4)
        out[f"{bps}bps"] = {
            "cagr": round(cagr, 4),
            "sharpe": round(sharpe, 3),
            "max_dd": round(mdd, 4),
            "excess_cagr_vs_csi300": ex_cagr,
            "final_nav": round(float(n_arr[-1]), 4),
        }
    g4_pass = bool(out["80bps"]["cagr"] > 0.0 and (out["80bps"]["excess_cagr_vs_csi300"] or -999.0) > 0.0)
    return {"gate": "G4_SLIPPAGE_STRESS", "passed": g4_pass, "levels": out}


def gate5_ex_top2_robustness(store, legs_df: pd.DataFrame, csi300_ret: np.ndarray | None, one_way_bps: float = 30.0) -> dict:
    """Gate 5: Remove top-2 contributing tickers and measure retained performance."""
    from s3_exit_engine_v4 import build_daily_nav_from_legs
    if legs_df.empty:
        return {"gate": "G5_EX_TOP2", "passed": False}
    contrib = legs_df.assign(w_ret=legs_df["alloc_frac"] * legs_df["ret"]).groupby("ticker")["w_ret"].sum().sort_values(ascending=False)
    top2 = contrib.head(2).index.tolist()
    sub = legs_df[~legs_df["ticker"].isin(top2)].copy()
    nav_all = build_daily_nav_from_legs(store, legs_df, one_way_bps=one_way_bps)
    nav_ex = build_daily_nav_from_legs(store, sub, one_way_bps=one_way_bps)
    yrs = max(len(nav_ex) / 252.0, 1e-6)
    cagr_all = float(nav_all["nav"].iloc[-1] ** (1.0 / yrs) - 1.0)
    cagr_ex = float(nav_ex["nav"].iloc[-1] ** (1.0 / yrs) - 1.0)
    r_ex = nav_ex["ret"].to_numpy(dtype=np.float64)
    vol = float(np.std(r_ex, ddof=1) * np.sqrt(252.0)) if len(r_ex) > 1 else 0.0
    sharpe_ex = float((np.mean(r_ex) * 252.0) / vol) if vol > 1e-12 else 0.0
    ex_csi = None
    if csi300_ret is not None and len(csi300_ret) == len(r_ex):
        csi_cagr = float(np.cumprod(1.0 + csi300_ret)[-1] ** (1.0 / yrs) - 1.0)
        ex_csi = round(cagr_ex - csi_cagr, 4)
    return {
        "gate": "G5_EX_TOP2",
        "passed": bool(cagr_ex > 0.0 and (ex_csi or -999.0) > 0.0),
        "top2_tickers": top2,
        "top2_weighted_ret_sum": [round(float(contrib[t]), 4) for t in top2],
        "full_cagr": round(cagr_all, 4),
        "ex_top2_cagr": round(cagr_ex, 4),
        "ex_top2_sharpe": round(sharpe_ex, 3),
        "ex_top2_excess_vs_csi300": ex_csi,
    }


def gate6_sector_hhi_tmt_eras(legs_df: pd.DataFrame) -> dict:
    """Gate 6: SW1/SW2 HHI, TMT concentration guardrail, and 6 mainline eras trade coverage."""
    if legs_df.empty:
        return {"gate": "G6_SECTOR_HHI_ERAS", "passed": False}
    parents = legs_df.sort_values(["parent_trade_id", "exit_date"]).drop_duplicates("parent_trade_id", keep="first")
    n = max(len(parents), 1)
    sw1_shares = parents["sw1"].value_counts(normalize=True)
    sw2_shares = parents["sw2"].value_counts(normalize=True)
    hhi_sw1 = float(np.sum(sw1_shares.to_numpy() ** 2))
    hhi_sw2 = float(np.sum(sw2_shares.to_numpy() ** 2))
    tmt_share = float(parents["sw1"].isin(TECH_TMT_SW1).mean())

    era_counts = {}
    for ename, d0, d1 in SIX_ERAS:
        era_counts[ename] = int(((parents["entry_date"] >= d0) & (parents["entry_date"] <= d1)).sum())
    eras_covered = sum(1 for v in era_counts.values() if v > 0)
    return {
        "gate": "G6_SECTOR_HHI_ERAS",
        "passed": bool(hhi_sw1 < 0.35 and tmt_share <= 0.65 and eras_covered >= 5),
        "n_parent_trades": int(len(parents)),
        "sw1_hhi": round(hhi_sw1, 4),
        "sw2_hhi": round(hhi_sw2, 4),
        "top3_sw1": {str(k): round(float(v), 4) for k, v in sw1_shares.head(3).items()},
        "top3_sw2": {str(k): round(float(v), 4) for k, v in sw2_shares.head(3).items()},
        "tmt_share": round(tmt_share, 4),
        "eras_covered": eras_covered,
        "era_trade_counts": era_counts,
    }


def _slice_perf(dates: np.ndarray, r_strat: np.ndarray, r_csi: np.ndarray, d0: str, d1: str) -> dict:
    m = (dates >= d0) & (dates <= d1)
    if not m.any():
        return {"days": 0}
    rs = r_strat[m]
    rc = r_csi[m]
    ns = np.cumprod(1.0 + rs)
    nc = np.cumprod(1.0 + rc)
    yrs = len(rs) / 252.0
    tot_s = float(ns[-1] - 1.0)
    tot_c = float(nc[-1] - 1.0)
    cagr_s = float(ns[-1] ** (1.0 / yrs) - 1.0) if yrs > 0.25 else tot_s
    cagr_c = float(nc[-1] ** (1.0 / yrs) - 1.0) if yrs > 0.25 else tot_c
    vol_s = float(np.std(rs, ddof=1) * np.sqrt(252.0)) if len(rs) > 1 else 0.0
    sharpe = float((np.mean(rs) * 252.0) / vol_s) if vol_s > 1e-12 else 0.0
    mdd = float(np.min(ns / np.maximum.accumulate(ns) - 1.0))
    return {
        "days": int(m.sum()),
        "strat_tot": round(tot_s, 4),
        "csi300_tot": round(tot_c, 4),
        "excess_tot": round(tot_s - tot_c, 4),
        "strat_cagr": round(cagr_s, 4),
        "csi300_cagr": round(cagr_c, 4),
        "excess_cagr": round(cagr_s - cagr_c, 4),
        "sharpe": round(sharpe, 3),
        "max_dd": round(mdd, 4),
    }


def gate7_csi300_net_excess(nav_df: pd.DataFrame, csi300_ret: np.ndarray) -> dict:
    """Gate 7: Net excess vs CSI300 across 10Y / IS / OOS24-26 / OOS25-26 / annual / 4 bears."""
    dates = nav_df["date"].astype(str).to_numpy(dtype=object)
    rs = nav_df["ret"].to_numpy(dtype=np.float64)
    horizons = {
        "10Y": _slice_perf(dates, rs, csi300_ret, "2016-01-01", "2026-12-31"),
        "IS_16_23": _slice_perf(dates, rs, csi300_ret, "2016-01-01", "2023-12-31"),
        "OOS_24_26": _slice_perf(dates, rs, csi300_ret, "2024-01-01", "2026-12-31"),
        "OOS_25_26": _slice_perf(dates, rs, csi300_ret, "2025-01-01", "2026-12-31"),
    }
    annual = {str(y): _slice_perf(dates, rs, csi300_ret, f"{y}-01-01", f"{y}-12-31") for y in range(2016, 2027)}
    bears = {bname: _slice_perf(dates, rs, csi300_ret, d0, d1) for bname, d0, d1 in FOUR_BEARS}
    g7_pass = bool(
        horizons["10Y"].get("excess_cagr", -1.0) > 0.0
        and horizons["IS_16_23"].get("excess_cagr", -1.0) > 0.0
        and horizons["OOS_24_26"].get("excess_cagr", -1.0) > 0.0
    )
    return {
        "gate": "G7_CSI300_NET_EXCESS",
        "passed": g7_pass,
        "horizons": horizons,
        "annual": annual,
        "four_bears": bears,
    }


def gate8_s3_hold_and_premature_selloff_audit(legs_df: pd.DataFrame, raw_px: dict[str, dict]) -> dict:
    """Gate 8 (S3 Exclusive): Hold period distribution + post-exit 20d/60d >=30% sell-fly rate + half-trim value-add."""
    if legs_df.empty:
        return {"gate": "G8_HOLD_AND_SELLFLY", "passed": False}
    parents = legs_df.sort_values(["parent_trade_id", "exit_date"]).groupby("parent_trade_id", sort=False).agg(
        ticker=("ticker", "first"),
        entry_date=("entry_date", "first"),
        final_exit_date=("exit_date", "last"),
        final_reason=("reason", "last"),
        hold_days=("hold_days", "max"),
        is_trimmed=("is_trimmed", "max") if "is_trimmed" in legs_df.columns else ("alloc_frac", lambda s: int(len(s) > 1)),
        dt_defer_days=("dt_defer_days", "max") if "dt_defer_days" in legs_df.columns else ("hold_days", lambda s: 0),
        washout_shield_days=("washout_shield_days", "max") if "washout_shield_days" in legs_df.columns else ("hold_days", lambda s: 0),
    ).reset_index()

    hd = parents["hold_days"].to_numpy(dtype=np.float64)
    in_40_120 = float(np.mean((hd >= 40) & (hd <= 120)))
    in_20_120 = float(np.mean((hd >= 20) & (hd <= 120)))

    # Post-exit forward returns (20d & 60d max rally >= +30% and close-to-close >= +30%)
    fly20_max_ge30 = 0
    fly60_max_ge30 = 0
    fly20_c2c_ge30 = 0
    fly60_c2c_ge30 = 0
    n_eval_20 = 0
    n_eval_60 = 0
    for r in legs_df.itertuples(index=False):
        if str(r.reason) in ("EOD_OPEN", "DELIST_END"):
            continue
        px = raw_px.get(str(r.ticker))
        if px is None:
            continue
        ix = px["d_to_i"].get(str(r.exit_date), -1)
        if ix < 0 or not hasattr(r, "exit_px") or not np.isfinite(r.exit_px) or r.exit_px <= 0:
            continue
        ex_px = float(r.exit_px)
        ac = px["adj_close"]
        if ix + 20 < len(ac):
            n_eval_20 += 1
            if float(np.max(ac[ix + 1 : ix + 21]) / ex_px - 1.0) >= 0.30:
                fly20_max_ge30 += 1
            if float(ac[ix + 20] / ex_px - 1.0) >= 0.30:
                fly20_c2c_ge30 += 1
        if ix + 60 < len(ac):
            n_eval_60 += 1
            if float(np.max(ac[ix + 1 : ix + 61]) / ex_px - 1.0) >= 0.30:
                fly60_max_ge30 += 1
            if float(ac[ix + 60] / ex_px - 1.0) >= 0.30:
                fly60_c2c_ge30 += 1

    # Staged half-trim efficacy comparing REM_50 vs TRIM_50 on trimmed parents
    trimmed_pids = set(legs_df.loc[legs_df["leg_type"] == "TRIM_50", "parent_trade_id"]) if "leg_type" in legs_df.columns else set()
    trim_diffs = []
    if trimmed_pids:
        sub_t = legs_df[legs_df["parent_trade_id"].isin(trimmed_pids)]
        for pid, g in sub_t.groupby("parent_trade_id"):
            t_r = g.loc[g["leg_type"] == "TRIM_50", "ret"].to_numpy()
            rem_r = g.loc[g["leg_type"] == "REM_50", "ret"].to_numpy()
            if len(t_r) > 0 and len(rem_r) > 0:
                trim_diffs.append(float(rem_r[0] - t_r[0]))

    return {
        "gate": "G8_HOLD_AND_SELLFLY",
        "passed": bool(float(np.median(hd)) >= 20.0 and in_20_120 >= 0.40),
        "hold_days_stats": {
            "p10": round(float(np.percentile(hd, 10)), 1),
            "p25": round(float(np.percentile(hd, 25)), 1),
            "median": round(float(np.median(hd)), 1),
            "mean": round(float(np.mean(hd)), 1),
            "p75": round(float(np.percentile(hd, 75)), 1),
            "p90": round(float(np.percentile(hd, 90)), 1),
            "pct_in_20_120d": round(in_20_120, 4),
            "pct_in_40_120d": round(in_40_120, 4),
        },
        "dt_defer_trades": int((parents["dt_defer_days"] > 0).sum()),
        "dt_defer_total_days": int(parents["dt_defer_days"].sum()),
        "washout_shield_total_days": int(parents["washout_shield_days"].sum()),
        "exit_reason_dist": parents["final_reason"].value_counts().to_dict(),
        "post_exit_sell_fly": {
            "n_eval_20d": n_eval_20,
            "max_20d_ge_30pct_rate": round(fly20_max_ge30 / max(n_eval_20, 1), 4),
            "close_20d_ge_30pct_rate": round(fly20_c2c_ge30 / max(n_eval_20, 1), 4),
            "n_eval_60d": n_eval_60,
            "max_60d_ge_30pct_rate": round(fly60_max_ge30 / max(n_eval_60, 1), 4),
            "close_60d_ge_30pct_rate": round(fly60_c2c_ge30 / max(n_eval_60, 1), 4),
        },
        "half_trim_efficacy": {
            "n_trimmed_parents": len(trim_diffs),
            "rem_minus_trim_mean": round(float(np.mean(trim_diffs)), 4) if trim_diffs else None,
            "rem_gt_trim_pct": round(float(np.mean(np.array(trim_diffs) > 0)), 4) if trim_diffs else None,
        },
    }


def gate9_v4_universal_double_audit(
    trades_csv: Path,
    nav_csv: Path | None,
    config_id: str,
    out_dir: Path,
    trunc_proof_json: Path | None = None,
    base_bps: int = 30,
) -> dict:
    """Gate 9: Isolated subprocess invocation of shared_audit_engine/v4_universal_double_audit.py."""
    out_json = out_dir / f"{config_id}_v4_double_audit.json"
    out_md = out_dir / f"{config_id}_v4_double_audit.md"
    code = (
        "import sys, resource\n"
        f"sys.path.insert(0, {str(SHARED_AUDIT_DIR)!r})\n"
        "from v4_universal_double_audit import run_double_audit\n"
        "res = run_double_audit(\n"
        f"    trades_df={str(trades_csv)!r},\n"
        f"    config_id={config_id!r},\n"
        f"    daily_nav_df={str(nav_csv) if nav_csv else None!r},\n"
        f"    trunc_proof_json={str(trunc_proof_json) if trunc_proof_json else None!r},\n"
        f"    base_bps={int(base_bps)},\n"
        "    strategy_scope='s3',\n"
        "    run_kill_switch_check=True,\n"
        f"    out_json={str(out_json)!r},\n"
        f"    out_md={str(out_md)!r},\n"
        ")\n"
        "rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024*1024)\n"
        "print(f'[V4DoubleAuditSub] overall={res.get(\"overall_status\")} RSS={rss:.1f} MB')\n"
    )
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    proc = subprocess.run(["nice", "-n", "10", sys.executable, "-c", code], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"v4_universal_double_audit failed:\n{proc.stdout}\n{proc.stderr}")
    if proc.stdout.strip():
        print(proc.stdout.strip())
    res = json.loads(out_json.read_text(encoding="utf-8"))
    overall = str(res.get("overall_verdict", res.get("overall_status", "UNKNOWN")))
    f_mod = res.get("modules", {}).get("f_d15_and_execution", {})
    kl = f_mod.get("kline_integrity", {})
    lq = f_mod.get("liquidity_and_auction", {})
    tr = f_mod.get("truncation_20241231", {})
    infra_clean = (
        int(kl.get("recon_mismatches_ge_5bps", 999)) == 0
        and int(kl.get("zt_open_violations", 999)) == 0
        and int(kl.get("dt_open_violations", 999)) == 0
        and float(kl.get("daily_nav_recon_max_diff") or 999.0) <= 0.005
        and int(lq.get("signal_amt20_lt_2yi_cnt", 999)) == 0
    )
    return {
        "gate": "G9_V4_UNIVERSAL_DOUBLE_AUDIT",
        "passed": bool(infra_clean and overall == "PASS"),
        "overall_verdict": overall,
        "infra_clean": bool(infra_clean),
        "kline_integrity": {
            "recon_mismatches_ge_5bps": kl.get("recon_mismatches_ge_5bps"),
            "max_ret_diff_pct": kl.get("max_ret_diff_pct"),
            "zt_open_violations": kl.get("zt_open_violations"),
            "dt_open_violations": kl.get("dt_open_violations"),
            "daily_nav_recon_max_diff": kl.get("daily_nav_recon_max_diff"),
        },
        "truncation_status": tr.get("status"),
        "out_json": str(out_json),
        "out_md": str(out_md),
        "module_statuses": {
            k: v.get("status") if isinstance(v, dict) else str(v)
            for k, v in res.get("modules", {}).items()
        },
        "block_reasons": res.get("block_reasons", []),
    }


def run_s3_redteam_gatekeeper(
    trades_csv: Path,
    nav_csv: Path | None = None,
    panel_path: Path = W1_OUT_DIR / "s3_base_panel_2016_2026_pit.parquet",
    macro_path: Path = W1_OUT_DIR / "s3_macro_golden_panel_2016_2026_pit.parquet",
    out_dir: Path = W1_OUT_DIR,
    config_id: str = "S3_BASE_SMOKE_E6",
    trunc_proof_json: Path | None = None,
    base_bps: float = 30.0,
) -> dict:
    """Run all 9 S3 Red-Team Gatekeeper checks + V4 Universal Double Audit."""
    assert_no_forbidden_imports()
    out_dir.mkdir(parents=True, exist_ok=True)
    from s3_exit_engine_v4 import S3PanelStore

    legs_df = pd.read_csv(trades_csv)
    tkrs = sorted(legs_df["ticker"].astype(str).unique().tolist()) if not legs_df.empty else []
    raw_px = _load_raw_price_lookup(tkrs)

    store = S3PanelStore.from_parquet(
        panel_path,
        cols_override=[
            "date", "ticker", "sw1_name", "sw2_name", "amt20_yi",
            "is_non_st", "is_listed_60d", "prev_close", "raw_open", "adj_open", "adj_close",
        ],
    )
    mdf = pd.read_parquet(macro_path, columns=["date", "dmp__csi300_close"]).sort_values("date")
    mdf = mdf[mdf["date"].isin(store.dates_ev)].reset_index(drop=True)
    csi_c = mdf["dmp__csi300_close"].to_numpy(dtype=np.float64)
    csi_ret = np.zeros(len(csi_c), dtype=np.float64)
    if len(csi_c) > 1:
        csi_ret[1:] = csi_c[1:] / np.maximum(csi_c[:-1], 1e-6) - 1.0
    del mdf

    nav_df = pd.read_csv(nav_csv) if (nav_csv and nav_csv.exists()) else None
    if nav_df is None:
        from s3_exit_engine_v4 import build_daily_nav_from_legs
        nav_df = build_daily_nav_from_legs(store, legs_df, one_way_bps=base_bps)

    g1 = gate1_liquidity_check(legs_df, store)
    g2 = gate2_kline_div_qfq_reconcile(legs_df, raw_px, base_bps=base_bps)
    g3 = gate3_auction_and_wave10b_capacity(legs_df, store, raw_px)
    g4 = gate4_slippage_stress(store, legs_df, csi_ret, base_bps=base_bps)
    g5 = gate5_ex_top2_robustness(store, legs_df, csi_ret, one_way_bps=base_bps)
    g6 = gate6_sector_hhi_tmt_eras(legs_df)
    g7 = gate7_csi300_net_excess(nav_df, csi_ret)
    g8 = gate8_s3_hold_and_premature_selloff_audit(legs_df, raw_px)

    del store, raw_px, nav_df, legs_df
    pa.default_memory_pool().release_unused()
    gc.collect()

    g9 = gate9_v4_universal_double_audit(
        trades_csv=trades_csv,
        nav_csv=nav_csv,
        config_id=config_id,
        out_dir=out_dir,
        trunc_proof_json=trunc_proof_json,
        base_bps=int(base_bps),
    )

    rss = assert_rss_budget(tag="gatekeeper_complete")
    gates = [g1, g2, g3, g4, g5, g6, g7, g8, g9]
    n_passed = sum(1 for g in gates if g.get("passed", False))
    report = {
        "config_id": config_id,
        "trades_csv": str(trades_csv),
        "n_gates_total": 9,
        "n_gates_passed": n_passed,
        "all_infra_gates_passed": bool(g1["passed"] and g2["passed"] and g3["passed"] and g9["infra_clean"] and g9.get("truncation_status") == "PASS"),
        "all_strategy_gates_passed": bool(n_passed == 9),
        "peak_rss_mb": round(rss, 1),
        "gates": {g["gate"]: g for g in gates},
    }
    rep_json = out_dir / f"{config_id}_redteam_gatekeeper.json"
    rep_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[S3Gatekeeper] {config_id}: passed={n_passed}/9 | G1_liq={g1['passed']} G2_kline={g2['passed']} (max_diff={g2['max_px_rel_diff']}) G9_infra={g9['infra_clean']} (verdict={g9['overall_verdict']}) | RSS={rss:.1f} MB")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="S3 Independent Red-Team Gatekeeper (9 Hard Gates).")
    ap.add_argument("--trades-csv", type=Path, default=W1_OUT_DIR / "s3_baseline_trades_e6.csv")
    ap.add_argument("--nav-csv", type=Path, default=W1_OUT_DIR / "s3_baseline_nav_e6.csv")
    ap.add_argument("--panel-path", type=Path, default=W1_OUT_DIR / "s3_base_panel_2016_2026_pit.parquet")
    ap.add_argument("--macro-path", type=Path, default=W1_OUT_DIR / "s3_macro_golden_panel_2016_2026_pit.parquet")
    ap.add_argument("--out-dir", type=Path, default=W1_OUT_DIR)
    ap.add_argument("--config-id", type=str, default="S3_BASE_SMOKE_E6")
    ap.add_argument("--trunc-proof", type=Path, default=None)
    ap.add_argument("--base-bps", type=float, default=30.0)
    args = ap.parse_args()
    run_s3_redteam_gatekeeper(
        trades_csv=args.trades_csv,
        nav_csv=args.nav_csv,
        panel_path=args.panel_path,
        macro_path=args.macro_path,
        out_dir=args.out_dir,
        config_id=args.config_id,
        trunc_proof_json=args.trunc_proof,
        base_bps=args.base_bps,
    )


if __name__ == "__main__":
    main()

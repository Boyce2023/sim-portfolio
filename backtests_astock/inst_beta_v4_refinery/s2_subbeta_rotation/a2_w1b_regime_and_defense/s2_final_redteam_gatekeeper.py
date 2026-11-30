#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_final_redteam_gatekeeper.py
Standalone Independent Red-Team Verdict Gatekeeper for InstBeta V4 Strategy 2 (S2_SubBetaRotation).
Supports multi-industry, multi-horizon (fast rotation 5-10d, unipolar mainline 20-40d, early-break defense),
and executes 6 independent audits from raw K-line & SQLite sources:
  1. Raw K-line trade-by-trade reconciliation (a_daily + a_delisted_daily + bj_daily + isST):
     - adj_close == close / qfq_factor (diff < 1e-4)
     - entry open < zt_px - 0.01 & exit open > dt_px + 0.01 (or EOD_OPEN / DELIST_END)
     - net return mismatch < 0.05% (5 bps)
  2. Hard liquidity (signal_date amt20 >= 2.0亿) & 09:25 auction.db depth audit
  3. 30bps / 50bps / 80bps slippage stress re-simulation (exact daily MTM NAV from raw K-line!)
  4. ex_top1 / ex_top2 / ex_top3 scissors + Dual IS/OOS splits (16-23 vs 24-26 & 16-24 vs 25-26)
     + 2016..2026 year-by-year net excess vs CSI300
  5. Strategy-2 rotation diagnostics (4-state regime attribution, industry HHI, slot overlap)
  6. 2024-12-31 physical truncation verification hook (--trunc-json)
ZERO yfinance, ZERO akshare, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
MACRO_V2_PARQ = SIM / "backtests_astock/inst_beta_20261127/v2_upgrade/astock2_v2_track/macro_trend_beta_valve_v2_pit.parquet"
S2_W1B_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w1b_regime_and_defense"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def impact_bps(order_wan: float, day_amt_yi: float, open_share: float = 0.08) -> float:
    if day_amt_yi <= 0 or not np.isfinite(day_amt_yi):
        return 999.0
    open_wan = day_amt_yi * 10000.0 * open_share
    part = order_wan / max(open_wan, 1.0)
    return float(min(1000.0, 5.0 + 150.0 * np.sqrt(part) + 250.0 * part))


def _cost_pair(bps: int) -> tuple[float, float]:
    if bps == 30:
        return 0.00125, 0.00175
    if bps == 50:
        return 0.00225, 0.00275
    if bps == 80:
        return 0.00375, 0.00425
    return (bps - 5) / 20000.0, (bps + 5) / 20000.0


def _board_limit(ticker: str, dt_s: str, is_st: int) -> float:
    if ticker.endswith(".BJ"):
        return 0.30
    if ticker.startswith(("688", "689")):
        return 0.20
    if ticker.startswith(("300", "301")) and dt_s >= "2020-08-24":
        return 0.20
    if is_st == 1 and dt_s < "2026-07-06":
        return 0.05
    if is_st == 1:
        return 0.05
    return 0.10


def load_raw_kline_for_tickers(tickers_set: set[str], max_date: str) -> tuple[dict[str, dict], dict[tuple[str, str], int], float]:
    """Stream raw K-line parquets filtering strictly to target tickers (< 500 MB RSS)."""
    frames = []
    max_adj_diff = 0.0
    delisted_tks = set()
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        cols = ["date", "ticker", "open", "close", "adj_close", "volume", "amount", "qfq_factor"]
        for batch in pf.iter_batches(batch_size=80_000, columns=cols):
            df = batch.to_pandas()
            df = df[df["ticker"].isin(tickers_set)]
            if df.empty:
                del df
                continue
            df["d"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df = df[df["d"] <= max_date]
            if not df.empty:
                if fn == "a_delisted_daily.parquet":
                    delisted_tks.update(df["ticker"].astype(str).unique())
                chk = (df["volume"] > 0) & (df["qfq_factor"] > 0) & (df["close"] > 0) & np.isfinite(df["adj_close"])
                if np.any(chk):
                    d_adj = float(np.max(np.abs(df.loc[chk, "adj_close"] - df.loc[chk, "close"] / df.loc[chk, "qfq_factor"])))
                    max_adj_diff = max(max_adj_diff, d_adj)
                frames.append(df[["d", "ticker", "open", "close", "volume", "amount", "qfq_factor"]].copy())
            del df
        del pf
        gc.collect()
    kdf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    del frames
    gc.collect()

    # For delisted tickers where a_delisted_daily left qfq_factor==1.0 unadjusted across splits, align qfq_factor from W2B_RAW
    w2b_raw_dir = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
    w2b_dates = np.array([str(d) for d in np.load(w2b_raw_dir / "dates.npy")]) if (w2b_raw_dir / "dates.npy").exists() else None
    w2b_tks = {str(t): j for j, t in enumerate(np.load(w2b_raw_dir / "tickers.npy"))} if (w2b_raw_dir / "tickers.npy").exists() else {}
    w2b_qf = np.load(w2b_raw_dir / "qfq_factor.npy", mmap_mode="r") if (w2b_raw_dir / "qfq_factor.npy").exists() else None

    by_ticker: dict[str, dict] = {}
    if not kdf.empty:
        kdf = kdf.sort_values(["ticker", "d"]).drop_duplicates(["ticker", "d"], keep="first").reset_index(drop=True)
        for tk, grp in kdf.groupby("ticker", sort=False):
            g = grp.sort_values("d").reset_index(drop=True)
            d_arr = g["d"].to_numpy("<U10")
            qf = g["qfq_factor"].to_numpy(np.float64)
            if str(tk) in delisted_tks and np.all(np.abs(qf - 1.0) < 1e-6) and w2b_qf is not None and str(tk) in w2b_tks:
                j_w = w2b_tks[str(tk)]
                idx_w = np.searchsorted(w2b_dates, d_arr)
                ok_w = (idx_w < len(w2b_dates)) & (w2b_dates[np.minimum(idx_w, len(w2b_dates) - 1)] == d_arr)
                if np.any(ok_w):
                    qf_w = np.array(w2b_qf[idx_w[ok_w], j_w], dtype=np.float64)
                    if np.any(np.abs(qf_w - 1.0) > 1e-4):
                        qf[ok_w] = qf_w
            op = g["open"].to_numpy(np.float64)
            cl = g["close"].to_numpy(np.float64)
            vol = g["volume"].to_numpy(np.float64)
            amt = g["amount"].to_numpy(np.float64)
            ac = np.where((qf > 0) & (cl > 0), cl / qf, np.nan)
            ao = np.where((qf > 0) & (op > 0), op / qf, np.nan)
            amt_yi = np.where((vol > 0) & (amt > 0), amt / 1e8, np.nan)
            amt20_yi = pd.Series(amt_yi).rolling(20, min_periods=10).mean().to_numpy(np.float64)
            prev_ac = pd.Series(ac).where(vol > 0).ffill().shift(1).to_numpy(np.float64)
            by_ticker[str(tk)] = {
                "d": d_arr,
                "d_to_i": {str(x): i for i, x in enumerate(d_arr)},
                "open": op,
                "close": cl,
                "volume": vol,
                "qfq": qf,
                "adj_open": ao,
                "adj_close": ac,
                "amt_yi": amt_yi,
                "amt20_yi": amt20_yi,
                "prev_adj_c": prev_ac,
            }
    del kdf
    gc.collect()

    codes_set = {t[:6] for t in tickers_set}
    isst_map: dict[tuple[str, str], int] = {}
    pf_val = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for batch in pf_val.iter_batches(batch_size=100_000, columns=["date", "code", "isST"]):
        bdf = batch.to_pandas()
        bdf["c6"] = bdf["code"].astype(str).str.zfill(6)
        bdf = bdf[bdf["c6"].isin(codes_set)]
        if bdf.empty:
            del bdf
            continue
        bdf["d"] = bdf["date"].astype(str).str[:10]
        bdf = bdf[bdf["d"] <= max_date]
        for c6, d_s, st_v in zip(bdf["c6"], bdf["d"], bdf["isST"]):
            isst_map[(c6, d_s)] = int(st_v or 0)
        del bdf
    del pf_val
    gc.collect()
    return by_ticker, isst_map, max_adj_diff


def compute_exact_window_stats(
    cal_dates: np.ndarray,
    csi300_open: np.ndarray,
    csi300_close: np.ndarray,
    tr_df: pd.DataFrame,
    ret_col: str,
    by_ticker: dict[str, dict],
    buy_cost: float,
    sell_cost: float,
    d_start: str,
    d_end: str,
) -> dict:
    """Fast vectorized daily MTM portfolio NAV & scissors from trade-level raw K-line & alloc_frac."""
    mask = (cal_dates >= d_start) & (cal_dates <= d_end)
    idx = np.flatnonzero(mask)
    if len(idx) < 2:
        return {}
    sub_dates = cal_dates[idx]
    d_to_i = {str(d): i for i, d in enumerate(sub_dates)}
    T_sub = len(sub_dates)
    last_sub_d = str(sub_dates[-1])

    tr_sub = tr_df[(tr_df["entry_date"] >= d_start) & (tr_df["entry_date"] <= d_end)]
    c0 = float(csi300_close[idx[0] - 1]) if idx[0] > 0 else float(csi300_open[idx[0]])
    c1 = float(csi300_close[idx[-1]])
    c_ret = (c1 / max(c0, 1e-9) - 1.0) * 100.0

    if tr_sub.empty:
        return {
            "n_trades": 0, "ret_pct": 0.0, "csi300_pct": round(c_ret, 1), "excess_pct": round(-c_ret, 1),
            "wr_pct": None, "mean_pct": None, "pl_ratio": None, "mdd_pct": 0.0,
            "ex_top1_pct": 0.0, "ex_top2_pct": 0.0, "ex_top3_pct": 0.0,
        }

    daily_alloc_sum = np.zeros(T_sub, dtype=np.float64)
    daily_pnl_sum = np.zeros(T_sub, dtype=np.float64)

    tks = tr_sub["ticker"].astype(str).tolist()
    eds = tr_sub["entry_date"].astype(str).tolist()
    xds = tr_sub["exit_date"].astype(str).tolist()
    afs = tr_sub["alloc_frac"].fillna(0.25).to_numpy(np.float64)
    rsns = tr_sub["reason"].astype(str).tolist() if "reason" in tr_sub.columns else [""] * len(tks)

    for tk, ed, xd, af, rsn in zip(tks, eds, xds, afs, rsns):
        gd = by_ticker.get(tk)
        if gd is None:
            continue
        k_e = gd["d_to_i"].get(ed)
        i_start = d_to_i.get(ed)
        if k_e is None or i_start is None:
            continue
        is_eod_open = (rsn == "EOD_OPEN") or (rsn == "DELIST_END")
        xd_eff = xd if xd <= last_sub_d else last_sub_d

        entry_px = float(gd["adj_open"][k_e]) * (1.0 + buy_cost)
        if not np.isfinite(entry_px) or entry_px <= 0:
            continue
        prev_val = entry_px
        g_dates = gd["d"]
        g_ao = gd["adj_open"]
        g_ac = gd["adj_close"]
        g_len = len(g_dates)

        k = k_e
        while k < g_len:
            ds = str(g_dates[k])
            if ds > xd_eff:
                break
            i_d = d_to_i.get(ds)
            if i_d is not None:
                if ds == xd_eff and not is_eod_open and xd <= last_sub_d:
                    px_now = float(g_ao[k]) * (1.0 - sell_cost)
                    r_d = px_now / max(prev_val, 1e-12) - 1.0
                    daily_pnl_sum[i_d] += af * r_d
                    daily_alloc_sum[i_d] += af
                    break
                else:
                    px_c = float(g_ac[k])
                    if ds == xd_eff and (is_eod_open or xd > last_sub_d):
                        px_c = px_c * (1.0 - sell_cost)
                    r_d = px_c / max(prev_val, 1e-12) - 1.0
                    daily_pnl_sum[i_d] += af * r_d
                    daily_alloc_sum[i_d] += af
                    prev_val = px_c
            k += 1

    scale = np.where(daily_alloc_sum > 1.001, 1.0 / np.maximum(daily_alloc_sum, 1.0), 1.0)
    daily_port_ret = daily_pnl_sum * scale
    nav = np.cumprod(1.0 + daily_port_ret)
    tot_ret = float(nav[-1] - 1.0) * 100.0

    r_arr = tr_sub[ret_col].to_numpy(np.float64)
    wins = r_arr[r_arr > 0]
    losses = r_arr[r_arr <= 0]
    wr = float(np.mean(r_arr > 0) * 100.0)
    pl = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and abs(float(np.mean(losses))) > 1e-9) else (99.0 if len(losses) == 0 else 0.0)

    peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))
    dd = np.concatenate(([1.0], nav)) / np.maximum(peak, 1e-12) - 1.0
    mdd = float(np.min(dd)) * 100.0

    def _ex_top_k(k_top: int) -> float:
        if len(r_arr) <= k_top:
            return 0.0
        fac = float(nav[-1])
        top_idx = np.argsort(-r_arr)[:k_top]
        for ti in top_idx:
            fac /= max(0.05, 1.0 + float(afs[ti]) * float(r_arr[ti]))
        return round((fac - 1.0) * 100.0, 1)

    return {
        "n_trades": int(len(tr_sub)),
        "ret_pct": round(tot_ret, 1),
        "csi300_pct": round(c_ret, 1),
        "excess_pct": round(tot_ret - c_ret, 1),
        "wr_pct": round(wr, 1),
        "mean_pct": round(float(np.mean(r_arr) * 100.0), 2),
        "pl_ratio": round(pl, 2),
        "mdd_pct": round(mdd, 1),
        "ex_top1_pct": _ex_top_k(1),
        "ex_top2_pct": _ex_top_k(2),
        "ex_top3_pct": _ex_top_k(3),
    }


def audit_single_strategy(
    sub: pd.DataFrame,
    cfg_id: str,
    by_ticker: dict[str, dict],
    isst_map: dict[tuple[str, str], int],
    max_adj_diff: float,
    cal_dates: np.ndarray,
    csi300_open: np.ndarray,
    csi300_close: np.ndarray,
    con_au: sqlite3.Connection,
    au_dates: set[str],
    base_bps: int = 30,
) -> dict:
    sub = sub.copy().reset_index(drop=True)
    base_bc, base_sc = _cost_pair(base_bps)
    last_cal = str(cal_dates[-1])

    recon_mismatches = 0
    max_ret_diff_pct = 0.0
    zt_open_violations = 0
    dt_open_violations = 0
    sig_amt20_list = []
    t1_amt_list = []
    imp50_list, imp200_list, imp1000_list = [], [], []
    au_rows = []
    gross_rets = []

    for r in sub.itertuples(index=False):
        tk = str(r.ticker)
        c6 = tk[:6]
        sd = str(r.signal_date)
        ed = str(r.entry_date)
        xd = str(r.exit_date)
        reason = str(getattr(r, "reason", ""))
        rep_ret = float(r.ret)

        gd = by_ticker.get(tk)
        if gd is None or ed not in gd["d_to_i"]:
            recon_mismatches += 1
            gross_rets.append(rep_ret)
            continue

        d2i = gd["d_to_i"]
        if sd in d2i:
            a20 = float(gd["amt20_yi"][d2i[sd]])
            if np.isfinite(a20):
                sig_amt20_list.append(a20)

        ke = d2i[ed]
        vol_e = float(gd["volume"][ke])
        op_e = float(gd["open"][ke])
        ao_e = float(gd["adj_open"][ke])
        qf_e = float(gd["qfq"][ke])
        prev_ac_e = float(gd["prev_adj_c"][ke])
        t1_amt = float(gd["amt_yi"][ke]) if np.isfinite(gd["amt_yi"][ke]) else 0.0
        t1_amt_list.append(t1_amt)
        imp50_list.append(impact_bps(50.0, t1_amt))
        imp200_list.append(impact_bps(200.0, t1_amt))
        imp1000_list.append(impact_bps(1000.0, t1_amt))

        st_e = isst_map.get((c6, ed), 0)
        lim_e = _board_limit(tk, ed, st_e)
        if np.isfinite(prev_ac_e) and prev_ac_e > 0 and qf_e > 0:
            zt_px_e = round(prev_ac_e * qf_e * (1.0 + lim_e), 2)
            if vol_e <= 0 or op_e <= 0 or op_e >= zt_px_e - 0.01:
                zt_open_violations += 1

        is_eod_open = (reason == "EOD_OPEN") or (reason == "DELIST_END")
        if xd not in d2i:
            pos = int(np.searchsorted(gd["d"], xd, side="right")) - 1
            kx = max(ke, pos)
            ax_px = float(gd["adj_close"][kx])
        else:
            kx = d2i[xd]
            if is_eod_open:
                ax_px = float(gd["adj_close"][kx])
            else:
                st_x = isst_map.get((c6, xd), 0)
                lim_x = _board_limit(tk, xd, st_x)
                prev_ac_x = float(gd["prev_adj_c"][kx])
                qf_x = float(gd["qfq"][kx])
                op_x = float(gd["open"][kx])
                vol_x = float(gd["volume"][kx])
                if np.isfinite(prev_ac_x) and prev_ac_x > 0 and qf_x > 0:
                    dt_px_x = round(prev_ac_x * qf_x * (1.0 - lim_x), 2)
                    if vol_x <= 0 or op_x <= 0 or op_x <= dt_px_x + 0.01:
                        dt_open_violations += 1
                ax_px = float(gd["adj_open"][kx])

        g_ret = ax_px / ao_e - 1.0 if (np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ax_px)) else rep_ret
        n_ret_base = (ax_px * (1.0 - base_sc)) / (ao_e * (1.0 + base_bc)) - 1.0
        diff_pct = abs(n_ret_base - rep_ret) * 100.0
        max_ret_diff_pct = max(max_ret_diff_pct, diff_pct)
        if diff_pct >= 0.05:
            recon_mismatches += 1
        gross_rets.append(g_ret)

        if ed in au_dates and len(au_rows) < 60:
            au_q = con_au.execute(
                "SELECT ts, price, prevclose, amount FROM snapf "
                "WHERE date=? AND code=? AND ts>='09:25:00' AND ts<='09:30:05' AND amount>0 ORDER BY ts LIMIT 1",
                (ed, c6),
            ).fetchone()
            if au_q is not None:
                ts, px, pc, amt_w = au_q
                match_wan = round(float(amt_w or 0.0), 1)
                au_rows.append({
                    "entry_date": ed, "ticker": tk, "ts": ts, "au_price": px,
                    "open_match_wan": match_wan, "t1_amt_yi": round(t1_amt, 2),
                })

    sub["_gross_ret"] = gross_rets
    for bps in (30, 50, 80):
        bc, sc = _cost_pair(bps)
        sub[f"ret_{bps}bps"] = (1.0 + sub["_gross_ret"]) * (1.0 - sc) / (1.0 + bc) - 1.0

    # Slippage stress across eras + 2016..2026 annual breakdown
    eras = {
        "IS_16_23": ("2016-01-04", "2023-12-31"),
        "OOS_24_26": ("2024-01-02", last_cal),
        "IS_16_24": ("2016-01-04", "2024-12-31"),
        "OOS_25_26": ("2025-01-02", last_cal),
        "Full_10Y": ("2016-01-04", last_cal),
    }
    for yr in range(2016, 2027):
        y0 = f"{yr}-01-01"
        y1 = f"{yr}-12-31" if yr < 2026 else last_cal
        eras[f"yr{yr}"] = (y0, y1)

    stress = {}
    for bps in (30, 50, 80):
        bc, sc = _cost_pair(bps)
        rcol = f"ret_{bps}bps"
        stress[f"bps_{bps}"] = {
            ek: compute_exact_window_stats(cal_dates, csi300_open, csi300_close, sub, rcol, by_ticker, bc, sc, d0, d1)
            for ek, (d0, d1) in eras.items()
        }

    # S2-specific state breakdown & industry diversity
    state_breakdown = {}
    if "state" in sub.columns:
        for st_name, grp_st in sub.groupby("state"):
            ra = grp_st["ret_30bps"].to_numpy(np.float64)
            state_breakdown[str(st_name)] = {
                "n_trades": int(len(ra)),
                "wr_pct": round(float(np.mean(ra > 0) * 100.0), 1),
                "mean_pct": round(float(np.mean(ra) * 100.0), 2),
                "med_pct": round(float(np.median(ra) * 100.0), 2),
                "avg_hold_days": round(float(grp_st["hold_days"].mean()), 1) if "hold_days" in grp_st.columns else None,
            }

    sw2_hhi = None
    if "sw2" in sub.columns:
        sh = sub["sw2"].value_counts(normalize=True).to_numpy(np.float64)
        sw2_hhi = round(float(np.sum(sh ** 2)), 4)

    sig_a = np.array(sig_amt20_list, dtype=np.float64) if sig_amt20_list else np.array([])
    t1_a = np.array(t1_amt_list, dtype=np.float64) if t1_amt_list else np.array([])
    lt2_sig_cnt = int(np.sum(sig_a < 2.0)) if len(sig_a) else 0
    lt2_sig_pct = round(100.0 * lt2_sig_cnt / max(1, len(sig_a)), 1)

    s30 = stress["bps_30"]
    s80 = stress["bps_80"]
    ret30_10y = float(s30["Full_10Y"].get("ret_pct") or 0.0)
    ret80_10y = float(s80["Full_10Y"].get("ret_pct") or 0.0)
    retention_80_vs_30 = round(ret80_10y / ret30_10y * 100.0, 1) if ret30_10y > 1e-6 else 0.0

    # Automated Red-Team Verdict
    block_reasons = []
    caveat_reasons = []

    if max_adj_diff > 1e-4:
        block_reasons.append(f"adj_close!=close/qfq_factor diff={max_adj_diff:.6f}")
    if recon_mismatches > 0 or max_ret_diff_pct >= 0.05:
        block_reasons.append(f"kline_recon_mismatch={recon_mismatches} max_diff={max_ret_diff_pct:.4f}%")
    if zt_open_violations > 0:
        block_reasons.append(f"zt_open_unbuyable_violations={zt_open_violations}")
    if dt_open_violations > 0:
        block_reasons.append(f"dt_open_unsellable_violations={dt_open_violations}")
    if lt2_sig_cnt > 0:
        block_reasons.append(f"signal_amt20_lt_2yi={lt2_sig_cnt}/{len(sig_a)} ({lt2_sig_pct}%) violates 2.0亿 floor")
    if float(s30["Full_10Y"].get("ex_top2_pct") or 0.0) <= 0.0:
        block_reasons.append(f"Full10Y_ex_top2={s30['Full_10Y'].get('ex_top2_pct')}% <= 0")
    if float(s80["Full_10Y"].get("ret_pct") or 0.0) <= 0.0:
        block_reasons.append(f"Full10Y_80bps_ret={ret80_10y}% <= 0")
    if float(s30["OOS_24_26"].get("ret_pct") or 0.0) <= 0.0:
        block_reasons.append(f"OOS2426_ret={s30['OOS_24_26'].get('ret_pct')}% <= 0")

    if not block_reasons:
        if float(s30["OOS_24_26"].get("excess_pct") or 0.0) <= 0.0:
            caveat_reasons.append(f"OOS2426_excess_vs_CSI300={s30['OOS_24_26'].get('excess_pct')}% <= 0")
        if float(s30["OOS_25_26"].get("excess_pct") or 0.0) <= 0.0:
            caveat_reasons.append(f"OOS2526_excess_vs_CSI300={s30['OOS_25_26'].get('excess_pct')}% <= 0")
        if (s30["Full_10Y"].get("wr_pct") or 0.0) < 52.0:
            caveat_reasons.append(f"10Y_WR={s30['Full_10Y'].get('wr_pct')}% < 52%")
        if (s80["Full_10Y"].get("excess_pct") or 0.0) <= 0.0:
            caveat_reasons.append(f"80bps_10Y_excess={s80['Full_10Y'].get('excess_pct')}% <= 0")
        if float(np.median(imp200_list)) > 80.0 if imp200_list else False:
            caveat_reasons.append(f"200w median impact={np.median(imp200_list):.1f}bps > 80bps")
        if any(a["open_match_wan"] < 150.0 for a in au_rows):
            bad_au = [f"{a['ticker']}({a['open_match_wan']}w)" for a in au_rows if a["open_match_wan"] < 150.0]
            caveat_reasons.append(f"auction_0925_thin: {', '.join(bad_au[:5])}")

    verdict = "BLOCK_MUST_FIX" if block_reasons else ("PASS_WITH_CAVEATS" if caveat_reasons else "PASS")

    return {
        "config_id": cfg_id,
        "verdict": verdict,
        "block_reasons": block_reasons,
        "caveat_reasons": caveat_reasons,
        "n_trades": int(len(sub)),
        "sw2_trade_hhi": sw2_hhi,
        "state_breakdown": state_breakdown,
        "kline_reconciliation": {
            "max_adj_close_div_qfq_diff": round(max_adj_diff, 8),
            "max_ret_diff_pct": round(max_ret_diff_pct, 5),
            "recon_mismatches_ge_5bps": int(recon_mismatches),
            "zt_open_violations": int(zt_open_violations),
            "dt_open_violations": int(dt_open_violations),
        },
        "liquidity_and_auction": {
            "signal_amt20_checked": int(len(sig_a)),
            "signal_amt20_min_yi": round(float(np.min(sig_a)), 2) if len(sig_a) else None,
            "signal_amt20_lt_2yi_cnt": lt2_sig_cnt,
            "signal_amt20_lt_2yi_pct": lt2_sig_pct,
            "t1_amt_min_yi": round(float(np.min(t1_a)), 2) if len(t1_a) else None,
            "t1_amt_med_yi": round(float(np.median(t1_a)), 2) if len(t1_a) else None,
            "imp_50w_med_bps": round(float(np.median(imp50_list)), 1) if imp50_list else None,
            "imp_200w_med_bps": round(float(np.median(imp200_list)), 1) if imp200_list else None,
            "imp_1000w_med_bps": round(float(np.median(imp1000_list)), 1) if imp1000_list else None,
            "auction_0925_checked": int(len(au_rows)),
            "auction_0925_samples": au_rows[:12],
        },
        "retention_80_vs_30_pct": retention_80_vs_30,
        "stress_30_50_80": stress,
    }


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="S2 Final Red-Team Independent Gatekeeper")
    ap.add_argument("--trades-csv", required=True, help="Candidate trade ledger CSV")
    ap.add_argument("--config-id", default="", help="Optional filter for specific config_id")
    ap.add_argument("--trunc-json", default="", help="Path to 2024-12-31 truncation proof JSON")
    ap.add_argument("--out-json", default="", help="Output JSON verdict path")
    ap.add_argument("--base-bps", type=int, default=30, help="Round-trip slippage bps embedded in CSV ret")
    args = ap.parse_args()

    trades_path = Path(args.trades_csv)
    df_all = pd.read_csv(trades_path)
    if args.config_id and "config_id" in df_all.columns:
        df_all = df_all[df_all["config_id"] == args.config_id].copy()
    assert not df_all.empty, f"No trades found in {trades_path}"
    if "config_id" not in df_all.columns:
        df_all["config_id"] = trades_path.stem

    tickers_set = set(df_all["ticker"].astype(str).unique())
    mv2 = pd.read_parquet(MACRO_V2_PARQ, columns=["date", "csi300_open", "csi300_close"]).sort_values("date")
    mv2 = mv2[(mv2["date"] >= "2015-12-01") & (mv2["date"] <= max(str(df_all["exit_date"].max()), "2026-11-27"))].reset_index(drop=True)
    cal_dates = mv2["date"].to_numpy("<U10")
    c300_o = mv2["csi300_open"].to_numpy(np.float64)
    c300_c = mv2["csi300_close"].to_numpy(np.float64)

    by_ticker, isst_map, max_adj_diff = load_raw_kline_for_tickers(tickers_set, str(cal_dates[-1]))
    con_au = sqlite3.connect(f"file:{DATA_DIR / 'auction/auction.db'}?mode=ro", uri=True)
    au_dates = set(r[0] for r in con_au.execute("SELECT DISTINCT date FROM snapf").fetchall())

    trunc_proof = {}
    if args.trunc_json and Path(args.trunc_json).exists():
        trunc_proof = json.loads(Path(args.trunc_json).read_text(encoding="utf-8"))
        assert float(trunc_proof.get("trunc_max_abs_diff", 999.0)) == 0.0, "TRUNCATION PROOF FAILED!"

    results = []
    for cid, grp in df_all.groupby("config_id", sort=False):
        res = audit_single_strategy(
            grp, str(cid), by_ticker, isst_map, max_adj_diff,
            cal_dates, c300_o, c300_c, con_au, au_dates, base_bps=args.base_bps,
        )
        results.append(res)
    con_au.close()

    overall_verdict = "PASS"
    if any(r["verdict"] == "BLOCK_MUST_FIX" for r in results):
        overall_verdict = "BLOCK_MUST_FIX"
    elif any(r["verdict"] == "PASS_WITH_CAVEATS" for r in results):
        overall_verdict = "PASS_WITH_CAVEATS"

    out_path = Path(args.out_json) if args.out_json else (S2_W1B_DIR / f"{trades_path.stem}_redteam_verdict.json")
    payload = {
        "trades_csv": str(trades_path),
        "strategies_audited": len(results),
        "overall_verdict": overall_verdict,
        "truncation_proof": trunc_proof,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[S2 RED-TEAM GATEKEEPER] overall={overall_verdict} | audited={len(results)} | {time.time()-t0:.2f}s | RSS={rss_mb()} MB")
    for r in results:
        s30 = r["stress_30_50_80"]["bps_30"]
        s80 = r["stress_30_50_80"]["bps_80"]
        liq = r["liquidity_and_auction"]
        kr = r["kline_reconciliation"]
        print(
            f"  [{r['verdict']:17s}] {r['config_id']} | n={r['n_trades']} | kdiff={kr['max_ret_diff_pct']:.4f}% "
            f"| <2亿={liq['signal_amt20_lt_2yi_cnt']} minT1={liq['t1_amt_min_yi']}亿 imp200={liq['imp_200w_med_bps']}bps "
            f"| 30bps: IS1623({s30['IS_16_23'].get('wr_pct')}%/{s30['IS_16_23'].get('ret_pct')}% ex={s30['IS_16_23'].get('excess_pct')}%) "
            f"OOS2426({s30['OOS_24_26'].get('wr_pct')}%/{s30['OOS_24_26'].get('ret_pct')}% ex={s30['OOS_24_26'].get('excess_pct')}%) "
            f"OOS2526({s30['OOS_25_26'].get('wr_pct')}%/{s30['OOS_25_26'].get('ret_pct')}% ex={s30['OOS_25_26'].get('excess_pct')}%) "
            f"10Y({s30['Full_10Y'].get('wr_pct')}%/{s30['Full_10Y'].get('ret_pct')}% ex300={s30['Full_10Y'].get('excess_pct')}% ex2={s30['Full_10Y'].get('ex_top2_pct')}%) "
            f"| 80bps: 10Y({s80['Full_10Y'].get('ret_pct')}% ex300={s80['Full_10Y'].get('excess_pct')}%) retent={r['retention_80_vs_30_pct']}%"
        )
        if r["block_reasons"]:
            print(f"    BLOCK: {r['block_reasons']}")
        if r["caveat_reasons"]:
            print(f"    CAVEATS: {r['caveat_reasons']}")


if __name__ == "__main__":
    main()

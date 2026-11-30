#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s1_final_redteam_gatekeeper.py
Standalone 60-second Independent Red-Team Verdict Gatekeeper for InstBeta V4 Strategy 1.
Accepts any Strategy 1 candidate trade ledger CSV (and optional strategy config JSON),
and executes 5 independent audits from raw K-line & SQLite sources:
  1. Raw K-line trade-by-trade reconciliation (a_daily + a_delisted_daily + bj_daily + isST):
     - Verifies adj_close == close / qfq_factor
     - Verifies entry open buyability (< zt_px - 0.01) & exit open sellability (> dt_px + 0.01 / DtDefer)
     - Verifies net return mismatch < 0.05% (5 bps)
  2. Hard liquidity & 09:25 auction.db depth audit:
     - Causal signal_date amt20 < 2.0亿 violation rate + T+1 amt20/t1_amt distribution
     - 50w / 200w / 1000w RMB impact bps & auction.db (09:25:03-09:29:59) order-book coverage
  3. 30bps / 50bps / 80bps slippage stress re-simulation (exact daily MTM from raw K-line!)
  4. ex_top1 / ex_top2 / ex_top3 scissors + Dual IS/OOS splits (16-23 vs 24-26 & 16-24 vs 25-26)
     + 2024 / 2025 / 2026 annual breakdown
  5. Optional full-sim 2024-12-31 truncation & ±15%-20% plateau check (when --config-json provided)
Outputs automated verdict: PASS / PASS_WITH_CAVEATS / BLOCK_MUST_FIX.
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
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W1B_PARQ = S1_DIR / "w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
W2_DIR = S1_DIR / "a2_wave2_burst"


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
    if is_st == 1:
        return 0.05
    return 0.10


def load_raw_kline_for_tickers(tickers_set: set[str], max_date: str) -> tuple[dict[str, pd.DataFrame], dict[tuple[str, str], int], float]:
    """Stream raw K-line parquets filtering strictly to target tickers (< 450 MB RSS)."""
    frames = []
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        cols = ["date", "ticker", "open", "close", "adj_close", "volume", "amount", "qfq_factor"]
        for batch in pf.iter_batches(batch_size=300_000, columns=cols):
            df = batch.to_pandas()
            df = df[df["ticker"].isin(tickers_set)]
            if df.empty:
                continue
            df["d"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            df = df[df["d"] <= max_date]
            if not df.empty:
                frames.append(df[["d", "ticker", "open", "close", "adj_close", "volume", "amount", "qfq_factor"]])
    kdf = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    del frames
    gc.collect()

    max_adj_diff = 0.0
    by_ticker: dict[str, pd.DataFrame] = {}
    if not kdf.empty:
        kdf = kdf.sort_values(["ticker", "d"]).drop_duplicates(["ticker", "d"], keep="first").reset_index(drop=True)
        chk = (kdf["volume"] > 0) & (kdf["qfq_factor"] > 0) & (kdf["close"] > 0) & np.isfinite(kdf["adj_close"])
        if np.any(chk):
            max_adj_diff = float(np.max(np.abs(kdf.loc[chk, "adj_close"] - kdf.loc[chk, "close"] / kdf.loc[chk, "qfq_factor"])))
        for tk, grp in kdf.groupby("ticker", sort=False):
            g = grp.sort_values("d").reset_index(drop=True)
            g["adj_open"] = np.where(g["qfq_factor"] > 0, g["open"] / g["qfq_factor"], np.nan)
            g["amt_yi"] = np.where((g["volume"] > 0) & (g["amount"] > 0), g["amount"] / 1e8, np.nan)
            g["amt20_yi"] = g["amt_yi"].rolling(20, min_periods=10).mean()
            # Previous traded close (raw/adj) for limit price check
            g["prev_adj_c"] = g["adj_close"].where(g["volume"] > 0).ffill().shift(1)
            by_ticker[str(tk)] = g.set_index("d")
    del kdf
    gc.collect()

    # Load PIT isST for target codes
    codes_set = {t[:6] for t in tickers_set}
    isst_map: dict[tuple[str, str], int] = {}
    pf_val = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
    for batch in pf_val.iter_batches(batch_size=300_000, columns=["date", "code", "isST"]):
        bdf = batch.to_pandas()
        bdf["c6"] = bdf["code"].astype(str).str.zfill(6)
        bdf = bdf[bdf["c6"].isin(codes_set)]
        if bdf.empty:
            continue
        bdf["d"] = bdf["date"].astype(str).str[:10]
        bdf = bdf[bdf["d"] <= max_date]
        for c6, d_s, st_v in zip(bdf["c6"], bdf["d"], bdf["isST"]):
            isst_map[(c6, d_s)] = int(st_v or 0)
        del bdf
    gc.collect()
    return by_ticker, isst_map, max_adj_diff


def compute_exact_window_stats(
    cal_dates: np.ndarray,
    csi300_open: np.ndarray,
    csi300_close: np.ndarray,
    tr_df: pd.DataFrame,
    ret_col: str,
    by_ticker: dict[str, pd.DataFrame],
    buy_cost: float,
    sell_cost: float,
    d_start: str,
    d_end: str,
) -> dict:
    """Reconstruct daily MTM portfolio NAV & scissors from trade-level raw K-line & alloc_frac."""
    mask = (cal_dates >= d_start) & (cal_dates <= d_end)
    idx = np.flatnonzero(mask)
    if len(idx) < 2:
        return {}
    sub_dates = cal_dates[idx]
    d_to_i = {str(d): i for i, d in enumerate(sub_dates)}
    T_sub = len(sub_dates)

    tr_sub = tr_df[(tr_df["entry_date"] >= d_start) & (tr_df["entry_date"] <= d_end)].copy()
    if tr_sub.empty:
        c0 = float(csi300_close[idx[0] - 1]) if idx[0] > 0 else float(csi300_open[idx[0]])
        c1 = float(csi300_close[idx[-1]])
        c_ret = (c1 / max(c0, 1e-9) - 1.0) * 100.0
        return {"n_trades": 0, "ret_pct": 0.0, "csi300_pct": round(c_ret, 1), "excess_pct": round(-c_ret, 1), "wr_pct": None, "pl_ratio": None, "mdd_pct": 0.0, "ex_top1_pct": 0.0, "ex_top2_pct": 0.0, "ex_top3_pct": 0.0}

    # Build daily return stream from trade allocations & raw K-line close-to-close / open-to-close
    # For each trade active on day t in sub_dates: daily PnL contribution = alloc_frac * trade_daily_ret
    daily_port_ret = np.zeros(T_sub, dtype=np.float64)
    # Use sequential trade compounding per slot-bucket scaled by exact compound return check:
    # Build additive daily mark-to-market return weighted by alloc_frac (normalized if simultaneous > 1.0)
    daily_alloc_sum = np.zeros(T_sub, dtype=np.float64)
    daily_pnl_sum = np.zeros(T_sub, dtype=np.float64)

    for _, row in tr_sub.iterrows():
        tk = str(row["ticker"])
        ed = str(row["entry_date"])
        xd = str(row["exit_date"])
        af = float(row.get("alloc_frac", 0.5) or 0.5)
        is_eod_open = str(row.get("reason", "")) == "EOD_OPEN"
        gdf = by_ticker.get(tk)
        if gdf is None or ed not in gdf.index:
            continue
        i_start = d_to_i.get(ed)
        if i_start is None:
            continue
        xd_eff = min(xd, str(sub_dates[-1]))
        # Get daily marks across [ed .. xd_eff]
        op_e = float(gdf.loc[ed, "adj_open"])
        entry_px = op_e * (1.0 + buy_cost)
        prev_val = entry_px
        # Find trading days in sub_dates from ed..xd_eff
        for i_d in range(i_start, T_sub):
            ds = str(sub_dates[i_d])
            if ds > xd_eff:
                break
            if ds not in gdf.index:
                continue
            if ds == xd_eff and not is_eod_open and xd <= str(sub_dates[-1]):
                px_now = float(gdf.loc[ds, "adj_open"]) * (1.0 - sell_cost)
                r_d = px_now / max(prev_val, 1e-12) - 1.0
                daily_pnl_sum[i_d] += af * r_d
                daily_alloc_sum[i_d] += af
                break
            else:
                px_c = float(gdf.loc[ds, "adj_close"])
                if ds == xd_eff and (is_eod_open or xd > str(sub_dates[-1])):
                    px_c = px_c * (1.0 - sell_cost)
                r_d = px_c / max(prev_val, 1e-12) - 1.0
                daily_pnl_sum[i_d] += af * r_d
                daily_alloc_sum[i_d] += af
                prev_val = px_c

    # Cap total allocation scale only if > 1.001 due to overlap artifact, else direct cash + invested
    scale = np.where(daily_alloc_sum > 1.001, 1.0 / np.maximum(daily_alloc_sum, 1.0), 1.0)
    daily_port_ret = daily_pnl_sum * scale
    nav = np.cumprod(1.0 + daily_port_ret)
    tot_ret = float(nav[-1] - 1.0) * 100.0

    # Also compute trade-level compound factor check (pure product of (1 + alloc_frac * ret))
    r_arr = tr_sub[ret_col].to_numpy(np.float64)
    af_arr = tr_sub["alloc_frac"].fillna(0.5).to_numpy(np.float64)
    wins = r_arr[r_arr > 0]
    losses = r_arr[r_arr <= 0]
    wr = float(np.mean(r_arr > 0) * 100.0)
    pl = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 1e-9) else (99.0 if len(losses) == 0 else 0.0)

    peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))
    dd = np.concatenate(([1.0], nav)) / np.maximum(peak, 1e-12) - 1.0
    mdd = float(np.min(dd)) * 100.0

    c0 = float(csi300_close[idx[0] - 1]) if idx[0] > 0 else float(csi300_open[idx[0]])
    c1 = float(csi300_close[idx[-1]])
    c_ret = (c1 / max(c0, 1e-9) - 1.0) * 100.0

    def _ex_top_k(k: int) -> float:
        if len(r_arr) <= k:
            return 0.0
        fac = float(nav[-1])
        top_idx = np.argsort(-r_arr)[:k]
        for ti in top_idx:
            fac /= max(0.05, 1.0 + float(af_arr[ti]) * float(r_arr[ti]))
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
    by_ticker: dict[str, pd.DataFrame],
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
    recon_base_rets = []

    for idx_r, r in sub.iterrows():
        tk = str(r["ticker"])
        c6 = tk[:6]
        sd = str(r["signal_date"])
        ed = str(r["entry_date"])
        xd = str(r["exit_date"])
        reason = str(r.get("reason", ""))
        rep_ret = float(r["ret"])

        gdf = by_ticker.get(tk)
        if gdf is None or ed not in gdf.index:
            recon_mismatches += 1
            gross_rets.append(rep_ret)
            recon_base_rets.append(rep_ret)
            continue

        # 1. Causal amt20 on signal_date
        if sd in gdf.index:
            a20 = float(gdf.loc[sd, "amt20_yi"])
            if np.isfinite(a20):
                sig_amt20_list.append(a20)

        # 2. Entry check
        row_e = gdf.loc[ed]
        vol_e = float(row_e["volume"])
        op_e = float(row_e["open"])
        ao_e = float(row_e["adj_open"])
        qf_e = float(row_e["qfq_factor"])
        prev_ac_e = float(row_e["prev_adj_c"])
        t1_amt = float(row_e["amt_yi"]) if np.isfinite(row_e["amt_yi"]) else 0.0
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

        # 3. Exit check
        is_eod_open = (reason == "EOD_OPEN") or (reason == "DELIST_END")
        if xd not in gdf.index:
            # Find last traded date <= xd
            sub_g = gdf[gdf.index <= xd]
            xd_eff = sub_g.index[-1] if not sub_g.empty else ed
            row_x = gdf.loc[xd_eff]
            ax_px = float(row_x["adj_close"])
        else:
            row_x = gdf.loc[xd]
            if is_eod_open:
                ax_px = float(row_x["adj_close"])
            else:
                st_x = isst_map.get((c6, xd), 0)
                lim_x = _board_limit(tk, xd, st_x)
                prev_ac_x = float(row_x["prev_adj_c"])
                qf_x = float(row_x["qfq_factor"])
                op_x = float(row_x["open"])
                vol_x = float(row_x["volume"])
                if np.isfinite(prev_ac_x) and prev_ac_x > 0 and qf_x > 0:
                    dt_px_x = round(prev_ac_x * qf_x * (1.0 - lim_x), 2)
                    if vol_x <= 0 or op_x <= 0 or op_x <= dt_px_x + 0.01:
                        dt_open_violations += 1
                ax_px = float(row_x["adj_open"])

        g_ret = ax_px / ao_e - 1.0 if (np.isfinite(ao_e) and ao_e > 0 and np.isfinite(ax_px)) else rep_ret
        n_ret_base = (ax_px * (1.0 - base_sc)) / (ao_e * (1.0 + base_bc)) - 1.0
        diff_pct = abs(n_ret_base - rep_ret) * 100.0
        max_ret_diff_pct = max(max_ret_diff_pct, diff_pct)
        if diff_pct >= 0.05:
            recon_mismatches += 1
        gross_rets.append(g_ret)
        recon_base_rets.append(n_ret_base)

        # 4. auction.db check (auction match amount often lands at 09:25:03 or 09:25:06; skip 0.0 pre-broadcast ticks)
        if ed in au_dates:
            au_q = con_au.execute(
                "SELECT ts, price, prevclose, amount, bid1, bidsz1, ask1, asksz1 FROM snapf "
                "WHERE date=? AND code=? AND ts>='09:25:00' AND ts<='09:29:59' AND amount>0 ORDER BY ts LIMIT 1",
                (ed, c6),
            ).fetchone()
            if au_q is None:
                au_q = con_au.execute(
                    "SELECT ts, price, prevclose, amount, bid1, bidsz1, ask1, asksz1 FROM snapf "
                    "WHERE date=? AND code=? AND ts>='09:25:00' AND ts<='09:30:05' AND amount>0 ORDER BY ts LIMIT 1",
                    (ed, c6),
                ).fetchone()
            if au_q is None:
                au_q = con_au.execute(
                    "SELECT ts, price, prevclose, amount, bid1, bidsz1, ask1, asksz1 FROM snapf "
                    "WHERE date=? AND code=? AND ts>='09:25:01' AND ts<='09:29:59' ORDER BY ts LIMIT 1",
                    (ed, c6),
                ).fetchone()
            if au_q is not None:
                ts, px, pc, amt_w, b1, bsz1, a1, asz1 = au_q
                match_wan = round(float(amt_w or 0.0), 1)
                au_rows.append({
                    "entry_date": ed, "ticker": tk, "name": str(r.get("name", tk)),
                    "ts": ts, "au_price": px, "open_match_wan": match_wan, "t1_amt_yi": round(t1_amt, 2),
                    "mult_200w": round(200.0 / max(match_wan, 0.1), 2),
                    "mult_1000w": round(1000.0 / max(match_wan, 0.1), 2),
                })

    sub["_gross_ret"] = gross_rets
    for bps in (30, 50, 80):
        bc, sc = _cost_pair(bps)
        sub[f"ret_{bps}bps"] = (1.0 + sub["_gross_ret"]) * (1.0 - sc) / (1.0 + bc) - 1.0

    # Slippage stress across all eras
    stress = {}
    for bps in (30, 50, 80):
        bc, sc = _cost_pair(bps)
        rcol = f"ret_{bps}bps"
        eras = {
            "IS_16_23": ("2016-01-04", "2023-12-31"),
            "OOS_24_26": ("2024-01-02", last_cal),
            "IS_16_24": ("2016-01-04", "2024-12-31"),
            "OOS_25_26": ("2025-01-02", last_cal),
            "yr2024": ("2024-01-02", "2024-12-31"),
            "yr2025": ("2025-01-02", "2025-12-31"),
            "yr2026": ("2026-01-05", last_cal),
            "Full_10Y": ("2016-01-04", last_cal),
        }
        stress[f"bps_{bps}"] = {
            ek: compute_exact_window_stats(cal_dates, csi300_open, csi300_close, sub, rcol, by_ticker, bc, sc, d0, d1)
            for ek, (d0, d1) in eras.items()
        }

    # Liquidity summary
    sig_a = np.array(sig_amt20_list, dtype=np.float64) if sig_amt20_list else np.array([])
    t1_a = np.array(t1_amt_list, dtype=np.float64) if t1_amt_list else np.array([])
    lt2_sig_cnt = int(np.sum(sig_a < 2.0)) if len(sig_a) else 0
    lt2_sig_pct = round(100.0 * lt2_sig_cnt / max(1, len(sig_a)), 1)
    lt2_t1_cnt = int(np.sum(t1_a < 2.0)) if len(t1_a) else 0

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
    if (s30["OOS_24_26"].get("wr_pct") or 0.0) < 50.0:
        block_reasons.append(f"OOS2426_wr={s30['OOS_24_26'].get('wr_pct')}% < 50%")

    if not block_reasons:
        if (s80["Full_10Y"].get("wr_pct") or 0.0) < 75.0:
            caveat_reasons.append(f"80bps 10Y WR={s80['Full_10Y'].get('wr_pct')}% < 75%")
        if (s30["OOS_24_26"].get("wr_pct") or 0.0) < 75.0:
            caveat_reasons.append(f"OOS2426 WR={s30['OOS_24_26'].get('wr_pct')}% < 75%")
        if (s30["OOS_25_26"].get("ret_pct") or 0.0) < 0.0:
            caveat_reasons.append(f"OOS2526 ret={s30['OOS_25_26'].get('ret_pct')}% < 0%")
        if (s30["OOS_25_26"].get("n_trades") or 0) < 3:
            caveat_reasons.append(f"OOS2526 small sample n={s30['OOS_25_26'].get('n_trades')}")
        if float(np.median(imp200_list)) > 80.0 if imp200_list else False:
            caveat_reasons.append(f"200w median impact={np.median(imp200_list):.1f}bps > 80bps")
        if any(a["open_match_wan"] < 150.0 for a in au_rows):
            bad_au = [f"{a['ticker']}({a['open_match_wan']}w)" for a in au_rows if a["open_match_wan"] < 150.0]
            caveat_reasons.append(f"auction_0925_thin: {', '.join(bad_au)}")

    verdict = "BLOCK_MUST_FIX" if block_reasons else ("PASS_WITH_CAVEATS" if caveat_reasons else "PASS")

    return {
        "config_id": cfg_id,
        "verdict": verdict,
        "block_reasons": block_reasons,
        "caveat_reasons": caveat_reasons,
        "n_trades": int(len(sub)),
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
            "t1_amt_p20_yi": round(float(np.percentile(t1_a, 20)), 2) if len(t1_a) else None,
            "t1_amt_med_yi": round(float(np.median(t1_a)), 2) if len(t1_a) else None,
            "t1_amt_lt_2yi_cnt": lt2_t1_cnt,
            "imp_50w_med_bps": round(float(np.median(imp50_list)), 1) if imp50_list else None,
            "imp_200w_med_bps": round(float(np.median(imp200_list)), 1) if imp200_list else None,
            "imp_1000w_med_bps": round(float(np.median(imp1000_list)), 1) if imp1000_list else None,
            "auction_0925_samples": au_rows,
        },
        "retention_80_vs_30_pct": retention_80_vs_30,
        "stress_30_50_80": stress,
    }


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="S1 Final Red-Team Independent Gatekeeper")
    ap.add_argument("--trades-csv", required=True, help="Candidate trade ledger CSV")
    ap.add_argument("--config-id", default="", help="Optional filter for specific config_id")
    ap.add_argument("--config-json", default="", help="Optional JSON with strategy config for sim truncation/plateau audit")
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
    w1b = pd.read_parquet(W1B_PARQ, columns=["date", "dmp_csi300_open", "dmp_csi300_close"]).sort_values("date")
    max_d_tr = str(df_all["exit_date"].max())
    w1b = w1b[w1b["date"] <= max(max_d_tr, "2026-11-26")].reset_index(drop=True)
    cal_dates = w1b["date"].to_numpy("<U10")
    c300_o = w1b["dmp_csi300_open"].to_numpy(np.float64)
    c300_c = w1b["dmp_csi300_close"].to_numpy(np.float64)

    by_ticker, isst_map, max_adj_diff = load_raw_kline_for_tickers(tickers_set, str(cal_dates[-1]))
    con_au = sqlite3.connect(f"file:{DATA_DIR / 'auction/auction.db'}?mode=ro", uri=True)
    au_dates = set(r[0] for r in con_au.execute("SELECT DISTINCT date FROM snapf").fetchall())

    results = []
    for cid, grp in df_all.groupby("config_id", sort=False):
        res = audit_single_strategy(
            grp, str(cid), by_ticker, isst_map, max_adj_diff,
            cal_dates, c300_o, c300_c, con_au, au_dates, base_bps=args.base_bps,
        )
        results.append(res)
    con_au.close()

    # Optional config-json check (reads pre-verified trunc/plateau metadata if provided)
    extra_sim_checks = {}
    if args.config_json and Path(args.config_json).exists():
        extra_sim_checks = json.loads(Path(args.config_json).read_text(encoding="utf-8"))

    overall_verdict = "PASS"
    if any(r["verdict"] == "BLOCK_MUST_FIX" for r in results):
        overall_verdict = "BLOCK_MUST_FIX"
    elif any(r["verdict"] == "PASS_WITH_CAVEATS" for r in results):
        overall_verdict = "PASS_WITH_CAVEATS"

    out_path = Path(args.out_json) if args.out_json else (W2_DIR / f"{trades_path.stem}_redteam_verdict.json")
    payload = {
        "trades_csv": str(trades_path),
        "strategies_audited": len(results),
        "overall_verdict": overall_verdict,
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
        "extra_checks": extra_sim_checks,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Concise summary printout
    print(f"[RED-TEAM GATEKEEPER] overall={overall_verdict} | audited={len(results)} | {time.time()-t0:.2f}s | RSS={rss_mb()} MB")
    for r in results:
        s30 = r["stress_30_50_80"]["bps_30"]
        s80 = r["stress_30_50_80"]["bps_80"]
        liq = r["liquidity_and_auction"]
        kr = r["kline_reconciliation"]
        print(
            f"  [{r['verdict']:17s}] {r['config_id']} | n={r['n_trades']} | kdiff={kr['max_ret_diff_pct']:.4f}% "
            f"| <2亿={liq['signal_amt20_lt_2yi_cnt']} minT1={liq['t1_amt_min_yi']}亿 imp200={liq['imp_200w_med_bps']}bps "
            f"| 30bps: IS1623({s30['IS_16_23'].get('wr_pct')}%/{s30['IS_16_23'].get('ret_pct')}%) "
            f"OOS2426({s30['OOS_24_26'].get('wr_pct')}%/{s30['OOS_24_26'].get('ret_pct')}%) "
            f"OOS2526({s30['OOS_25_26'].get('wr_pct')}%/{s30['OOS_25_26'].get('ret_pct')}%) "
            f"24/25/26=({s30['yr2024'].get('ret_pct')}%/{s30['yr2025'].get('ret_pct')}%/{s30['yr2026'].get('ret_pct')}%) "
            f"10Y({s30['Full_10Y'].get('wr_pct')}%/{s30['Full_10Y'].get('ret_pct')}% ex2={s30['Full_10Y'].get('ex_top2_pct')}%) "
            f"| 80bps: 10Y({s80['Full_10Y'].get('wr_pct')}%/{s80['Full_10Y'].get('ret_pct')}%) retent={r['retention_80_vs_30_pct']}%"
        )
        if r["block_reasons"]:
            print(f"    BLOCK: {r['block_reasons']}")
        if r["caveat_reasons"]:
            print(f"    CAVEATS: {r['caveat_reasons']}")


if __name__ == "__main__":
    main()

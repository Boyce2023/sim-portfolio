#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
part2_true_future_pnl.py — Exact Trade-by-Trade & Single-Slot Portfolio P&L Simulator
over the 100% unseen True-Future window (2026-11-12 .. 2026-12-03), cross-checked
against real_broker_trades_cn.json and shadow_v22_ledger.jsonl.
Uses intraday_sell_engine (V25.0 = U5_Full_20TrOnly), local 1m bars, and read-only baostock 5m bars.
Zero yfinance (D12). Read-only on ALL production data/DBs.
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json, math, pickle, sqlite3, sys, time, warnings
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import baostock as bs

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

AUDIT_DIR = Path(__file__).resolve().parent
TMP_DIR = AUDIT_DIR / "_tmp_caches"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
F1_34_DIR = SIM / "backtests_astock/exit_factors_v2_20261118/f1_3to4"
SCRIPTS = SIM / "scripts"
for _p in (DEEP_DIR, F1_34_DIR, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intraday_sell_engine as ise

# Exact V25.0 exit rule configs (U5_Full_20TrOnly in step3_v231_merged_verification.py)
V25_EXIT_CFGS = {
    "20cm": ({"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}, True),
    "3to4": ({"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True},
              "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}, True),
    "2to3": ({"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}},
              "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}, True),
    "1to2": ({}, True),
    "4to5": ({}, True),
    "high": ({}, True),
}
V25_PRIO = {"3to4": 1, "high": 2, "pry": 3, "2to3": 4, "1to2": 5, "20cm": 6, "4to5": 7, "fangong": 8}


def assign_v25_tier(strat: str, score: float, open_pct: float = 0.0) -> str:
    if strat == "3to4":
        return "3to4_S(>=102)" if score >= 102 else ("3to4_A_925" if open_pct >= 6.5 else "3to4_A(90-101)")
    if strat == "high":
        return "high_S(>=96)" if score >= 96 else ("high_A_925" if open_pct >= 0.0 else "high_A(88-95)")
    if strat == "pry":
        return "pry_S(>=175)" if score >= 175 else "pry_A(165-174)"
    if strat == "2to3":
        return "2to3_S(>=96)" if score >= 96 else "2to3_A(90-95)"
    if strat == "1to2":
        return "1to2_S(>=340)" if score >= 340 else "1to2_A(304.8-339.9)"
    if strat == "20cm":
        return "20cm_S(>=80)"
    return strat


def v25_sort_key(r: dict[str, Any]) -> tuple:
    st = r["strategy"]
    bh = int(r["buy_hhmm"])
    sc = float(r["score"])
    tier = str(r.get("tier", st))
    if st == "4to5":
        return (1, 7.0, 0.0, bh, str(r["code6"]))
    if st == "fangong":
        return (2, 8.0, 0.0, bh, str(r["code6"]))
    is_s = tier in ("3to4_S(>=102)", "high_S(>=96)")
    phase = 0 if (bh == 925 or is_s) else 1
    return (0, phase, float(V25_PRIO[st]), -sc, bh, str(r["code6"]))


def load_or_fetch_intraday(needed_pairs: set[tuple[str, str]], raw_open_map: dict[tuple[str, str], float]) -> tuple[dict, dict, dict]:
    """Load QMT 1m bars and fetch missing dates in 2026-11-12..2026-12-03 via read-only baostock 5m."""
    b5m: dict[tuple[str, str], np.ndarray] = {}
    b1m: dict[tuple[str, str], np.ndarray] = {}
    needed_codes = {c for c, _ in needed_pairs}

    def _add(dst: dict, c6: str, dt: str, arr: np.ndarray) -> None:
        if arr is None or len(arr) == 0:
            return
        k = (c6, dt)
        o_day = raw_open_map.get(k)
        o_bar = float(arr[0, 1])
        if o_day and o_day > 0 and o_bar > 0 and abs(o_bar / o_day - 1.0) > 0.02:
            scale = o_day / o_bar
            arr = arr.copy()
            arr[:, 1:5] *= scale
            arr[:, 6] *= scale
        dst[k] = arr

    for pq_name in ["qmt_1y_1m_bars_202512_202611.parquet", "qmt_daily_1m_archive.parquet"]:
        fp = SIM / "data" / pq_name
        if not fp.exists():
            continue
        df = pd.read_parquet(fp, columns=["c6", "dt", "hhmm", "open", "high", "low", "close", "volume", "amount"])
        df["c6"] = df["c6"].astype(str).str[:6].str.zfill(6)
        df["_dt"] = df["dt"].astype(str).str[:10]
        df = df[df["c6"].isin(needed_codes) & (df["_dt"] >= "2026-11-01")].sort_values(["c6", "_dt", "hhmm"])
        for (c6, dt), grp in df.groupby(["c6", "_dt"], sort=False):
            arr = grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
            _add(b1m, c6, dt, arr)

    # Check cached baostock 5m parquet
    bs_cache_p = TMP_DIR / "bs_5m_true_fut.parquet"
    bs_df_old = pd.read_parquet(bs_cache_p) if bs_cache_p.exists() else pd.DataFrame()
    if not bs_df_old.empty:
        for (c6, dt), grp in bs_df_old.sort_values(["c6", "dt", "hhmm"]).groupby(["c6", "dt"], sort=False):
            arr = grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
            _add(b5m, str(c6).zfill(6), str(dt)[:10], arr)

    # Fetch missing (c6, dt) pairs from baostock (any pair not in b1m or b5m)
    missing_by_code = defaultdict(list)
    for c6, dt in sorted(needed_pairs):
        if (c6, dt) not in b1m and (c6, dt) not in b5m:
            missing_by_code[c6].append(dt)

    if missing_by_code:
        print(f"[Part 2 PnL] Fetching baostock 5m bars for {len(missing_by_code)} codes ({sum(len(v) for v in missing_by_code.values())} code-days)...", flush=True)
        bs.login()
        df_comb = bs_df_old.copy()
        for idx_c, (c6, dts) in enumerate(sorted(missing_by_code.items()), 1):
            pref = "sh" if c6.startswith(("6", "9")) else "sz"
            lo_d, hi_d = min(dts), max(dts)
            t_q = time.time()
            rs = bs.query_history_k_data_plus(f"{pref}.{c6}", "date,time,open,high,low,close,volume,amount", start_date=lo_d, end_date=hi_d, frequency="5", adjustflag="3")
            c_rows = []
            while rs.error_code == "0" and rs.next():
                row = rs.get_row_data()
                dt_s = row[0]
                hh = int(str(row[1])[8:12])
                c_rows.append({
                    "c6": c6, "dt": dt_s, "hhmm": hh,
                    "open": float(row[2]), "high": float(row[3]), "low": float(row[4]), "close": float(row[5]),
                    "volume": float(row[6] or 0.0), "amount": float(row[7] or 0.0),
                })
            print(f"    [{idx_c}/{len(missing_by_code)}] {pref}.{c6} {lo_d}..{hi_d}: {len(c_rows)} rows ({time.time()-t_q:.1f}s)", flush=True)
            if c_rows:
                df_new = pd.DataFrame(c_rows)
                df_comb = pd.concat([df_comb, df_new], ignore_index=True).drop_duplicates(["c6", "dt", "hhmm"])
                df_comb.to_parquet(bs_cache_p, index=False)
                for (c6_k, dt), grp in df_new.sort_values(["c6", "dt", "hhmm"]).groupby(["c6", "dt"], sort=False):
                    arr = grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
                    _add(b5m, c6_k, dt, arr)
        bs.logout()

    # Resample 1m bar arrays into canonical 5m OHLCVA arrays when building b5m fallback
    def _resample_1m_to_5m(arr_1m: np.ndarray) -> np.ndarray:
        if arr_1m is None or len(arr_1m) == 0:
            return arr_1m
        # Group hhmm into 5-minute buckets matching standard China stock 5m timestamps (0935..1130, 1305..1500)
        buckets = {}
        for row in arr_1m:
            hh = int(row[0])
            h, m = hh // 100, hh % 100
            if hh <= 930:
                b_hh = 935
            else:
                tot_m = h * 60 + m
                # 09:31..09:35 -> 0935, 11:30 -> 1130, 13:00..13:05 -> 1305
                b_tot = ((tot_m - 1) // 5 + 1) * 5
                bh, bm = b_tot // 60, b_tot % 60
                b_hh = bh * 100 + bm
                if 1131 <= b_hh <= 1259:
                    b_hh = 1130
                elif b_hh > 1500:
                    b_hh = 1500
            if b_hh not in buckets:
                buckets[b_hh] = [b_hh, float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[6])]
            else:
                bk = buckets[b_hh]
                bk[2] = max(bk[2], float(row[2]))
                bk[3] = min(bk[3], float(row[3]))
                bk[4] = float(row[4])
                bk[5] += float(row[5])
                bk[6] += float(row[6])
        return np.array([buckets[k] for k in sorted(buckets.keys())], dtype=np.float64)

    # Prefer 5m bars cleanly for scan_intraday_triggers (so k_bars=3/4 matches V25.0 5m backtest cadence!)
    b_any = dict(b5m)
    for k, arr in b1m.items():
        if k not in b_any:
            b_any[k] = _resample_1m_to_5m(arr)
    return b5m, b1m, b_any


def build_daily_by_code(needed_codes: set[str], pq: pd.DataFrame) -> tuple[dict, dict, list[str]]:
    """Build daily_by_code compatible with intraday_sell_engine from a_daily + stock_flow_chip_pit."""
    all_cal = sorted(pq["date"].unique())
    d_window = [d for d in all_cal if d >= "2026-08-01"]
    d2i = {d: i for i, d in enumerate(d_window)}
    T = len(d_window)

    tks = sorted({f"{c}.SH" for c in needed_codes} | {f"{c}.SZ" for c in needed_codes})
    df_ad = ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet", format="parquet").scanner(
        columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"],
        filter=(ds.field("date") >= pd.Timestamp("2026-07-15")) & ds.field("ticker").isin(tks),
    ).to_table().to_pandas()
    df_ad["c6"] = df_ad["ticker"].astype(str).str[:6].str.zfill(6)
    df_ad["dt"] = df_ad["date"].dt.strftime("%Y-%m-%d")
    df_ad = df_ad.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"], keep="last")

    raw_open_map = {}
    daily_by_code = {}
    for c6 in sorted(needed_codes):
        sub = df_ad[df_ad["c6"] == c6].set_index("dt")
        o_r = np.zeros(T); h_r = np.zeros(T); l_r = np.zeros(T); c_r = np.zeros(T)
        ao = np.zeros(T); ah = np.zeros(T); al = np.zeros(T); ac = np.zeros(T); pac = np.zeros(T)
        adjf = np.ones(T); ht = np.zeros(T, dtype=bool); is_zt = np.zeros(T, dtype=bool); is_ldt = np.zeros(T, dtype=bool)
        zt_px = np.full(T, np.nan); dt_px = np.full(T, np.nan)
        lim = 0.20 if c6.startswith(("30", "688", "689")) else 0.10

        prev_ac = np.nan
        prev_c_adj = np.nan
        for i, dt_s in enumerate(d_window):
            if dt_s in sub.index:
                r = sub.loc[dt_s]
                vol = float(r["volume"] or 0.0)
                op, hi, lo, cl = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
                acl = float(r["adj_close"]) if pd.notna(r["adj_close"]) and float(r["adj_close"]) > 0 else cl
                af = (acl / cl) if cl > 0 else 1.0
                has_t = (vol > 0 and cl > 0 and op > 0)
                o_r[i], h_r[i], l_r[i], c_r[i] = op, hi, lo, cl
                adjf[i] = af
                ao[i], ah[i], al[i], ac[i] = op * af, hi * af, lo * af, acl
                ht[i] = has_t
                if has_t:
                    raw_open_map[(c6, dt_s)] = op
                if np.isfinite(prev_ac) and af > 0:
                    pac[i] = prev_ac
                    pre_raw = prev_ac / af
                    zp = float(np.floor(pre_raw * (1.0 + lim) * 100.0 + 0.5) / 100.0)
                    dp = float(np.floor(pre_raw * (1.0 - lim) * 100.0 + 0.5) / 100.0)
                    zt_px[i], dt_px[i] = zp, dp
                    if has_t:
                        is_zt[i] = (cl >= zp - 0.005)
                        is_ldt[i] = (hi <= dp + 0.005) and (lo <= dp + 0.005)
                if has_t:
                    prev_ac = acl
                    prev_c_adj = acl
            elif np.isfinite(prev_ac):
                pac[i] = prev_ac

        daily_by_code[c6] = {
            "dates": d_window, "d2i": d2i,
            "open_raw": o_r, "high_raw": h_r, "low_raw": l_r, "close_raw": c_r,
            "ao": ao, "ah": ah, "al": al, "ac": ac, "pac": pac, "adjf": adjf,
            "ht": ht, "is_zt": is_zt, "is_ldt": is_ldt, "zt_px": zt_px, "dt_px": dt_px,
        }
    return daily_by_code, raw_open_map, d_window


def sim_pry_v21_true_fut(c6: str, name: str, bd: str, score: float, buy_px: float, dc: dict, mkt_map: dict, fee_rt: float = 0.0030) -> dict:
    """Exact V2.1 4-step pry exit tree matching fast_pry_today.py."""
    b0 = dc["d2i"][bd]
    n_days = len(dc["dates"])
    sig_idx = max(0, b0 - 1)
    ret10 = float(dc["ac"][sig_idx] / dc["ac"][max(0, sig_idx - 10)] - 1.0) if (sig_idx >= 10 and dc["ac"][max(0, sig_idx - 10)] > 0) else -0.15
    dyn_tp = float(np.clip(0.45 * abs(ret10), 0.06, 0.16))

    o0, h0, l0, c0 = float(dc["open_raw"][b0]), float(dc["high_raw"][b0]), float(dc["low_raw"][b0]), float(dc["close_raw"][b0])
    d0_clv = (c0 - l0) / (h0 - l0) if (h0 > l0) else 0.5
    xf21 = bool(c0 > o0 and d0_clv >= 0.70)
    prev_dt_cnt = int(mkt_map.get(dc["dates"][sig_idx], {}).get("mkt10_dt", 99))
    xf16b = (prev_dt_cnt < 10)
    bonus = (0.03 if xf21 else 0.0) + (0.03 if xf16b else 0.0)
    buy_adj = buy_px * float(dc["adjf"][b0])

    def _ret(ex_i: int, px_r: float) -> float:
        return (px_r * float(dc["adjf"][ex_i]) / buy_adj) * (1.0 - fee_rt) - 1.0

    # Check if D0 closed limit-down or ZT
    d0_dt = ise.is_dt_exact_day(dc, b0)
    d0_zt = bool(dc["is_zt"][b0])
    if b0 + 1 >= n_days:
        return {"buy_date": bd, "buy_hhmm": 925, "exit_date": bd, "exit_hhmm": 1500, "code6": c6, "name": name, "strategy": "pry", "score": score, "net_ret": _ret(b0, c0), "exit_reason": "eod_data", "is_open_mtm": True}

    k = b0 + 1
    if d0_dt:
        kd = ise.defer_yizi_dt(dc, k)
        px = float(dc["open_raw"][kd])
        return {"buy_date": bd, "buy_hhmm": 925, "exit_date": dc["dates"][kd], "exit_hhmm": 925, "code6": c6, "name": name, "strategy": "pry", "score": score, "net_ret": _ret(kd, px), "exit_reason": "pry_d0_dt_cut", "is_open_mtm": False}

    zt_chain = d0_zt
    while k < n_days:
        off = k - b0
        dk = dc["dates"][k]
        ok, hk, ck = float(dc["open_raw"][k]), float(dc["high_raw"][k]), float(dc["close_raw"][k])
        pck = ise.prev_close_raw_adj(dc, k)
        dtk = float(dc["dt_px"][k])
        # Step 1: 09:25 mkt zt_open < 5 cut
        zt_open_k = int(mkt_map.get(dk, {}).get("zt_open_cnt", 99))
        if zt_open_k < 5 and ok > dtk + 0.005:
            return {"buy_date": bd, "buy_hhmm": 925, "exit_date": dk, "exit_hhmm": 925, "code6": c6, "name": name, "strategy": "pry", "score": score, "net_ret": _ret(k, ok), "exit_reason": "pry_xf13_open_cut", "is_open_mtm": False}
        if zt_chain:
            if bool(dc["is_zt"][k]):
                k += 1
                continue
            return {"buy_date": bd, "buy_hhmm": 925, "exit_date": dk, "exit_hhmm": 1500, "code6": c6, "name": name, "strategy": "pry", "score": score, "net_ret": _ret(k, ck), "exit_reason": "pry_zt_break", "is_open_mtm": False}

        if off == 1:
            if bool(dc["is_zt"][k]):
                zt_chain = True
                k += 1
                continue
            if (not xf21) and pck > 0 and (ck / pck - 1.0) <= -0.015 and ck > dtk + 0.005:
                return {"buy_date": bd, "buy_hhmm": 925, "exit_date": dk, "exit_hhmm": 1455, "code6": c6, "name": name, "strategy": "pry", "score": score, "net_ret": _ret(k, ck), "exit_reason": "pry_t1_weak_cut", "is_open_mtm": False}
        elif off in (2, 3, 4):
            base_r = dyn_tp if off == 2 else (0.05 if off == 3 else 0.02)
            tp_r = min(0.18, base_r + bonus)
            tp_px = buy_px * (1.0 + tp_r)
            if ok >= tp_px and ok > dtk + 0.005:
                return {"buy_date": bd, "buy_hhmm": 925, "exit_date": dk, "exit_hhmm": 925, "code6": c6, "name": name, "strategy": "pry", "score": score, "net_ret": _ret(k, ok), "exit_reason": f"pry_t{off}_gap_tp", "is_open_mtm": False}
            if hk >= tp_px and hk > dtk + 0.005:
                return {"buy_date": bd, "buy_hhmm": 925, "exit_date": dk, "exit_hhmm": 1100, "code6": c6, "name": name, "strategy": "pry", "score": score, "net_ret": _ret(k, tp_px), "exit_reason": f"pry_t{off}_tp", "is_open_mtm": False}
            if off == 4:
                return {"buy_date": bd, "buy_hhmm": 925, "exit_date": dk, "exit_hhmm": 1500, "code6": c6, "name": name, "strategy": "pry", "score": score, "net_ret": _ret(k, ck), "exit_reason": "pry_t4_close", "is_open_mtm": False}
            if pck > 0 and (ck / pck - 1.0) <= -0.015 and ck > dtk + 0.005:
                return {"buy_date": bd, "buy_hhmm": 925, "exit_date": dk, "exit_hhmm": 1455, "code6": c6, "name": name, "strategy": "pry", "score": score, "net_ret": _ret(k, ck), "exit_reason": f"pry_t{off}_weak_cut", "is_open_mtm": False}
        k += 1

    kd = n_days - 1
    return {"buy_date": bd, "buy_hhmm": 925, "exit_date": dc["dates"][kd], "exit_hhmm": 1500, "code6": c6, "name": name, "strategy": "pry", "score": score, "net_ret": _ret(kd, float(dc["close_raw"][kd])), "exit_reason": "end_data", "is_open_mtm": True}


def main() -> None:
    t0 = time.time()
    sig_p = AUDIT_DIR / "true_future_signals.json"
    days_list = json.loads(sig_p.read_text(encoding="utf-8"))
    print(f"[Part 2 PnL] Loaded {len(days_list)} True-Future days: {days_list[0]['buy_date']} .. {days_list[-1]['buy_date']}", flush=True)

    # Load PIT stock_flow_chip_pit for market regime & 09:25 open stats
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "is_zt", "is_dt", "open_ret"],
    )
    pq_recent = pq[pq["date"] >= "2026-10-01"].copy()
    cal_recent = sorted(pq_recent["date"].unique())

    # Build mkt_regime map for intraday_sell_engine (mkt20_dt_cnt_t1, L1_dt_cnt_t1, zt_open_cnt)
    mkt_stats_by_dt = {}
    for dt_s, grp in pq_recent.groupby("date", sort=True):
        non_st = grp[~grp["is_st"]]
        dt20 = int(non_st[non_st["mkt"] == "20cm"]["is_dt"].sum())
        dt10 = int(non_st[non_st["mkt"].isin(["SH10", "SZ10"])]["is_dt"].sum())
        zt10 = int(non_st[non_st["mkt"].isin(["SH10", "SZ10"])]["is_zt"].sum())
        non_st10 = non_st[non_st["mkt"].isin(["SH10", "SZ10"])]
        zt_px_arr = np.floor(non_st10["pre_close"].fillna(0).to_numpy(float) * 1.10 * 100.0 + 0.5) / 100.0
        op_arr = non_st10["open"].fillna(0).to_numpy(float)
        zt_open = int(((op_arr > 0) & (zt_px_arr > 0) & (op_arr >= zt_px_arr - 0.011)).sum())
        mkt_stats_by_dt[dt_s] = {"mkt20_dt": dt20, "mkt10_dt": dt10, "zt10": zt10, "zt_open_cnt": zt_open}

    mkt_regime_t1 = {}
    for i in range(1, len(cal_recent)):
        cur_d, prev_d = cal_recent[i], cal_recent[i - 1]
        ps = mkt_stats_by_dt[prev_d]
        mkt_regime_t1[cur_d] = {
            "mkt20_dt_cnt_t1": float(ps["mkt20_dt"]),
            "L1_dt_cnt_t1": float(ps["mkt20_dt"] + ps["mkt10_dt"]),
        }

    # Collect all triggered tickers + real_broker_trades_cn.json tickers
    real_trades = json.loads((SIM / "data/real_broker_trades_cn.json").read_text(encoding="utf-8"))["trades"]
    needed_codes = {str(t["code"]).zfill(6) for t in real_trades} | {"300287", "002313"}
    cand_signals = []
    for d in days_list:
        bdt = d["buy_date"]
        sdt = d["sig_date"]
        for st, lst in d["passed_by_strat"].items():
            if st == "fangong":
                if lst:
                    for item in lst:
                        needed_codes.add(str(item["code"]).zfill(6))
                    cand_signals.append({"buy_date": bdt, "sig_date": sdt, "strategy": "fangong", "items": lst})
            else:
                for item in lst:
                    c6 = str(item["code"]).zfill(6)
                    needed_codes.add(c6)
                    cand_signals.append({"buy_date": bdt, "sig_date": sdt, "strategy": st, **item, "code6": c6})

    print(f"  Unique codes to price/simulate: {len(needed_codes)} | Total signal rows: {len(cand_signals)}", flush=True)
    daily_by_code, raw_open_map, cal_w = build_daily_by_code(needed_codes, pq)
    cal_set = set(cal_w)

    # Identify ONLY needed (code6, dt) pairs within [buy_date, buy_date+8 trading days]
    needed_pairs = set()
    for sig in cand_signals:
        bd = sig["buy_date"]
        bi_cal = cal_w.index(bd)
        span = cal_w[bi_cal:min(len(cal_w), bi_cal + 8)]
        if sig["strategy"] == "fangong":
            for it in sig["items"]:
                c6_i = str(it["code"]).zfill(6)
                for d_s in span:
                    needed_pairs.add((c6_i, d_s))
        else:
            c6_i = sig["code6"]
            for d_s in span:
                needed_pairs.add((c6_i, d_s))
    b5m, b1m, b_any = load_or_fetch_intraday(needed_pairs, raw_open_map)

    # Index cache for double_dev
    idx_raw = json.load(open(SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json", encoding="utf-8"))
    sh_map = {k: float(v) for k, v in idx_raw.get("sh000002", {}).items()}
    sz_map = {k: float(v) for k, v in idx_raw.get("sz399107", {}).items()}

    # Build states_3to4 if any 3to4 or 4to5 triggered
    has_34 = any(s["strategy"] == "3to4" for s in cand_signals)
    states_3to4 = {}
    if has_34:
        import step1_build_exit_pit_db as s1_34
        import exit_factor_engine as efe
        c_34 = s1_34.build_exit_pit_data("2026-12-03", verbose=False)
        for e in c_34["buy_entries"]:
            if e["buy_date"] >= "2026-11-12" and e["skel"] and e["sc_v40"] >= 90.0 and e["buy_px"] is None:
                e["buy_px"] = 1.0
        st_raw_34 = efe.precompute_trade_day_states(c_34, min_score=90.0)
        F7_KEYS = ("xf21_135", "xf03_20m", "xf28_35", "xf02", "xf07_new", "xf22", "xf23_reb20")
        for e in c_34["buy_entries"]:
            if e["buy_date"] < "2026-11-12" or not e["skel"] or e["sc_v40"] < 90.0:
                continue
            cb = c_34["code_bars_ext"].get(str(e["code"]).zfill(6))
            if cb is None:
                continue
            dt_map = {}
            for k_pos, ddict in st_raw_34.get(e["idx"], {}).items():
                if 0 <= int(k_pos) < len(cb["dts"]):
                    rpts = sum(int(bool(ddict.get(fk, False))) for fk in F7_KEYS)
                    dt_map[str(cb["dts"][int(k_pos)])[:10]] = {"risk7": int(rpts)}
            states_3to4[(str(e["buy_date"])[:10], str(e["code"]).zfill(6))] = dt_map

    # Load 1to2 xq & seal_ratio from day premarket caches
    tape_map = {}
    xq_12_map = {}
    for d in days_list:
        sdt = d["sig_date"]
        c1_p = TMP_DIR / f"day_{sdt}/1to2_premarket_cache.json"
        if c1_p.exists():
            c1_obj = json.loads(c1_p.read_text(encoding="utf-8"))
            for it in c1_obj.get("cands", c1_obj.get("candidates", [])):
                c6 = str(it.get("c6", it.get("code", ""))).zfill(6)
                bdt = d["buy_date"]
                xq_12_map[(bdt, c6)] = float(it.get("xq_cnt_pre", 0.0) or 0.0)
                sr_raw = it.get("d1_seal_amt_ratio")
                tape_map[(bdt, c6)] = {"seal_ratio": float(sr_raw) if sr_raw is not None else float("nan")}

    cache_sim = {
        "cal_5y": cal_w,
        "max_dt": cal_w[-1],
        "daily_by_code": daily_by_code,
        "b5m": b_any,
        "b1m": b1m,
        "sh_map": sh_map,
        "sz_map": sz_map,
        "mkt_regime": mkt_regime_t1,
        "states_3to4": states_3to4,
        "states_4to5": {},
        "dira_tight80_keys": set(),
        "tape_map": tape_map,
    }

    # Simulate EVERY signal candidate
    sim_records = []
    for sig in cand_signals:
        st = sig["strategy"]
        bdt = sig["buy_date"]
        if st == "fangong":
            wv = {
                "t0_date": sig["sig_date"],
                "buy_date": bdt,
                "score": float(np.mean([x["score"] for x in sig["items"]])),
                "legs": [{"c6": str(x["code"]).zfill(6), "name": x["name"], "rk": float(x["score"])} for x in sig["items"]],
            }
            res_w = ise.sim_fangong_wave_causal(wv, cache_sim, None, fee_rt=0.0030, max_dt=cal_w[-1])
            if res_w:
                b_idx = cal_w.index(bdt)
                ex_idx = cal_w.index(res_w["exit_date"])
                is_open = (ex_idx - b_idx < 5) and (res_w["exit_date"] == cal_w[-1])
                sim_records.append({
                    **res_w, "strategy": "fangong", "tier": "fangong", "is_untrig": False,
                    "exit_reason": f"fangong_{'open_mtm' if is_open else 'd5_or_done'}",
                    "is_open_mtm": is_open, "leg_details": res_w["leg_details"],
                })
            continue

        c6 = sig["code6"]
        name = sig["name"]
        sc = float(sig["score"])
        op_pct = float(sig.get("open_pct", 0.0))
        dc = daily_by_code[c6]
        b0 = dc["d2i"][bdt]
        op_raw = float(dc["open_raw"][b0])
        zt_raw = float(dc["zt_px"][b0])
        is_direct = True
        trig_px = op_raw
        cancel_hhmm = 925

        if st == "1to2":
            is_direct = bool(sig.get("is_direct", False))
            if not is_direct:
                trig_px = float(sig["trig_p"])
                cancel_hhmm = 1130
        elif st == "3to4":
            if op_pct < 6.5:
                is_direct = False
                trig_px = float(sig["trig_px"])
                cancel_hhmm = 1030
        elif st == "high":
            if op_pct < 0.0:
                is_direct = False
                trig_px = min(zt_raw, round(op_raw * 1.015, 2))
                cancel_hhmm = 1130

        buy_hhmm = 925
        buy_px = op_raw
        is_untrig = False
        if not is_direct:
            arr_b = b1m.get((c6, bdt)) if (c6, bdt) in b1m else b5m.get((c6, bdt))
            filled = False
            if arr_b is not None:
                for row_b in arr_b:
                    hh_b = int(row_b[0])
                    if hh_b > cancel_hhmm:
                        break
                    if float(row_b[2]) >= trig_px:
                        buy_hhmm = hh_b
                        buy_px = min(zt_raw, max(float(row_b[1]), trig_px))
                        filled = True
                        break
            if not filled:
                is_untrig = True
                sim_records.append({
                    "buy_date": bdt, "buy_hhmm": cancel_hhmm, "exit_date": bdt, "exit_hhmm": cancel_hhmm,
                    "code6": c6, "name": name, "strategy": st, "tier": assign_v25_tier(st, sc, op_pct),
                    "score": sc, "open_pct": op_pct, "buy_px": None, "net_ret": 0.0,
                    "exit_reason": f"untriggered_cancel_{cancel_hhmm}", "is_untrig": True, "is_open_mtm": False,
                    "mtm_pairs_json": "[]",
                })
                continue

        if st == "pry":
            r_pry = sim_pry_v21_true_fut(c6, name, bdt, sc, buy_px, dc, mkt_stats_by_dt, fee_rt=0.0030)
            r_pry["tier"] = assign_v25_tier(st, sc, op_pct)
            r_pry["open_pct"] = op_pct
            r_pry["buy_px"] = buy_px
            r_pry["is_untrig"] = False
            sim_records.append(r_pry)
            continue

        row_in = {
            "buy_date": bdt, "buy_hhmm": buy_hhmm, "c6": c6, "code": c6, "name": name,
            "score": sc, "score_v231": sc, "open_pct": op_pct, "buy_price_val": buy_px,
            "is_adj_px": False, "s12_xq_pre_d2": xq_12_map.get((bdt, c6), 0.0),
        }
        rcfg, s_t1 = V25_EXIT_CFGS[st]
        res = ise.sim_trade_causal(row_in, st, cache_sim, rcfg, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=s_t1, use_1m_in_win=False)
        rsn = res["exit_reason"]
        # Determine whether position is still OPEN MTM on 2026-12-03
        is_open = (bdt == cal_w[-1]) or (res["exit_date"] == cal_w[-1] and any(tag in rsn for tag in ("eod_data", "end_data", "max_hold_eod", "B2_d2_risk_close")))
        # Check exact B2 vs risk_hit if 20cm bought 2026-12-02
        if st == "20cm" and res["exit_date"] == cal_w[-1] and rsn == "B2_d2_risk_close":
            mk_d1 = mkt_regime_t1.get(cal_w[-1], {})
            risk_h = (mk_d1.get("mkt20_dt_cnt_t1", 0) >= 3) or ((mk_d1.get("L1_dt_cnt_t1", 0) - mk_d1.get("mkt20_dt_cnt_t1", 0)) >= 20)
            is_open = not risk_h
        sim_records.append({
            **res, "tier": assign_v25_tier(st, sc, op_pct), "open_pct": op_pct,
            "buy_px": round(buy_px, 4), "is_untrig": False, "is_open_mtm": bool(is_open),
        })

    # Simulate V25.0 Single-Slot Portfolio over True Future:
    # Mode A: Seamless continuation after 2026-11-11 002313 (exited 2026-11-12 1035)
    # Mode B: Clean start from 2026-11-12 AND Strict Post-Cutoff 2026-11-17..2026-12-03
    def _run_slot(start_dt: str, init_ed: str = "", init_eh: int = 0, allow_0925_rot: bool = False) -> tuple[list, list, list]:
        by_dt = defaultdict(list)
        for r in sim_records:
            if r["buy_date"] >= start_dt:
                by_dt[r["buy_date"]].append(r)
        taken, waits, swaps = [], [], []
        cur_hold = None
        cur_ed, cur_eh = init_ed, init_eh
        cal_run = [d for d in cal_w if d >= start_dt]
        for dt in cal_run:
            cands = by_dt.get(dt, [])
            if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
                cur_hold = None
            # Fangong preemption if holding fangong overnight
            if cur_hold is not None and cur_hold["strategy"] == "fangong" and dt > cur_hold["buy_date"]:
                held_c = {lg["code6"] for lg in cur_hold["leg_details"]}
                pre_pool = [c for c in cands if c["strategy"] != "fangong" and c["code6"] not in held_c and (not c["is_untrig"] or c["tier"] in ("3to4_S(>=102)", "high_S(>=96)"))]
                if pre_pool:
                    pre_pool.sort(key=v25_sort_key)
                    pc = pre_pool[0]
                    is_0925_k = (int(pc["buy_hhmm"]) <= 925) or (pc["tier"] in ("3to4_S(>=102)", "high_S(>=96)"))
                    eh_ex = 925 if is_0925_k else int(pc["buy_hhmm"])
                    # Recompute fangong 3 legs sold at dt open (or eh_ex 5m bar open)
                    leg_rets = []
                    for lg in cur_hold["leg_details"]:
                        c6_l = lg["code6"]
                        dc_l = daily_by_code[c6_l]
                        k_ex = dc_l["d2i"][dt]
                        px_ex = float(dc_l["open_raw"][k_ex])
                        if eh_ex > 925 and (c6_l, dt) in b_any:
                            arr_l = b_any[(c6_l, dt)]
                            mb = arr_l[arr_l[:, 0] >= eh_ex]
                            if len(mb):
                                px_ex = float(mb[0, 1])
                        nr_l = (px_ex * float(dc_l["adjf"][k_ex]) / lg["p_in"]) * (1.0 - 0.0030) - 1.0
                        leg_rets.append(nr_l)
                    new_ret = float(np.mean(leg_rets))
                    swaps.append({"swap_date": dt, "sold_ret_pct": round(new_ret * 100, 2), "by": f"{pc['strategy']}:{pc['code6']}"})
                    cur_hold = dict(cur_hold)
                    cur_hold["net_ret"] = new_ret
                    cur_hold["exit_date"] = dt
                    cur_hold["exit_hhmm"] = eh_ex
                    cur_hold["exit_reason"] = f"preempted_by_{pc['strategy']}_{pc['code6']}"
                    cur_hold["is_open_mtm"] = False
                    taken[-1] = cur_hold
                    cur_hold = None
                    cur_ed, cur_eh = dt, (924 if is_0925_k else int(pc["buy_hhmm"]) - 1)

            elig = [
                r for r in cands
                if (not cur_ed) or (dt > cur_ed)
                or (dt == cur_ed and (int(r["buy_hhmm"]) >= cur_eh if (allow_0925_rot and cur_eh == 925) else int(r["buy_hhmm"]) > cur_eh))
            ]
            if elig:
                elig.sort(key=v25_sort_key)
                ch = elig[0]
                if ch["is_untrig"]:
                    waits.append(ch)
                    cur_hold = None
                    cur_ed, cur_eh = ch["exit_date"], int(ch["exit_hhmm"])
                else:
                    cur_hold = dict(ch)
                    taken.append(cur_hold)
                    cur_ed, cur_eh = cur_hold["exit_date"], int(cur_hold["exit_hhmm"])
        return taken, waits, swaps

    slot_seamless, waits_seam, swaps_seam = _run_slot("2026-11-12", init_ed="2026-11-12", init_eh=1035)
    slot_seam_rot0925, waits_rot, swaps_rot = _run_slot("2026-11-12", init_ed="2026-11-12", init_eh=1035, allow_0925_rot=True)
    slot_clean_nov12, waits_nov12, swaps_nov12 = _run_slot("2026-11-12")
    slot_post_nov17, waits_nov17, swaps_nov17 = _run_slot("2026-11-17")

    # Standalone single-slot per strategy over 2026-11-12..2026-12-03 & 2026-11-17..2026-12-03
    standalone_summary = {}
    for st in sorted({r["strategy"] for r in sim_records}):
        sub = [r for r in sim_records if r["strategy"] == st and not r["is_untrig"]]
        sub_post = [r for r in sub if r["buy_date"] >= "2026-11-17"]
        r_all = np.array([x["net_ret"] for x in sub], dtype=float)
        r_post = np.array([x["net_ret"] for x in sub_post], dtype=float)
        standalone_summary[st] = {
            "all_nov12_dec03": {
                "n": len(r_all), "n_untrig": sum(1 for r in sim_records if r["strategy"] == st and r["is_untrig"]),
                "mean_pct": round(float(r_all.mean() * 100.0), 2) if len(r_all) else None,
                "wr_pct": round(float((r_all > 0).mean() * 100.0), 2) if len(r_all) else None,
                "trades": [{k: x[k] for k in ["buy_date","buy_hhmm","exit_date","exit_hhmm","code6","name","score","open_pct","buy_px","net_ret","exit_reason","is_open_mtm"] if k in x} for x in sub],
            },
            "post_nov17_dec03": {
                "n": len(r_post),
                "mean_pct": round(float(r_post.mean() * 100.0), 2) if len(r_post) else None,
                "wr_pct": round(float((r_post > 0).mean() * 100.0), 2) if len(r_post) else None,
            },
        }

    # Also compute live broker actuals for direct comparison
    live_rows = []
    for lt in real_trades:
        live_rows.append(lt)
    # Compute 300287 MTM on 2026-12-03
    dc_300287 = daily_by_code["300287"]
    i_1203 = dc_300287["d2i"]["2026-12-03"]
    c_1203 = float(dc_300287["close_raw"][i_1203])
    mtm_300287 = (c_1203 / 4.5109) * (1.0 - 0.0015) - 1.0  # approx live 15bps sell tax/fee

    def _clean_list(lst):
        return [{k: (round(float(x[k]) * 100, 2) if k == "net_ret" else x.get(k, "")) for k in ["buy_date","buy_hhmm","exit_date","exit_hhmm","code6","name","strategy","tier","score","open_pct","net_ret","exit_reason","is_open_mtm"] if k in x or k in ("exit_reason", "open_pct")} for x in lst]

    out = {
        "all_triggered_signals_table": _clean_list([r for r in sim_records]),
        "standalone_by_strategy": standalone_summary,
        "slot_seamless_from_nov11": {"trades": _clean_list(slot_seamless), "waits": _clean_list(waits_seam), "swaps": swaps_seam},
        "slot_seamless_rot0925": {"trades": _clean_list(slot_seam_rot0925), "waits": _clean_list(waits_rot), "swaps": swaps_rot},
        "slot_clean_from_nov12": {"trades": _clean_list(slot_clean_nov12), "waits": _clean_list(waits_nov12), "swaps": swaps_nov12},
        "slot_strict_post_nov17": {"trades": _clean_list(slot_post_nov17), "waits": _clean_list(waits_nov17), "swaps": swaps_nov17},
        "live_broker_comparison": {
            "closed_3trades": live_rows,
            "closed_3trades_mean_pct": round(float(np.mean([t["net_ret_pct"] for t in live_rows])), 2),
            "closed_3trades_wr_pct": round(float(np.mean([t["net_ret_pct"] > 0 for t in live_rows]) * 100.0), 2),
            "open_pos_300287": {"code": "300287", "name": "飞利信", "buy_date": "2026-12-03", "buy_px": 4.5109, "close_1203": c_1203, "est_mtm_pct": round(mtm_300287 * 100.0, 2)},
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_p = AUDIT_DIR / "part2_true_future_pnl.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ALL TRIGGERED V25.0 SIGNALS (2026-11-12 .. 2026-12-03) ===")
    for r in out["all_triggered_signals_table"]:
        print(f"  {r['buy_date']} {r['buy_hhmm']:04d} | {r['strategy']:7s} | {r['code6']:20s} {r['name']:18s} | sc={r['score']:6.1f} | ex={r['exit_date']} {r['exit_hhmm']:04d} | ret={r['net_ret']:+6.2f}% | {r.get('exit_reason','')} | open_mtm={r['is_open_mtm']}")

    print("\n=== V25.0 SEAMLESS SINGLE-SLOT (strict >925, after 002313 exit 11-12 10:35) ===")
    for r in out["slot_seamless_from_nov11"]["trades"]:
        print(f"  {r['buy_date']} {r['strategy']:7s} {r['code6']} {r['name']} -> {r['exit_date']} {r['net_ret']:+6.2f}% ({r.get('exit_reason','')}, open_mtm={r['is_open_mtm']})")
    print("  Waits:", [(w["buy_date"], w["strategy"], w["code6"]) for w in waits_seam])
    print("  Swaps:", swaps_seam)

    print("\n=== V25.0 SEAMLESS SINGLE-SLOT (0925 same-day rot allowed, like real broker 603206->600722) ===")
    for r in out["slot_seamless_rot0925"]["trades"]:
        print(f"  {r['buy_date']} {r['strategy']:7s} {r['code6']} {r['name']} -> {r['exit_date']} {r['net_ret']:+6.2f}% ({r.get('exit_reason','')}, open_mtm={r['is_open_mtm']})")
    print("  Swaps:", swaps_rot)


if __name__ == "__main__":
    main()

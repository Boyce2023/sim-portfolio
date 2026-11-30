#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_anatomy_policy_bottom_episodes.py
Comprehensive 10-year (2016-01 .. 2026-11) PIT empirical anatomy of Policy Bottoms & Surge Leaders.

Enforces:
- ZERO akshare, ZERO yfinance.
- Single-process peak RSS < 2.0 GB (chunked mmap processing over W2B_MMAP).
- Strict zero-lookahead PIT alignment (<= T close / pre-T+1 open -> T+1 09:30 open buyable only).
- Directly answers Buwen's 3 Iron Laws & 4 First-Principles Questions:
  1) 1-slot vs 2-slot vs 3-slot & 20cm STAR/ChiNext vs 10cm Mainboard
  2) 5+1 Archetype Arena (putting PrevRound_Leader_Wronged head-to-head vs Policy_Named, DeepOversold_20cm_Tech,
     Resilient_Mainline, LightFund_FreshFace, Brokerage_Fintech vs 20cm Semi/Compute) across Bear vs Big-Reversal bottoms
  3) True Policy Bottom + Super Volume Explosion trigger gradients hitting >= 80% Win Rate & +200%+ annual ceiling
  4) 2026-11-19..27 live tier alignment & Monday 2026-11-30 candidate check

Outputs in w1_data_and_events/:
- policy_bottom_episodes_dna.json
- policy_bottom_w1a_report.md
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
W3_CACHE = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache"
MON_DIR = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COST_RT = 0.0030  # 30bps round-trip friction (12.5bps buy + 17.5bps sell)

GROWTH_TECH_SW2 = {
    "半导体", "元件", "消费电子", "光学光电子", "电子化学品Ⅱ", "其他电子Ⅱ",
    "通信设备", "通信服务", "计算机设备", "软件开发", "IT服务Ⅱ",
    "电池", "光伏设备", "电网设备", "风电设备", "其他电源设备Ⅱ", "电机Ⅱ",
    "自动化设备", "专用设备", "通用设备", "汽车零部件", "乘用车",
    "化学制药", "生物制品", "医疗器械", "医疗服务",
    "游戏Ⅱ", "数字媒体", "军工电子Ⅱ",
}

SEMI_COMPUTE_SW2 = {"半导体", "通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ"}
BROKER_SW2 = {"证券Ⅱ", "多元金融"}
BANK_INS_SW2 = {"国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ", "保险Ⅱ"}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def load_pit_auxiliary_tables(dates_w2b: np.ndarray, codes_w2b: np.ndarray):
    """
    Build strictly PIT lookup structures for:
      - Stock names (`stock_names_map.json` + `a_fundamentals`)
      - Fintech / Internet-Finance KPL concept membership up to date T
      - Fund holdings PIT (`a_fund_holdings_pit_2015_2026.parquet` via `pit_avail_date <= T`)
      - Fundamentals PIT (`a_fundamentals_pit_2015_2026.parquet` via `NOTICE_DATE <= T`)
    """
    with open(W3_CACHE / "stock_names_map.json", encoding="utf-8") as f:
        names_map = json.load(f)

    # KPL plates strictly PIT by date for fintech / semi / ai / brokerage / rescue concepts
    kpl_fintech_first: dict[str, str] = {}
    kpl_fintech_kw = ("互联网金融", "金融科技", "券商", "证券", "跨境支付", "数字货币")
    kp_path = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
    if kp_path.exists():
        with open(kp_path, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                dt = str(obj.get("date", ""))[:10]
                for pl in obj.get("plates", []):
                    pname = str(pl.get("plate", ""))
                    if any(kw in pname for kw in kpl_fintech_kw):
                        for st in pl.get("stocks", []):
                            if isinstance(st, list) and len(st) >= 1:
                                c6 = str(st[0]).zfill(6)
                                if c6 not in kpl_fintech_first or dt < kpl_fintech_first[c6]:
                                    kpl_fintech_first[c6] = dt

    # PIT Fund Holdings: sort by code, pit_avail_date
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_pct_float"],
    )
    fh["code"] = fh["code"].astype(str).str.zfill(6)
    fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    fh = fh.sort_values(["code", "avail", "report_date"]).reset_index(drop=True)
    # Build per-code arrays for binary search
    fh_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in fh.groupby("code", sort=False):
        av = grp["avail"].to_numpy(dtype=str)
        fc = grp["fund_cnt"].fillna(0).to_numpy(dtype=np.float32)
        hp = grp["hold_pct_float"].fillna(0.0).to_numpy(dtype=np.float32)
        fh_map[c6] = (av, fc, hp)
    del fh

    # PIT Fundamentals: YSTZ (rev_yoy), SJLTZ (np_yoy), WEIGHTAVG_ROE
    fn = pd.read_parquet(
        DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "REPORTDATE", "YSTZ", "SJLTZ", "WEIGHTAVG_ROE"],
    )
    fn["code"] = fn["SECURITY_CODE"].astype(str).str.zfill(6)
    fn["ntc"] = pd.to_datetime(fn["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fn = fn.sort_values(["code", "ntc", "REPORTDATE"]).reset_index(drop=True)
    fn_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in fn.groupby("code", sort=False):
        ntc = grp["ntc"].to_numpy(dtype=str)
        rev = pd.to_numeric(grp["YSTZ"], errors="coerce").to_numpy(dtype=np.float32)
        np_y = pd.to_numeric(grp["SJLTZ"], errors="coerce").to_numpy(dtype=np.float32)
        roe = pd.to_numeric(grp["WEIGHTAVG_ROE"], errors="coerce").to_numpy(dtype=np.float32)
        fn_map[c6] = (ntc, rev, np_y, roe)
    del fn
    gc.collect()
    return names_map, kpl_fintech_first, fh_map, fn_map


def query_pit_fund_and_fin(
    date_str: str,
    codes_w2b: np.ndarray,
    fh_map: dict,
    fn_map: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return PIT fund_cnt, fund_cnt_max2y, hold_pct_float, rev_yoy, np_yoy strictly available <= date_str."""
    n = len(codes_w2b)
    fund_cnt = np.zeros(n, dtype=np.float32)
    fund_max2y = np.zeros(n, dtype=np.float32)
    hold_pct = np.zeros(n, dtype=np.float32)
    rev_yoy = np.full(n, np.nan, dtype=np.float32)
    np_yoy = np.full(n, np.nan, dtype=np.float32)

    dt_2y_ago = (pd.Timestamp(date_str) - pd.Timedelta(days=730)).strftime("%Y-%m-%d")
    for j, c6 in enumerate(codes_w2b):
        c6s = str(c6)
        tup = fh_map.get(c6s)
        if tup is not None:
            av, fc, hp = tup
            pos = int(np.searchsorted(av, date_str, side="right")) - 1
            if pos >= 0:
                fund_cnt[j] = fc[pos]
                hold_pct[j] = hp[pos]
                pos0 = int(np.searchsorted(av, dt_2y_ago, side="left"))
                if pos0 <= pos:
                    fund_max2y[j] = float(np.max(fc[pos0 : pos + 1]))
                else:
                    fund_max2y[j] = fc[pos]
        ftup = fn_map.get(c6s)
        if ftup is not None:
            ntc, rv, npy, _ = ftup
            pos = int(np.searchsorted(ntc, date_str, side="right")) - 1
            if pos >= 0:
                rev_yoy[j] = rv[pos]
                np_yoy[j] = npy[pos]
    return fund_cnt, fund_max2y, hold_pct, rev_yoy, np_yoy


def extract_stock_slices_chunked(
    target_dates: list[str],
    dates_w2b: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Ultra-low-RSS (<400 MB) chunked extraction of PIT pre-event stock features AND
    T+1 buyable forward returns across ONLY the requested `target_dates`!
    """
    t0 = time.time()
    d2i = {str(d): i for i, d in enumerate(dates_w2b)}
    t_indices = np.array([d2i[d] for d in target_dates if d in d2i], dtype=np.int32)
    valid_dates = [d for d in target_dates if d in d2i]
    M = len(t_indices)

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ao_mm = np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")
    ah_mm = np.load(W2B_RAW / "adj_high.npy", mmap_mode="r")
    al_mm = np.load(W2B_RAW / "adj_low.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    buy_mm = np.load(W2B_RAW / "buyable_T1.npy", mmap_mode="r")
    trad_mm = np.load(W2B_RAW / "tradable_T.npy", mmap_mode="r")
    is_st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")
    fmv_mm = np.load(W2B_RAW / "float_mv_yi.npy", mmap_mode="r")
    r1_mm = np.load(W2B_RAW / "ret_1d.npy", mmap_mode="r")
    r5_mm = np.load(W2B_RAW / "ret_5d.npy", mmap_mode="r")
    r20_mm = np.load(W2B_RAW / "ret_20d.npy", mmap_mode="r")
    sw1_mm = np.load(W2B_RAW / "sw_l1.npy", mmap_mode="r")
    sw2_mm = np.load(W2B_RAW / "sw_l2.npy", mmap_mode="r")
    sw3_mm = np.load(W2B_RAW / "sw_l3.npy", mmap_mode="r")
    cl_raw_mm = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    qf_mm = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    bt = np.load(W2B_RAW / "board_type.npy")
    tickers = np.load(W2B_RAW / "tickers.npy")

    T_all, N = ac_mm.shape

    # Output matrices (M x N), ~6-9 MB each!
    out = {
        "dates": np.array(valid_dates, dtype="<U10"),
        "t_indices": t_indices,
        "buyable_T1": buy_mm[t_indices].copy(),
        "tradable_T": trad_mm[t_indices].copy(),
        "is_st": is_st_mm[t_indices].copy(),
        "days_listed": dl_mm[t_indices].copy(),
        "float_mv_yi": fmv_mm[t_indices].copy(),
        "ret_1d": r1_mm[t_indices].copy(),
        "ret_5d": r5_mm[t_indices].copy(),
        "ret_20d": r20_mm[t_indices].copy(),
        "sw_l1": sw1_mm[t_indices].copy(),
        "sw_l2": sw2_mm[t_indices].copy(),
        "sw_l3": sw3_mm[t_indices].copy(),
        "amt_yi": (amt_mm[t_indices] / 1e8).astype(np.float32),
    }
    for k in (
        "ret_60d", "ret_120d", "ret_250d",
        "dd_from_hi60", "dd_from_hi120", "dd_from_hi250",
        "dist_ma20", "dist_ma60", "dist_ma120",
        "max_ret40_past_250", "max_ret60_past_250", "zt_cnt_250d", "amt20_yi", "amt_spike_t0",
        "t1_gap", "fwd_5d", "fwd_10d", "fwd_20d", "fwd_40d", "fwd_max_20d", "fwd_mae_20d",
    ):
        out[k] = np.full((M, N), np.nan, dtype=np.float32)

    chunk = 1000
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ht_c = ht_mm[:, c0:c1]
        ac_c = ac_mm[:, c0:c1]
        ao_c = ao_mm[:, c0:c1]
        ah_c = ah_mm[:, c0:c1]
        al_c = al_mm[:, c0:c1]
        amt_c = amt_mm[:, c0:c1]
        r1_c = r1_mm[:, c0:c1]

        ac_ff = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).ffill().to_numpy(dtype=np.float32)
        exit_m = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).bfill().to_numpy(dtype=np.float32)

        # Rolling past features
        df_ac = pd.DataFrame(ac_ff)
        ma20 = df_ac.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float32)
        ma60 = df_ac.rolling(60, min_periods=40).mean().to_numpy(dtype=np.float32)
        ma120 = df_ac.rolling(120, min_periods=60).mean().to_numpy(dtype=np.float32)
        hi60 = df_ac.rolling(60, min_periods=20).max().to_numpy(dtype=np.float32)
        hi120 = df_ac.rolling(120, min_periods=40).max().to_numpy(dtype=np.float32)
        hi250 = df_ac.rolling(250, min_periods=60).max().to_numpy(dtype=np.float32)

        # Rolling 40d & 60d returns at every day k -> max over [t-249, t-15] (previous-round main-wave winner!)
        r40_all = (ac_ff / np.vstack([np.full((40, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-40]]) - 1.0).astype(np.float32)
        r60_all = (ac_ff / np.vstack([np.full((60, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-60]]) - 1.0).astype(np.float32)
        # Shift by 15 days so "previous round" strictly excludes last 3 weeks' movement
        max_r40_prev = pd.DataFrame(r40_all).shift(15).rolling(235, min_periods=40).max().to_numpy(dtype=np.float32)
        max_r60_prev = pd.DataFrame(r60_all).shift(15).rolling(235, min_periods=40).max().to_numpy(dtype=np.float32)

        # Amt20 & spike
        amt_tr = np.where(ht_c & (amt_c > 0), amt_c, np.nan).astype(np.float32)
        df_amt = pd.DataFrame(amt_tr)
        amt20 = df_amt.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        amt_med_prev = df_amt.rolling(20, min_periods=10).median().shift(1).to_numpy(dtype=np.float32)
        amt_spk = (amt_c / np.maximum(amt_med_prev, 1.0)).astype(np.float32)

        # Limit up count in past 250d (approx via ret_1d >= threshold by board_type)
        bt_c = bt[c0:c1]
        tks_c = tickers[c0:c1]
        is_20_raw = np.array([str(t).startswith(("688", "689")) for t in tks_c], dtype=bool)
        is_cyb = np.array([str(t).startswith(("300", "301")) for t in tks_c], dtype=bool)
        lim_c = np.full((T_all, c1 - c0), 0.095, dtype=np.float32)
        lim_c[:, is_20_raw] = 0.195
        i20_dt = int(np.searchsorted(dates_w2b, "2020-08-24"))
        if i20_dt < T_all:
            lim_c[i20_dt:, is_cyb] = 0.195
        lim_c[:, bt_c == 2] = 0.292
        zt_c = (ht_c & (r1_c >= lim_c)).astype(np.float32)
        zt250 = pd.DataFrame(zt_c).rolling(250, min_periods=20).sum().to_numpy(dtype=np.float32)

        # Slice pre-event features onto t_indices
        ti = t_indices
        cur_c = ac_ff[ti]
        out["ret_60d"][:, c0:c1] = r60_all[ti]
        p120 = ac_ff[np.maximum(0, ti - 120)]
        p250 = ac_ff[np.maximum(0, ti - 250)]
        out["ret_120d"][:, c0:c1] = np.where((ti[:, None] >= 120) & (p120 > 0), cur_c / p120 - 1.0, np.nan)
        out["ret_250d"][:, c0:c1] = np.where((ti[:, None] >= 250) & (p250 > 0), cur_c / p250 - 1.0, np.nan)
        out["dd_from_hi60"][:, c0:c1] = cur_c / np.maximum(hi60[ti], 1e-6) - 1.0
        out["dd_from_hi120"][:, c0:c1] = cur_c / np.maximum(hi120[ti], 1e-6) - 1.0
        out["dd_from_hi250"][:, c0:c1] = cur_c / np.maximum(hi250[ti], 1e-6) - 1.0
        out["dist_ma20"][:, c0:c1] = cur_c / np.maximum(ma20[ti], 1e-6) - 1.0
        out["dist_ma60"][:, c0:c1] = cur_c / np.maximum(ma60[ti], 1e-6) - 1.0
        out["dist_ma120"][:, c0:c1] = cur_c / np.maximum(ma120[ti], 1e-6) - 1.0
        out["max_ret40_past_250"][:, c0:c1] = max_r40_prev[ti]
        out["max_ret60_past_250"][:, c0:c1] = max_r60_prev[ti]
        out["zt_cnt_250d"][:, c0:c1] = zt250[ti]
        out["amt20_yi"][:, c0:c1] = amt20[ti] / 1e8
        out["amt_spike_t0"][:, c0:c1] = amt_spk[ti]

        # Realizable forward returns strictly from T+1 open (`ao_c[t+1]`) when `buyable_T1[t]` is True
        for m_i, t in enumerate(ti):
            t1 = t + 1
            if t1 >= T_all:
                continue
            buy_row = out["buyable_T1"][m_i, c0:c1]
            op1 = ao_c[t1]
            c0_px = ac_ff[t]
            valid_o = buy_row & np.isfinite(op1) & (op1 > 0) & np.isfinite(c0_px) & (c0_px > 0)
            out["t1_gap"][m_i, c0:c1] = np.where(valid_o, op1 / c0_px - 1.0, np.nan)
            for H in (5, 10, 20, 40):
                t_ex = t + H  # holding H trading days inclusive of T+1..T+H
                if t_ex < T_all:
                    ex_px = exit_m[t_ex]
                    out[f"fwd_{H}d"][m_i, c0:c1] = np.where(valid_o & np.isfinite(ex_px), ex_px / op1 - 1.0, np.nan)
            if t + 20 < T_all:
                hi_w = np.nanmax(ah_c[t1 : t + 21], axis=0)
                lo_w = np.nanmin(al_c[t1 : t + 21], axis=0)
                out["fwd_max_20d"][m_i, c0:c1] = np.where(valid_o & np.isfinite(hi_w), hi_w / op1 - 1.0, np.nan)
                out["fwd_mae_20d"][m_i, c0:c1] = np.where(valid_o & np.isfinite(lo_w), lo_w / op1 - 1.0, np.nan)

        del ht_c, ac_c, ao_c, ah_c, al_c, amt_c, r1_c, ac_ff, exit_m, df_ac, ma20, ma60, ma120, hi60, hi120, hi250
        del r40_all, r60_all, max_r40_prev, max_r60_prev, amt_tr, df_amt, amt20, amt_med_prev, amt_spk, lim_c, zt_c, zt250
        gc.collect()

    print(f"[ExtractSlices] Extracted {M} dates x {N} stocks in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return out


def dedup_episodes(dates: list[str], cal_d2i: dict[str, int], gap_td: int = 10) -> list[str]:
    """Keep first trigger in each episode separated by >= gap_td trading days."""
    kept = []
    last_i = -999
    for d in sorted(dates):
        idx = cal_d2i.get(d)
        if idx is None:
            continue
        if idx - last_i >= gap_td:
            kept.append(d)
            last_i = idx
    return kept


def main():
    t0 = time.time()
    pit = pd.read_parquet(OUT_DIR / "policy_bottom_daily_pit_2016_2026.parquet")
    pit_dates = pit["date"].tolist()
    pit_d2i = {d: i for i, d in enumerate(pit_dates)}

    dates_w2b = np.load(W2B_RAW / "dates.npy")
    codes_w2b = np.load(W2B_RAW / "codes.npy")
    tickers_w2b = np.load(W2B_RAW / "tickers.npy")
    bt_w2b = np.load(W2B_RAW / "board_type.npy")
    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw1_names = sw_vocab["sw1"]
    sw2_names = sw_vocab["sw2"]
    sw3_names = sw_vocab["sw3"]

    names_map, kpl_fintech_first, fh_map, fn_map = load_pit_auxiliary_tables(dates_w2b, codes_w2b)

    # ------------------------------------------------------------------
    # PART 1: Define Comprehensive Trigger Candidate Grid (Strictly PIT!)
    # ------------------------------------------------------------------
    v3_eod = pit["v3_score_eod"].fillna(0.0).to_numpy()
    v3_live = pit["v3_score_live"].fillna(0.0).to_numpy()
    v3_max = pit["v3_max_both"].fillna(0.0).to_numpy()
    v3_max5 = pit["v3_eod_max_5d"].fillna(0.0).to_numpy()
    v3_live5 = pit["v3_live_max_5d"].fillna(0.0).to_numpy()

    dd60 = pit["bench_dd_60d"].fillna(0.0).to_numpy()
    dd250 = pit["bench_dd_250d"].fillna(0.0).to_numpy()
    pct_ma20 = pit["pct_above_ma20"].fillna(0.5).to_numpy()
    pct_ma20_prev = pd.Series(pct_ma20).shift(1).fillna(0.5).to_numpy()
    dt_5d_max = pit["dt_cnt_5d_max"].fillna(0.0).to_numpy()

    amt_r20 = pit["mkt_amt_ratio20"].fillna(1.0).to_numpy()
    amt_spk20 = pit["mkt_amt_spike20"].fillna(1.0).to_numpy()
    amt_j1d = pit["mkt_amt_jump_1d"].fillna(1.0).to_numpy()
    etf_spk = pit["etf_max_spike"].fillna(1.0).to_numpy()

    up_r = pit["up_ratio"].fillna(0.5).to_numpy()
    c300_r1 = pit["csi300_cc_ret"].fillna(0.0).to_numpy()
    chx_r1 = pit["chinext_cc_ret"].fillna(0.0).to_numpy()
    c1k_r1 = pit["csi1000_cc_ret"].fillna(0.0).to_numpy()

    me_res_5d = pit["me_t_is_rescue_5d"].fillna(0.0).to_numpy()
    me_hard_5d = pit["me_t_is_hard_rescue_5d"].fillna(0.0).to_numpy()
    me_top_5d = pit["me_t_is_top_rescue_5d"].fillna(0.0).to_numpy()
    me_rw_5d = pit["me_t_rescue_weight_5d"].fillna(0.0).to_numpy()
    me_rw_10d = pit["me_t_rescue_weight_5d"].rolling(2, min_periods=1).sum().fillna(0.0).to_numpy()  # approx 10d
    s2_4g = pit["s2_four_gate_on"].fillna(0).to_numpy() == 1
    fn_z = pit["fn_t_policy_pulse_z20"].fillna(0.0).to_numpy()

    # Policy backing masks
    pol_v3_60 = (v3_max5 >= 60.0) | (v3_live5 >= 60.0)
    pol_v3_65 = (v3_max5 >= 65.0) | (v3_live5 >= 65.0)
    pol_v3_70 = (v3_max5 >= 70.0) | (v3_live5 >= 70.0)
    pol_event_5d = (me_hard_5d >= 1.0) | (me_top_5d >= 1.0) | (me_rw_5d >= 6.0)
    pol_strong_5d = (me_rw_5d >= 10.0) | (me_hard_5d >= 2.0) | (me_top_5d >= 1.0)
    pol_dual = pol_v3_60 & pol_event_5d
    pol_any_heavy = (v3_max5 >= 65.0) | pol_strong_5d | (pol_v3_60 & (me_res_5d >= 1.0))

    # Oversold masks
    ov_mild = (dd60 <= -0.06) | (pct_ma20_prev <= 0.30)
    ov_deep = (dd60 <= -0.08) | (pct_ma20_prev <= 0.22) | (dt_5d_max >= 50.0)
    ov_extreme = (dd60 <= -0.10) | (pct_ma20_prev <= 0.16) | (dt_5d_max >= 70.0)

    # Super Volume + Thrust masks
    vol_115 = (amt_r20 >= 1.15) | (amt_j1d >= 1.25)
    vol_125 = (amt_r20 >= 1.25) | (amt_j1d >= 1.35)
    thrust_broad = (up_r >= 0.72) & ((c300_r1 >= 0.015) | (chx_r1 >= 0.025) | (c1k_r1 >= 0.025))
    thrust_epic = (up_r >= 0.80) & ((c300_r1 >= 0.025) | (chx_r1 >= 0.040))

    trigger_defs = {
        # V3 raw gradients
        "T01_V3eod_ge50": (v3_eod >= 50.0),
        "T02_V3eod_ge55": (v3_eod >= 55.0),
        "T03_V3eod_ge60": (v3_eod >= 60.0),
        "T04_V3eod_ge65": (v3_eod >= 65.0),
        "T05_V3eod_ge70": (v3_eod >= 70.0),
        "T06_V3eod_ge75": (v3_eod >= 75.0),
        "T07_V3eod_ge80": (v3_eod >= 80.0),
        "T08_V3live_ge60": (v3_live >= 60.0),
        # Policy-LLM & News triggers
        "T09_ME_HardRescue_1d": (pit["me_t_is_hard_rescue_1d"].fillna(0).to_numpy() >= 1.0),
        "T10_ME_TopRescue_1d": (pit["me_t_is_top_rescue_1d"].fillna(0).to_numpy() >= 1.0),
        "T11_FlashNews_PulseZ25": (fn_z >= 2.5) & ov_mild,
        # Buwen Golden Triggers: True Policy Backing + Oversold + Super Volume Explosion + Thrust
        "G1_V3ge60_OvMild_Vol115_Thrust": pol_v3_60 & ov_mild & vol_115 & thrust_broad,
        "G2_AnyPol_OvDeep_Vol115_Thrust": pol_any_heavy & ov_deep & vol_115 & thrust_broad,
        "G3_DualPol_OvMild_Vol115_Thrust": pol_dual & ov_mild & vol_115 & thrust_broad,
        "G4_AnyPol_OvDeep_EpicThrust": pol_any_heavy & ov_deep & thrust_epic,
        "G5_DualPol_OvDeep_SuperVol125": (pol_v3_60 | pol_strong_5d) & ov_deep & vol_125 & thrust_broad,
        "G6_V3ge65_or_StrongPol_Epic": (pol_v3_65 | pol_strong_5d) & ov_deep & (vol_115 | (etf_spk >= 1.8)) & thrust_broad,
        "G7_Epic_V3orPol_OvExt_Vol120": (pol_v3_60 | pol_event_5d) & ov_extreme & ((amt_r20 >= 1.20) | (amt_j1d >= 1.30)) & (up_r >= 0.78),
        "G8_PolicyReversal_Broad": (pol_v3_60 | pol_event_5d) & ov_mild & ((amt_r20 >= 1.10) | (etf_spk >= 1.7)) & ((c300_r1 >= 0.020) | (chx_r1 >= 0.035)) & (up_r >= 0.75),
    }

    golden_rules = {
        "H1_V3ge60_or_HardPol_Oversold8_Vol115_Thrust": (pol_v3_60 | pol_event_5d) & (dd60 <= -0.08) & vol_115 & thrust_broad,
        "H2_V3ge65_or_StrongPol_Oversold8_Thrust": (pol_v3_65 | pol_strong_5d) & (dd60 <= -0.08) & (up_r >= 0.72) & ((c300_r1 >= 0.015) | (chx_r1 >= 0.025)),
        "H3_V3ge60_5d_and_SuperVol125_BroadThrust78": (pol_v3_60 | pol_strong_5d) & (dd60 <= -0.06) & ((amt_r20 >= 1.20) | (amt_j1d >= 1.30)) & (up_r >= 0.78),
        "H4_OversoldMa20lt20_PolOrV3_Thrust75": (pct_ma20_prev <= 0.20) & (pol_v3_60 | pol_event_5d) & (up_r >= 0.75) & (amt_r20 >= 1.05),
        "H5_Dual_V3ge60_and_ME_Rescue_Thrust": pol_dual & (dd60 <= -0.06) & (up_r >= 0.70) & (amt_r20 >= 1.05),
        "H6_SuperPanic_DT50_PolOrV3_Reversal": (dt_5d_max >= 50) & (pol_v3_60 | pol_event_5d) & (up_r >= 0.75) & ((c300_r1 >= 0.015) | (chx_r1 >= 0.025)),
    }

    # Iconic historical policy-bottom anchor dates (for episode alignment & case studies)
    ICONIC_DATES_16_26 = [
        "2016-01-27", "2016-02-29", "2018-10-19", "2018-10-22", "2019-01-04", "2019-02-25",
        "2020-02-04", "2020-03-24",
        "2022-03-16", "2022-04-27", "2022-04-29", "2022-11-01",
        "2023-07-24", "2023-08-28", "2023-10-24",
        "2024-02-05", "2024-02-06", "2024-02-07", "2024-06-24",
        "2024-09-20", "2024-09-24", "2024-09-26", "2024-09-30",
        "2025-04-07", "2025-04-08", "2025-11-21",
        "2026-04-08", "2026-07-20", "2026-10-09", "2026-11-19", "2026-11-20", "2026-11-25", "2026-11-27",
    ]

    # Collect union of all dates triggered by any rule (up to 2026-11-26 in W2B_MMAP) + iconic dates
    all_trig_dates = set(d for d in ICONIC_DATES_16_26 if d <= "2026-11-26")
    dedup_episodes_by_rule: dict[str, list[str]] = {}
    for rname, mask in trigger_defs.items():
        dts_raw = [pit_dates[i] for i in np.flatnonzero(mask) if pit_dates[i] <= "2026-11-26"]
        eps = dedup_episodes(dts_raw, pit_d2i, gap_td=10)
        dedup_episodes_by_rule[rname] = eps
        all_trig_dates.update(dts_raw)
    for gname, gmask in golden_rules.items():
        dts_raw = [pit_dates[i] for i in np.flatnonzero(gmask) if pit_dates[i] <= "2026-11-26"]
        all_trig_dates.update(dts_raw)

    target_dates = sorted(all_trig_dates)
    print(f"[Step2] Union candidate dates to extract from W2B_MMAP: {len(target_dates)} dates", flush=True)

    # ------------------------------------------------------------------
    # PART 2: Extract Chunked Stock Slices for ALL Candidate Dates
    # ------------------------------------------------------------------
    sl = extract_stock_slices_chunked(target_dates, dates_w2b)
    sl_dates = sl["dates"].tolist()
    sl_d2i = {d: i for i, d in enumerate(sl_dates)}

    # Pre-compute PIT fund holdings & fundamentals ONLY for deduplicated episode dates (plus iconic dates) -> super fast!
    eps_union = set(d for d in ICONIC_DATES_16_26 if d <= "2026-11-26")
    for eps in dedup_episodes_by_rule.values():
        eps_union.update(eps)
    eps_union_sorted = sorted(eps_union)
    print(f"[Step2] Attaching PIT fund holdings & fundamentals on {len(eps_union_sorted)} unique episode dates...", flush=True)

    aux_by_date: dict[str, dict[str, np.ndarray]] = {}
    for d in eps_union_sorted:
        fc, fmax2y, hp, rvy, npy = query_pit_fund_and_fin(d, codes_w2b, fh_map, fn_map)
        is_fintech_kpl = np.array(
            [(str(c6) in kpl_fintech_first and kpl_fintech_first[str(c6)] <= d) for c6 in codes_w2b],
            dtype=bool,
        )
        aux_by_date[d] = {
            "fund_cnt": fc, "fund_max2y": fmax2y, "hold_pct": hp,
            "rev_yoy": rvy, "np_yoy": npy, "is_fintech_kpl": is_fintech_kpl,
        }
    print(f"[Step2] PIT aux attached | RSS={rss_mb()} MB", flush=True)

    # Helper: map sw2_names per stock on a given slice index `mi`
    sw2_arr_names = np.array(sw2_names + ["未知"])
    sw1_arr_names = np.array(sw1_names + ["未知"])
    sw3_arr_names = np.array(sw3_names + ["未知"])

    is_growth_sw2_id = np.zeros(len(sw2_names) + 5, dtype=bool)
    is_semi_sw2_id = np.zeros(len(sw2_names) + 5, dtype=bool)
    is_broker_sw2_id = np.zeros(len(sw2_names) + 5, dtype=bool)
    is_bank_sw2_id = np.zeros(len(sw2_names) + 5, dtype=bool)
    for gid, nm in enumerate(sw2_names):
        if nm in GROWTH_TECH_SW2:
            is_growth_sw2_id[gid] = True
        if nm in SEMI_COMPUTE_SW2:
            is_semi_sw2_id[gid] = True
        if nm in BROKER_SW2:
            is_broker_sw2_id[gid] = True
        if nm in BANK_INS_SW2:
            is_bank_sw2_id[gid] = True

    def _build_archetype_masks(d: str) -> dict[str, np.ndarray]:
        mi = sl_d2i[d]
        pi = pit_d2i[d]
        p_row = pit.iloc[pi]
        aux = aux_by_date[d]

        buy = sl["buyable_T1"][mi]
        bt = bt_w2b
        # Effective 20cm (STAR always 20cm, ChiNext 20cm >= 2020-08-24)
        is_20 = np.array([str(t).startswith(("688", "689")) for t in tickers_w2b], dtype=bool)
        if d >= "2020-08-24":
            is_20 = is_20 | np.array([str(t).startswith(("300", "301")) for t in tickers_w2b], dtype=bool)
        is_10 = (bt != 2) & (~is_20)
        is_non_bj = (bt != 2)

        fmv = np.nan_to_num(sl["float_mv_yi"][mi], nan=0.0)
        amt20 = np.nan_to_num(sl["amt20_yi"][mi], nan=0.0)
        amt_t0 = np.nan_to_num(sl["amt_yi"][mi], nan=0.0)
        amt_spk = np.nan_to_num(sl["amt_spike_t0"][mi], nan=1.0)
        dl = np.nan_to_num(sl["days_listed"][mi], nan=0.0)
        r1 = np.nan_to_num(sl["ret_1d"][mi], nan=0.0)
        r20 = np.nan_to_num(sl["ret_20d"][mi], nan=0.0)
        r60 = np.nan_to_num(sl["ret_60d"][mi], nan=0.0)
        r250 = np.nan_to_num(sl["ret_250d"][mi], nan=0.0)
        dd120 = np.nan_to_num(sl["dd_from_hi120"][mi], nan=0.0)
        dd60 = np.nan_to_num(sl["dd_from_hi60"][mi], nan=0.0)
        dma20 = np.nan_to_num(sl["dist_ma20"][mi], nan=0.0)
        dma60 = np.nan_to_num(sl["dist_ma60"][mi], nan=0.0)
        mr40 = np.nan_to_num(sl["max_ret40_past_250"][mi], nan=0.0)
        mr60 = np.nan_to_num(sl["max_ret60_past_250"][mi], nan=0.0)
        zt250 = np.nan_to_num(sl["zt_cnt_250d"][mi], nan=0.0)
        gap = np.nan_to_num(sl["t1_gap"][mi], nan=9.9)

        fc = aux["fund_cnt"]
        fmax2y = aux["fund_max2y"]
        hp = aux["hold_pct"]
        rvy = np.nan_to_num(aux["rev_yoy"], nan=-999.0)
        npy = np.nan_to_num(aux["np_yoy"], nan=-999.0)

        sw2_id = np.clip(sl["sw_l2"][mi], 0, len(sw2_names))
        sw1_id = np.clip(sl["sw_l1"][mi], 0, len(sw1_names))
        is_gro = is_growth_sw2_id[sw2_id]
        is_semi = is_semi_sw2_id[sw2_id]
        is_brk = is_broker_sw2_id[sw2_id]
        is_fintech = is_brk | aux["is_fintech_kpl"]
        is_bnk = is_bank_sw2_id[sw2_id]

        # Base institutional liquid buyable pool
        liq_base = buy & is_non_bj & (fmv >= 30.0) & (amt20 >= 1.0) & (dl >= 60)
        inst_base = buy & is_non_bj & (fmv >= 50.0) & (amt20 >= 2.0) & (dl >= 60)

        # Policy-named active sector mask (strictly <= T)
        named_match = np.zeros(len(tickers_w2b), dtype=bool)
        if p_row.get("me_t_nsec_brokerage_5d", 0) > 0:
            named_match |= is_fintech
        if p_row.get("me_t_nsec_hardtech_semi_ai_5d", 0) > 0:
            named_match |= is_semi | (sw1_arr_names[sw1_id] == "电子") | (sw1_arr_names[sw1_id] == "计算机") | (sw1_arr_names[sw1_id] == "通信")
        if p_row.get("me_t_nsec_bank_ins_5d", 0) > 0:
            named_match |= is_bnk
        if p_row.get("me_t_nsec_real_estate_5d", 0) > 0:
            named_match |= (sw1_arr_names[sw1_id] == "房地产")
        if p_row.get("me_t_nsec_chinext_growth_5d", 0) > 0:
            named_match |= is_20 & is_gro
        if not np.any(named_match):
            # Fallback to general market rescue named: brokerage + hardtech
            named_match = is_fintech | is_semi

        # 1. Q1: PrevRound_Leader_Wronged (上轮真龙头 / 上轮被错杀核心机构票)
        q1_all = liq_base & (mr40 >= 0.40) & (dd120 <= -0.20) & ((fc >= 8) | (fmax2y >= 10) | (amt20 >= 3.0))
        q1_20cm = q1_all & is_20
        q1_10cm = q1_all & is_10
        q1_inst_core = inst_base & (mr40 >= 0.35) & (dd120 <= -0.20) & ((fc >= 15) | (fmax2y >= 20))
        # High-conviction Q1: PrevRound Leader + T0 showing leadership ignition (r1 >= 4% / 20cm >= 6%, non-excessive gap)
        q1_t0_ignite = q1_all & ((is_20 & (r1 >= 0.05)) | (is_10 & (r1 >= 0.03)))
        q1_20cm_t0_gap = q1_20cm & (r1 >= 0.05) & (gap >= -0.02) & (gap <= 0.055)
        q1_inst_t0_gap = q1_inst_core & (r1 >= 0.035) & (gap >= -0.02) & (gap <= 0.05)

        # 2. Q2: Policy Named Sector
        q2_named = liq_base & named_match
        q2_named_t0 = q2_named & (r1 >= 0.03)

        # 3. Q3: Deep Oversold 20cm Tech (pure drawdown, NO prior leader requirement!)
        q3_deep_tech = liq_base & is_20 & is_gro & (dd120 <= -0.30)
        q3_pure_junk_oversold = liq_base & is_20 & is_gro & (dd120 <= -0.30) & (mr40 < 0.25)

        # 4. Q4: Resilient Strong Mainline (still above MA20 & MA60 through crash)
        q4_resilient = liq_base & (dma20 >= 0.0) & (dma60 >= 0.0) & (dd60 >= -0.10) & (r20 > 0.0)

        # 5. Q5: Light-Fund Fresh Face
        q5_fresh = liq_base & ((dl <= 980) | ((fc > 0) & (fc <= 12) & (hp <= 3.0))) & (r250 < 0.80)

        # 6. Q6: High-Elasticity Brokerage/Fintech vs 20cm Semi/Compute
        q6a_broker_fintech = liq_base & is_fintech
        q6a_broker_10cm = liq_base & is_10 & is_fintech
        q6b_semi_20cm = liq_base & is_20 & is_semi

        # 7. Pure board comparison (all liquid buyable 20cm vs 10cm, and with T0 ignition)
        all_20cm = liq_base & is_20
        all_10cm = liq_base & is_10
        all_20cm_t0 = all_20cm & (r1 >= 0.05) & (gap >= -0.02) & (gap <= 0.055)
        all_10cm_t0 = all_10cm & (r1 >= 0.03) & (gap >= -0.02) & (gap <= 0.05)

        return {
            "All_Buyable_Liq": liq_base,
            "All_20cm": all_20cm,
            "All_10cm": all_10cm,
            "All_20cm_T0": all_20cm_t0,
            "All_10cm_T0": all_10cm_t0,
            "Q1_PrevLeader_Wronged": q1_all,
            "Q1_PrevLeader_20cm": q1_20cm,
            "Q1_PrevLeader_10cm": q1_10cm,
            "Q1_PrevLeader_InstCore": q1_inst_core,
            "Q1_PrevLeader_T0Ignite": q1_t0_ignite,
            "Q1_PrevLeader_20cm_Sweet": q1_20cm_t0_gap,
            "Q1_PrevLeader_Inst_Sweet": q1_inst_t0_gap,
            "Q2_PolicyNamed": q2_named,
            "Q2_PolicyNamed_T0": q2_named_t0,
            "Q3_DeepOversold_20cmTech": q3_deep_tech,
            "Q3_PureOversold_NoLeader": q3_pure_junk_oversold,
            "Q4_Resilient_Mainline": q4_resilient,
            "Q5_LightFund_FreshFace": q5_fresh,
            "Q6a_Broker_Fintech_All": q6a_broker_fintech,
            "Q6a_Broker_10cm": q6a_broker_10cm,
            "Q6b_Semi_Compute_20cm": q6b_semi_20cm,
        }

    # ------------------------------------------------------------------
    # PART 3: Evaluate Every Trigger Rule on Market + Oracle Ceiling + Q1..Q6
    # ------------------------------------------------------------------
    print("[Step2] Evaluating trigger gradient & 10Y / 5Y episode returns...", flush=True)
    trigger_summary = []
    for rname, mask in trigger_defs.items():
        eps = dedup_episodes_by_rule[rname]
        eps_2126 = [d for d in eps if d >= "2021-01-01"]
        eps_by_yr = {}
        for d in eps:
            yr = d[:4]
            eps_by_yr[yr] = eps_by_yr.get(yr, 0) + 1

        # Compute episode stats across 2021-2026 (focus) and 2016-2026
        def _eval_ep_list(ep_list: list[str]):
            if not ep_list:
                return {}
            c300_20, ew_20, top1_20, top3_20, top1_20_sweet = [], [], [], [], []
            q1_mean20, q1_wr20, q1_top1_20, q1_top3_20 = [], [], [], []
            q1_20_wr, q1_20_ret = [], []
            for d in ep_list:
                mi = sl_d2i.get(d)
                pi = pit_d2i.get(d)
                if mi is None or pi is None:
                    continue
                # Index 20d from T+1 open
                if pi + 20 < len(pit):
                    o_c3 = pit.at[pi + 1, "csi300_open"]
                    c_c3 = pit.at[pi + 20, "csi300_close"]
                    if pd.notna(o_c3) and pd.notna(c_c3) and o_c3 > 0:
                        c300_20.append(float(c_c3 / o_c3 - 1.0))

                f20 = sl["fwd_20d"][mi]
                buy_liq = sl["buyable_T1"][mi] & (bt_w2b != 2) & (np.nan_to_num(sl["float_mv_yi"][mi]) >= 30.0) & (np.nan_to_num(sl["amt20_yi"][mi]) >= 1.0)
                v_f20 = f20[buy_liq]
                v_f20 = v_f20[np.isfinite(v_f20)]
                if len(v_f20) > 0:
                    ew_20.append(float(np.mean(v_f20)))
                    sv = np.sort(v_f20)[::-1]
                    top1_20.append(float(sv[0]))
                    top3_20.append(float(np.mean(sv[:3])))

                # Sweet-gap buyable Oracle
                gap_ok = buy_liq & (np.nan_to_num(sl["t1_gap"][mi], nan=9.9) <= 0.055) & (np.nan_to_num(sl["t1_gap"][mi], nan=-9.9) >= -0.03)
                v_sw = f20[gap_ok]
                v_sw = v_sw[np.isfinite(v_sw)]
                if len(v_sw) > 0:
                    top1_20_sweet.append(float(np.max(v_sw)))

                masks = _build_archetype_masks(d)
                m_q1 = masks["Q1_PrevLeader_T0Ignite"]
                r_q1 = f20[m_q1]
                r_q1 = r_q1[np.isfinite(r_q1)]
                if len(r_q1) > 0:
                    q1_mean20.append(float(np.mean(r_q1)))
                    q1_wr20.append(float(np.mean(r_q1 > COST_RT)))

                # Score-ranked Top1/Top3 within Q1_PrevLeader_Wronged + 20cm + T0 sweet!
                m_q1s = masks["Q1_PrevLeader_20cm_Sweet"]
                idx_s = np.flatnonzero(m_q1s & np.isfinite(f20))
                if len(idx_s) > 0:
                    # Strictly causal ranking score: 0.4 * max_ret40_past_250 + 0.4 * (-dd120) + 0.2 * r1
                    mr40_s = np.nan_to_num(sl["max_ret40_past_250"][mi, idx_s])
                    dd_s = -np.nan_to_num(sl["dd_from_hi120"][mi, idx_s])
                    r1_s = np.nan_to_num(sl["ret_1d"][mi, idx_s])
                    sc_s = 0.4 * mr40_s + 0.4 * dd_s + 0.5 * r1_s
                    ord_s = idx_s[np.argsort(-sc_s)]
                    r_top1 = float(f20[ord_s[0]] - COST_RT)
                    r_top3 = float(np.mean(f20[ord_s[:3]]) - COST_RT)
                    q1_top1_20.append(r_top1)
                    q1_top3_20.append(r_top3)
                    q1_20_wr.append(1.0 if r_top1 > 0 else 0.0)
                    q1_20_ret.append((d[:4], r_top1, r_top3))

            # Annual compounded Q1 Top1 & Oracle Top3 in 2021-2026
            ann_q1_top1 = {}
            ann_q1_top3 = {}
            for yr in ("2021", "2022", "2023", "2024", "2025", "2026"):
                y_r1 = [x[1] for x in q1_20_ret if x[0] == yr]
                y_r3 = [x[2] for x in q1_20_ret if x[0] == yr]
                ann_q1_top1[yr] = round((float(np.prod(1.0 + np.array(y_r1))) - 1.0) * 100.0, 1) if y_r1 else 0.0
                ann_q1_top3[yr] = round((float(np.prod(1.0 + np.array(y_r3))) - 1.0) * 100.0, 1) if y_r3 else 0.0

            return {
                "n_eps": len(ep_list),
                "csi300_20d_mean_pct": round(float(np.mean(c300_20)) * 100.0, 2) if c300_20 else None,
                "csi300_20d_wr_pct": round(float(np.mean(np.array(c300_20) > 0)) * 100.0, 1) if c300_20 else None,
                "alla_ew_20d_mean_pct": round(float(np.mean(ew_20)) * 100.0, 2) if ew_20 else None,
                "alla_ew_20d_wr_pct": round(float(np.mean(np.array(ew_20) > 0)) * 100.0, 1) if ew_20 else None,
                "oracle_top1_20d_mean_pct": round(float(np.mean(top1_20)) * 100.0, 1) if top1_20 else None,
                "oracle_top3_20d_mean_pct": round(float(np.mean(top3_20)) * 100.0, 1) if top3_20 else None,
                "oracle_sweet_top1_20d_pct": round(float(np.mean(top1_20_sweet)) * 100.0, 1) if top1_20_sweet else None,
                "q1_pool_20d_mean_pct": round(float(np.mean(q1_mean20)) * 100.0, 2) if q1_mean20 else None,
                "q1_pool_20d_wr_pct": round(float(np.mean(q1_wr20)) * 100.0, 1) if q1_wr20 else None,
                "q1_20cm_top1_n": len(q1_top1_20),
                "q1_20cm_top1_mean_pct": round(float(np.mean(q1_top1_20)) * 100.0, 2) if q1_top1_20 else None,
                "q1_20cm_top1_wr_pct": round(float(np.mean(q1_20_wr)) * 100.0, 1) if q1_20_wr else None,
                "q1_20cm_top3_mean_pct": round(float(np.mean(q1_top3_20)) * 100.0, 2) if q1_top3_20 else None,
                "q1_20cm_top3_wr_pct": round(float(np.mean(np.array(q1_top3_20) > 0)) * 100.0, 1) if q1_top3_20 else None,
                "ann_q1_top1_pct": ann_q1_top1,
                "ann_q1_top3_pct": ann_q1_top3,
            }

        trigger_summary.append({
            "rule": rname,
            "raw_days_16_26": int(mask.sum()),
            "eps_16_26": len(eps),
            "eps_21_26": len(eps_2126),
            "eps_by_yr": eps_by_yr,
            "ep_dates_21_26": eps_2126,
            "stats_16_26": _eval_ep_list(eps),
            "stats_21_26": _eval_ep_list(eps_2126),
        })

    # ------------------------------------------------------------------
    # PART 4: Episode-by-Episode Surge Kings Top 20 (20cm vs 10cm) on Major Episodes
    # ------------------------------------------------------------------
    # Major canonical policy-bottom episodes (2018-2026, focus 2021-2026)
    MAJOR_EPISODES = [
        ("2018-10-19", "BEAR_BOTTOM", "2018刘鹤副总理+一行两会联合喊话"),
        ("2019-02-25", "REVERSAL_BULL", "2019金融供给侧改革超级放量起爆"),
        ("2020-02-04", "REVERSAL_BULL", "2020疫情黄金坑央行万亿流动性反转"),
        ("2022-03-16", "BEAR_BOTTOM", "2022.03金融委会议托底(V3=62)"),
        ("2022-04-27", "BEAR_BOTTOM", "2022.04疫后复工+政治局前夜(V3=74)"),
        ("2022-11-01", "REVERSAL_BULL", "2022.11防控优化+地产金融16条前夜"),
        ("2023-07-24", "BEAR_BOTTOM", "2023.07政治局首提活跃资本市场"),
        ("2023-08-28", "BEAR_BOTTOM", "2023.08印花税减半+IPO收紧(当日高开)"),
        ("2024-02-06", "BEAR_BOTTOM", "2024.02微盘危机中央汇金扩大增持(V3=85)"),
        ("2024-06-24", "BEAR_BOTTOM", "2024.06沪深300五连阴国家队V3=81护盘"),
        ("2024-09-24", "REVERSAL_BULL", "2024.924国新办5000亿SFISF+政治局加开(V3=73)"),
        ("2024-09-30", "REVERSAL_BULL", "2024.09.30历史天量2.6万亿沸腾(前日已涨停多)"),
        ("2025-04-08", "REVERSAL_BULL", "2025.04关税冲击汇金类平准基金873亿护盘(V3=87)"),
        ("2026-04-08", "REVERSAL_BULL", "2026.04宽基ETF放量1.9x+超级大涨(V3=66)"),
        ("2026-07-20", "BEAR_BOTTOM", "2026.07国新诚通600亿联合增持后次日(V3=72于7-17)"),
        ("2026-10-09", "BEAR_BOTTOM", "2026.10节后首日护盘(V3=72)"),
    ]

    print("[Step2] Anatomy of Major Policy Bottom Episodes (Top 20 Surge Kings 20cm & 10cm)...", flush=True)
    episodes_dna = []
    for d, regime_cls, desc in MAJOR_EPISODES:
        if d not in sl_d2i or d not in pit_d2i:
            continue
        mi = sl_d2i[d]
        pi = pit_d2i[d]
        p_row = pit.iloc[pi]
        aux = aux_by_date[d]

        buy = sl["buyable_T1"][mi]
        is_20 = np.array([str(t).startswith(("688", "689")) for t in tickers_w2b], dtype=bool)
        if d >= "2020-08-24":
            is_20 = is_20 | np.array([str(t).startswith(("300", "301")) for t in tickers_w2b], dtype=bool)
        is_10 = (bt_w2b != 2) & (~is_20)
        fmv = np.nan_to_num(sl["float_mv_yi"][mi], nan=0.0)
        amt20 = np.nan_to_num(sl["amt20_yi"][mi], nan=0.0)
        trad = sl["tradable_T"][mi]
        liq = buy & (bt_w2b != 2) & (fmv >= 20.0) & (amt20 >= 0.8)

        unbuyable_zt_cnt = int((trad & (bt_w2b != 2) & (~buy)).sum())
        buyable_20_cnt = int((liq & is_20).sum())
        buyable_10_cnt = int((liq & is_10).sum())

        def _top_k_list(board_mask: np.ndarray, horizon_col: str = "fwd_20d", top_n: int = 10):
            arr_h = sl[horizon_col][mi]
            idx = np.flatnonzero(liq & board_mask & np.isfinite(arr_h))
            if len(idx) == 0:
                return []
            vals = arr_h[idx]
            ord_i = idx[np.argsort(-vals)][:top_n]
            rows_t = []
            for rk, j in enumerate(ord_i, start=1):
                c6 = str(codes_w2b[j])
                sw2_id = int(min(max(0, sl["sw_l2"][mi, j]), len(sw2_names)))
                sw2_s = sw2_arr_names[sw2_id]
                mr40_v = float(sl["max_ret40_past_250"][mi, j]) if np.isfinite(sl["max_ret40_past_250"][mi, j]) else None
                dd120_v = float(sl["dd_from_hi120"][mi, j]) if np.isfinite(sl["dd_from_hi120"][mi, j]) else None
                dma60_v = float(sl["dist_ma60"][mi, j]) if np.isfinite(sl["dist_ma60"][mi, j]) else None
                is_prev_ldr = bool(mr40_v is not None and mr40_v >= 0.40 and dd120_v is not None and dd120_v <= -0.20)
                rows_t.append({
                    "rank": rk,
                    "ticker": str(tickers_w2b[j]),
                    "name": names_map.get(c6, c6),
                    "sw2": str(sw2_s),
                    "float_mv_yi": round(float(fmv[j]), 1),
                    "t0_ret_pct": round(float(sl["ret_1d"][mi, j]) * 100.0, 2) if np.isfinite(sl["ret_1d"][mi, j]) else None,
                    "t1_gap_pct": round(float(sl["t1_gap"][mi, j]) * 100.0, 2) if np.isfinite(sl["t1_gap"][mi, j]) else None,
                    "fwd_5d_pct": round(float(sl["fwd_5d"][mi, j]) * 100.0, 1) if np.isfinite(sl["fwd_5d"][mi, j]) else None,
                    "fwd_10d_pct": round(float(sl["fwd_10d"][mi, j]) * 100.0, 1) if np.isfinite(sl["fwd_10d"][mi, j]) else None,
                    "fwd_20d_pct": round(float(sl["fwd_20d"][mi, j]) * 100.0, 1) if np.isfinite(sl["fwd_20d"][mi, j]) else None,
                    "fwd_40d_pct": round(float(sl["fwd_40d"][mi, j]) * 100.0, 1) if np.isfinite(sl["fwd_40d"][mi, j]) else None,
                    "max_ret40_past_250_pct": round(mr40_v * 100.0, 1) if mr40_v is not None else None,
                    "dd_from_hi120_pct": round(dd120_v * 100.0, 1) if dd120_v is not None else None,
                    "dist_ma60_pct": round(dma60_v * 100.0, 1) if dma60_v is not None else None,
                    "fund_cnt": int(aux["fund_cnt"][j]),
                    "fund_max2y": int(aux["fund_max2y"][j]),
                    "is_prev_leader_wronged": is_prev_ldr,
                })
            return rows_t

        # Archetype snapshot on this episode
        masks = _build_archetype_masks(d)
        arch_ep = {}
        for aname in ("All_20cm", "All_10cm", "Q1_PrevLeader_Wronged", "Q1_PrevLeader_20cm", "Q1_PrevLeader_20cm_Sweet",
                      "Q2_PolicyNamed", "Q3_DeepOversold_20cmTech", "Q4_Resilient_Mainline", "Q5_LightFund_FreshFace",
                      "Q6a_Broker_10cm", "Q6b_Semi_Compute_20cm"):
            am = masks[aname]
            r20_a = sl["fwd_20d"][mi, am]
            r20_a = r20_a[np.isfinite(r20_a)]
            arch_ep[aname] = {
                "n": int(len(r20_a)),
                "mean_20d_pct": round(float(np.mean(r20_a)) * 100.0, 2) if len(r20_a) else None,
                "wr_20d_pct": round(float(np.mean(r20_a > 0)) * 100.0, 1) if len(r20_a) else None,
            }

        episodes_dna.append({
            "date": d,
            "regime_class": regime_cls,
            "desc": desc,
            "v3_score_live": float(p_row["v3_score_live"]) if pd.notna(p_row["v3_score_live"]) else None,
            "v3_score_eod": float(p_row["v3_score_eod"]) if pd.notna(p_row["v3_score_eod"]) else None,
            "etf22_wflow_5d_yi": round(float(p_row["etf22_wflow_5d"]), 1) if pd.notna(p_row["etf22_wflow_5d"]) else None,
            "bench_dd_60d_pct": round(float(p_row["bench_dd_60d"]) * 100.0, 2) if pd.notna(p_row["bench_dd_60d"]) else None,
            "total_amount_yi": round(float(p_row["total_amount_yi"]), 1) if pd.notna(p_row["total_amount_yi"]) else None,
            "mkt_amt_ratio20": round(float(p_row["mkt_amt_ratio20"]), 2) if pd.notna(p_row["mkt_amt_ratio20"]) else None,
            "up_ratio_pct": round(float(p_row["up_ratio"]) * 100.0, 1) if pd.notna(p_row["up_ratio"]) else None,
            "unbuyable_t1_cnt": unbuyable_zt_cnt,
            "buyable_20cm_cnt": buyable_20_cnt,
            "buyable_10cm_cnt": buyable_10_cnt,
            "top20_20cm_20d": _top_k_list(is_20, "fwd_20d", 20),
            "top20_10cm_20d": _top_k_list(is_10, "fwd_20d", 20),
            "top10_20cm_5d": _top_k_list(is_20, "fwd_5d", 10),
            "top10_20cm_40d": _top_k_list(is_20, "fwd_40d", 10),
            "archetypes": arch_ep,
        })

    # ------------------------------------------------------------------
    # PART 5: Full 5+1 Archetype Arena Across Bear Bottoms vs Big Reversal Bottoms
    #         + Slot Concentration (1-slot vs 2-slot vs 3-slot) + 80%+ Win Rate Discovery!
    # ------------------------------------------------------------------
    # Canonical 2021-2026 Policy Bottom cohorts
    BEAR_EPS_2126 = ["2022-03-16", "2022-04-27", "2023-07-24", "2023-08-28", "2024-02-06", "2024-06-24", "2026-07-20", "2026-10-09"]
    REV_EPS_2126 = ["2022-11-01", "2024-09-24", "2025-04-08", "2026-04-08"]
    # Also test G6 Golden Trigger episodes (strictly PIT)
    g6_eps_2126 = [d for d in dedup_episodes_by_rule["G6_V3ge65_or_StrongPol_Epic"] if d >= "2021-01-01"]
    g1_eps_2126 = [d for d in dedup_episodes_by_rule["G1_V3ge60_OvMild_Vol115_Thrust"] if d >= "2021-01-01"]
    v3_65_2126 = [d for d in dedup_episodes_by_rule["T04_V3eod_ge65"] if d >= "2021-01-01"]

    COHORTS = {
        "BEAR_BOTTOM_2126 (8 eps)": BEAR_EPS_2126,
        "REVERSAL_BIG_2126 (4 eps)": REV_EPS_2126,
        "UNION_CANONICAL_2126 (12 eps)": sorted(BEAR_EPS_2126 + REV_EPS_2126),
        "PIT_G6_Golden_2126": g6_eps_2126,
        "PIT_G1_V3VolThrust_2126": g1_eps_2126,
        "PIT_V3ge65_Pure_2126": v3_65_2126,
    }

    ARCH_LIST = [
        "All_20cm", "All_10cm", "All_20cm_T0", "All_10cm_T0",
        "Q1_PrevLeader_Wronged", "Q1_PrevLeader_20cm", "Q1_PrevLeader_10cm",
        "Q1_PrevLeader_InstCore", "Q1_PrevLeader_T0Ignite",
        "Q1_PrevLeader_20cm_Sweet", "Q1_PrevLeader_Inst_Sweet",
        "Q2_PolicyNamed", "Q2_PolicyNamed_T0",
        "Q3_DeepOversold_20cmTech", "Q3_PureOversold_NoLeader",
        "Q4_Resilient_Mainline", "Q5_LightFund_FreshFace",
        "Q6a_Broker_Fintech_All", "Q6a_Broker_10cm", "Q6b_Semi_Compute_20cm",
    ]

    arena_results = {}
    for cname, ep_list in COHORTS.items():
        c_res = {}
        for aname in ARCH_LIST:
            ep_means_5, ep_means_10, ep_means_20, ep_means_40 = [], [], [], []
            ep_wr20, top1_rets, top2_rets, top3_rets = [], [], [], []
            all_pool_20 = []
            for d in ep_list:
                if d not in sl_d2i:
                    continue
                mi = sl_d2i[d]
                masks = _build_archetype_masks(d)
                m = masks[aname]
                if not np.any(m):
                    continue
                f5, f10, f20, f40 = sl["fwd_5d"][mi, m], sl["fwd_10d"][mi, m], sl["fwd_20d"][mi, m], sl["fwd_40d"][mi, m]
                v5, v10, v20, v40 = f5[np.isfinite(f5)], f10[np.isfinite(f10)], f20[np.isfinite(f20)], f40[np.isfinite(f40)]
                if len(v5):
                    ep_means_5.append(float(np.mean(v5)))
                if len(v10):
                    ep_means_10.append(float(np.mean(v10)))
                if len(v20):
                    ep_means_20.append(float(np.mean(v20)))
                    ep_wr20.append(float(np.mean(v20 > COST_RT)))
                    all_pool_20.extend(v20.tolist())
                if len(v40):
                    ep_means_40.append(float(np.mean(v40)))

                # Causal ranking inside archetype for 1-slot / 2-slot / 3-slot comparison
                idx = np.flatnonzero(m & np.isfinite(sl["fwd_20d"][mi]))
                if len(idx) > 0:
                    mr40_i = np.nan_to_num(sl["max_ret40_past_250"][mi, idx])
                    dd_i = -np.nan_to_num(sl["dd_from_hi120"][mi, idx])
                    r1_i = np.nan_to_num(sl["ret_1d"][mi, idx])
                    fc_i = np.log1p(np.maximum(0.0, aux_by_date[d]["fund_cnt"][idx]))
                    sc_i = 0.35 * mr40_i + 0.35 * dd_i + 0.30 * r1_i + 0.04 * fc_i
                    ord_i = idx[np.argsort(-sc_i)]
                    r_arr = sl["fwd_20d"][mi, ord_i] - COST_RT
                    top1_rets.append(float(r_arr[0]))
                    top2_rets.append(float(np.mean(r_arr[:2])))
                    top3_rets.append(float(np.mean(r_arr[:3])))

            arr_pool = np.array(all_pool_20, dtype=float)
            c_res[aname] = {
                "n_eps_with_cands": len(ep_means_20),
                "n_stock_obs": len(all_pool_20),
                "ew_5d_pct": round(float(np.mean(ep_means_5)) * 100.0, 2) if ep_means_5 else None,
                "ew_10d_pct": round(float(np.mean(ep_means_10)) * 100.0, 2) if ep_means_10 else None,
                "ew_20d_pct": round(float(np.mean(ep_means_20)) * 100.0, 2) if ep_means_20 else None,
                "ew_40d_pct": round(float(np.mean(ep_means_40)) * 100.0, 2) if ep_means_40 else None,
                "pool_20d_median_pct": round(float(np.median(arr_pool)) * 100.0, 2) if len(arr_pool) else None,
                "pool_20d_wr_pct": round(float(np.mean(arr_pool > COST_RT)) * 100.0, 1) if len(arr_pool) else None,
                "pool_20d_p90_pct": round(float(np.percentile(arr_pool, 90)) * 100.0, 1) if len(arr_pool) else None,
                "top1_20d_mean_pct": round(float(np.mean(top1_rets)) * 100.0, 2) if top1_rets else None,
                "top1_20d_wr_pct": round(float(np.mean(np.array(top1_rets) > 0)) * 100.0, 1) if top1_rets else None,
                "top2_20d_mean_pct": round(float(np.mean(top2_rets)) * 100.0, 2) if top2_rets else None,
                "top2_20d_wr_pct": round(float(np.mean(np.array(top2_rets) > 0)) * 100.0, 1) if top2_rets else None,
                "top3_20d_mean_pct": round(float(np.mean(top3_rets)) * 100.0, 2) if top3_rets else None,
                "top3_20d_wr_pct": round(float(np.mean(np.array(top3_rets) > 0)) * 100.0, 1) if top3_rets else None,
            }
        arena_results[cname] = c_res

    # ------------------------------------------------------------------
    # PART 6: Search High-Win-Rate (>=80%) Golden Trigger x Archetype Matrix + Annual Ceiling
    # ------------------------------------------------------------------
    print("[Step2] Testing Trigger x Archetype combinations for >=80% Win Rate & +200%+ ceiling...", flush=True)
    missing_g = set()
    for mask in golden_rules.values():
        for i in np.flatnonzero(mask):
            d = pit_dates[i]
            if d >= "2021-01-01" and d <= "2026-11-26" and d not in sl_d2i:
                missing_g.add(d)
    assert len(missing_g) == 0, f"Missing golden dates: {missing_g}"

    golden_matrix = []
    # Also test stock selection rules inside each episode:
    # S_A: Q1_PrevLeader_20cm_Sweet (PrevLeader>=40%, dd120<=-20%, 20cm, T0>=5%, gap [-2%, +5.5%])
    # S_B: Q1_PrevLeader_Inst_Sweet (PrevLeader>=35%, dd120<=-20%, fund>=15, T0>=3.5%, gap [-2%, +5%])
    # S_C: Q1_PrevLeader_20cm_RevPos (PrevLeader>=40%, dd120<=-20%, 20cm, rev_yoy>=10%, T0>=5%, gap [-2%, +5.5%])
    # S_D: All_20cm_PrevLdr_LightFund (PrevLeader>=35%, dd120<=-20%, 20cm, 1<=fund<=80, gap [-2%, +5.5%])
    # S_E: Semi_Compute_20cm_Wronged (20cm Semi/Compute + dd120<=-20% + T0>=5% + gap [-2%, +5.5%])
    for gname, gmask in golden_rules.items():
        raw_dts = [pit_dates[i] for i in np.flatnonzero(gmask) if "2021-01-01" <= pit_dates[i] <= "2026-11-26" and pit_dates[i] in sl_d2i]
        eps = dedup_episodes(raw_dts, pit_d2i, gap_td=10)
        for d in eps:
            if d not in aux_by_date:
                fc, fmax2y, hp, rvy, npy = query_pit_fund_and_fin(d, codes_w2b, fh_map, fn_map)
                is_ft = np.array([(str(c6) in kpl_fintech_first and kpl_fintech_first[str(c6)] <= d) for c6 in codes_w2b], dtype=bool)
                aux_by_date[d] = {"fund_cnt": fc, "fund_max2y": fmax2y, "hold_pct": hp, "rev_yoy": rvy, "np_yoy": npy, "is_fintech_kpl": is_ft}

        for sname in ("S_A_PrevLdr20_Sweet", "S_B_PrevLdrInst_Sweet", "S_C_PrevLdr20_Rev10", "S_D_PrevLdr20_MidFund", "S_E_Semi20_Wronged"):
            ep_trades = []
            for d in eps:
                mi = sl_d2i[d]
                aux = aux_by_date[d]
                buy = sl["buyable_T1"][mi] & (bt_w2b != 2) & (np.nan_to_num(sl["float_mv_yi"][mi]) >= 30.0) & (np.nan_to_num(sl["amt20_yi"][mi]) >= 1.5) & (np.nan_to_num(sl["days_listed"][mi]) >= 60)
                is_20 = np.array([str(t).startswith(("688", "689", "300", "301")) for t in tickers_w2b], dtype=bool)
                mr40 = np.nan_to_num(sl["max_ret40_past_250"][mi], nan=0.0)
                dd120 = np.nan_to_num(sl["dd_from_hi120"][mi], nan=0.0)
                r1 = np.nan_to_num(sl["ret_1d"][mi], nan=0.0)
                gap = np.nan_to_num(sl["t1_gap"][mi], nan=9.9)
                fc = aux["fund_cnt"]
                fmax2y = aux["fund_max2y"]
                rvy = np.nan_to_num(aux["rev_yoy"], nan=-999.0)
                sw2_id = np.clip(sl["sw_l2"][mi], 0, len(sw2_names))
                is_semi = is_semi_sw2_id[sw2_id]

                if sname == "S_A_PrevLdr20_Sweet":
                    m = buy & is_20 & (mr40 >= 0.40) & (dd120 <= -0.20) & ((fc >= 8) | (fmax2y >= 10) | (np.nan_to_num(sl["amt20_yi"][mi]) >= 3.0)) & (r1 >= 0.05) & (gap >= -0.02) & (gap <= 0.055)
                elif sname == "S_B_PrevLdrInst_Sweet":
                    m = buy & (mr40 >= 0.35) & (dd120 <= -0.20) & ((fc >= 15) | (fmax2y >= 20)) & (r1 >= 0.035) & (gap >= -0.02) & (gap <= 0.05)
                elif sname == "S_C_PrevLdr20_Rev10":
                    m = buy & is_20 & (mr40 >= 0.40) & (dd120 <= -0.20) & (rvy >= 10.0) & (r1 >= 0.05) & (gap >= -0.02) & (gap <= 0.055)
                elif sname == "S_D_PrevLdr20_MidFund":
                    m = buy & is_20 & (mr40 >= 0.35) & (dd120 <= -0.20) & (fc >= 3) & (fc <= 80) & (r1 >= 0.05) & (gap >= -0.02) & (gap <= 0.055)
                else:
                    m = buy & is_20 & is_semi & (dd120 <= -0.20) & (r1 >= 0.05) & (gap >= -0.02) & (gap <= 0.055)

                f20 = sl["fwd_20d"][mi]
                f10 = sl["fwd_10d"][mi]
                idx = np.flatnonzero(m & np.isfinite(f20))
                if len(idx) == 0:
                    continue
                sc = 0.40 * mr40[idx] + 0.40 * (-dd120[idx]) + 0.30 * r1[idx] + 0.03 * np.log1p(fc[idx])
                ord_i = idx[np.argsort(-sc)]
                r1_net = float(f20[ord_i[0]] - COST_RT)
                r2_net = float(np.mean(f20[ord_i[:2]]) - COST_RT)
                r3_net = float(np.mean(f20[ord_i[:3]]) - COST_RT)
                r1_10d = float(f10[ord_i[0]] - COST_RT) if np.isfinite(f10[ord_i[0]]) else r1_net
                ep_trades.append({
                    "date": d, "yr": d[:4],
                    "top1_ticker": str(tickers_w2b[ord_i[0]]),
                    "top1_name": names_map.get(str(codes_w2b[ord_i[0]]), ""),
                    "r1_20d": r1_net, "r2_20d": r2_net, "r3_20d": r3_net, "r1_10d": r1_10d,
                })
            if ep_trades:
                arr1 = np.array([t["r1_20d"] for t in ep_trades])
                arr2 = np.array([t["r2_20d"] for t in ep_trades])
                arr3 = np.array([t["r3_20d"] for t in ep_trades])
                arr10 = np.array([t["r1_10d"] for t in ep_trades])
                ann1 = {yr: round((float(np.prod(1.0 + np.array([t["r1_20d"] for t in ep_trades if t["yr"] == yr]))) - 1.0) * 100.0, 1) for yr in ("2022", "2023", "2024", "2025", "2026")}
                ann2 = {yr: round((float(np.prod(1.0 + np.array([t["r2_20d"] for t in ep_trades if t["yr"] == yr]))) - 1.0) * 100.0, 1) for yr in ("2022", "2023", "2024", "2025", "2026")}
                golden_matrix.append({
                    "trigger": gname, "selector": sname, "n_eps": len(ep_trades), "eps_dates": [t["date"] for t in ep_trades],
                    "top1_20d_wr_pct": round(float(np.mean(arr1 > 0)) * 100.0, 1),
                    "top1_20d_mean_pct": round(float(np.mean(arr1)) * 100.0, 2),
                    "top1_10d_wr_pct": round(float(np.mean(arr10 > 0)) * 100.0, 1),
                    "top1_10d_mean_pct": round(float(np.mean(arr10)) * 100.0, 2),
                    "top2_20d_wr_pct": round(float(np.mean(arr2 > 0)) * 100.0, 1),
                    "top2_20d_mean_pct": round(float(np.mean(arr2)) * 100.0, 2),
                    "top3_20d_wr_pct": round(float(np.mean(arr3 > 0)) * 100.0, 1),
                    "top3_20d_mean_pct": round(float(np.mean(arr3)) * 100.0, 2),
                    "ann_top1_pct": ann1, "ann_top2_pct": ann2,
                    "sample_picks": [(t["date"], t["top1_ticker"], t["top1_name"], round(t["r1_20d"] * 100.0, 1)) for t in ep_trades],
                })

    # ------------------------------------------------------------------
    # PART 7: Flash News Overnight/Weekend Validation & 2026-11-19..27 Live Alignment
    # ------------------------------------------------------------------
    fn_val_dates = [
        "2023-07-25", "2023-08-28", "2023-10-24", "2024-02-06", "2024-02-07",
        "2024-04-15", "2024-09-24", "2024-09-25", "2024-09-27", "2025-04-08", "2026-04-08",
    ]
    fn_val = []
    for d in fn_val_dates:
        if d in pit_d2i:
            r = pit.iloc[pit_d2i[d]]
            fn_val.append({
                "date": d,
                "fn_ov_policy_pulse_cnt": int(r["fn_ov_policy_pulse_cnt"]) if pd.notna(r["fn_ov_policy_pulse_cnt"]) else None,
                "fn_ov_policy_pulse_z20": round(float(r["fn_ov_policy_pulse_z20"]), 2) if pd.notna(r["fn_ov_policy_pulse_z20"]) else None,
                "fn_ov_rescue_pz_cnt": int(r["fn_ov_rescue_pz_cnt"]) if pd.notna(r["fn_ov_rescue_pz_cnt"]) else None,
                "fn_eod_policy_pulse_z20": round(float(r["fn_eod_policy_pulse_z20"]), 2) if pd.notna(r["fn_eod_policy_pulse_z20"]) else None,
                "me_open_rescue_weight_1d": round(float(r["me_open_rescue_weight_1d"]), 1),
            })

    # 2026-11-19..27 Live status & Monday 2026-11-30 Top PrevRound_Leader_Wronged 20cm candidates!
    nov26_window = pit[pit["date"] >= "2026-11-18"][[
        "date", "v3_score_live", "v3_score_eod", "etf22_wflow_yi", "etf22_wflow_5d",
        "etf_max_spike", "total_amount_yi", "mkt_amt_ratio20", "mkt_amt_jump_1d",
        "bench_dd_60d", "pct_above_ma20", "pct_new_low_250d", "up_ratio", "zt_cnt", "dt_cnt",
        "csi300_cc_ret", "chinext_cc_ret", "star50_cc_ret",
        "me_t_is_rescue_5d", "me_t_is_hard_rescue_5d", "me_t_rescue_weight_5d",
    ]].to_dict(orient="records")

    # Compare 2026-11-27 against 2016-2026 distribution
    v3_live_all = pit["v3_score_live"].dropna()
    v3_eod_all = pit["v3_score_eod"].dropna()
    nov27_row = pit.iloc[-1]

    # Screen actual 2026-11-27 stocks for Monday 2026-11-30 using W2B_MMAP up to 11-26 + a_daily 11-27 + today_20261127_features!
    tf27 = pd.read_parquet(MON_DIR / "today_20261127_features.parquet")
    # Compute max_ret40_past_250 & dd120 up to 2026-11-26 from sl (Wait: 2026-11-25 is in target_dates! Let's compute exact up to 2026-11-26!)
    # Even cleaner: load ac_ff from W2B_MMAP at last index -1 (2026-11-26) and merge 2026-11-27 from tf27!
    mi_26 = sl_d2i["2026-11-25"] if "2026-11-25" in sl_d2i else -1
    # Direct chunked scan on last index T-1 (2026-11-26) for max_ret40_past_250 & hi120
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    mr40_26 = np.full(len(codes_w2b), np.nan, dtype=np.float32)
    hi120_26 = np.full(len(codes_w2b), np.nan, dtype=np.float32)
    T_w2b = ac_mm.shape[0]
    for c0 in range(0, len(codes_w2b), 1000):
        c1 = min(len(codes_w2b), c0 + 1000)
        ac_sub = pd.DataFrame(np.where(ht_mm[T_w2b - 270 :, c0:c1], ac_mm[T_w2b - 270 :, c0:c1], np.nan)).ffill().to_numpy(dtype=np.float32)
        r40_s = ac_sub[40:] / ac_sub[:-40] - 1.0
        mr40_26[c0:c1] = np.nanmax(r40_s[:-15], axis=0)
        hi120_26[c0:c1] = np.nanmax(ac_sub[-120:], axis=0)

    c6_to_j = {str(c): j for j, c in enumerate(codes_w2b)}
    tf27["c6"] = tf27["c6"].astype(str).str.zfill(6)
    tf27["mr40_past_250"] = [float(mr40_26[c6_to_j[c]]) if c in c6_to_j else np.nan for c in tf27["c6"]]
    cand27 = tf27[
        (tf27["is_20cm"] == 1)
        & (tf27["is_st"] == 0)
        & (tf27["is_zt_t0"] == 0)
        & (tf27["float_mv_yi"] >= 40.0)
        & (tf27["amt20_pre_yi"] >= 2.0)
        & (tf27["mr40_past_250"] >= 0.40)
        & (tf27["dist_hi250_t0"] <= -0.20)
        & (tf27["ret_t0"] >= 0.05)
    ].copy()
    cand27["score_q1"] = (
        0.40 * cand27["mr40_past_250"].fillna(0.0)
        + 0.40 * (-cand27["dist_hi250_t0"].fillna(0.0))
        + 0.30 * cand27["ret_t0"].fillna(0.0)
        + 0.03 * np.log1p(cand27["fund_cnt"].fillna(0.0))
    )
    cand27 = cand27.sort_values("score_q1", ascending=False).head(15)
    mon_top15 = []
    for _, r in cand27.iterrows():
        mon_top15.append({
            "c6": r["c6"], "name": r["name"], "sw2": r.get("sw2", ""), "sw3": r.get("sw3", ""),
            "close": round(float(r["close"]), 2), "ret_1d_pct": round(float(r["ret_t0"]) * 100.0, 2),
            "float_mv_yi": round(float(r["float_mv_yi"]), 1), "amt_yi": round(float(r["amount_yi"]), 2),
            "ret_20d_pre_pct": round(float(r["ret_20d_pre"]) * 100.0, 1),
            "dist_hi250_pct": round(float(r["dist_hi250_t0"]) * 100.0, 1),
            "mr40_past_250_pct": round(float(r["mr40_past_250"]) * 100.0, 1),
            "fund_cnt": int(r["fund_cnt"]) if pd.notna(r["fund_cnt"]) else 0,
            "rev_yoy_pct": round(float(r["rev_yoy"]), 1) if pd.notna(r["rev_yoy"]) else None,
        })

    # Save master JSON
    payload = {
        "meta": {
            "pit_rows": int(len(pit)),
            "pit_date_range": [str(pit_dates[0]), str(pit_dates[-1])],
            "peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "trigger_summary": trigger_summary,
        "episodes_dna": episodes_dna,
        "archetype_arena": arena_results,
        "golden_80pct_matrix": sorted(golden_matrix, key=lambda x: (x["top1_20d_wr_pct"], x["top1_20d_mean_pct"]), reverse=True),
        "flash_news_validation": fn_val,
        "nov_2026_window": nov26_window,
        "nov27_percentile_check": {
            "v3_live_59_pct": round(float((v3_live_all <= 59).mean()) * 100.0, 1),
            "v3_eod_82_peak_1120_pct": round(float((v3_eod_all <= 82).mean()) * 100.0, 1),
            "etf22_wflow_5d_peak_1539_pct": round(float((pit["etf22_wflow_5d"].dropna() <= 1539.6).mean()) * 100.0, 1),
            "nov27_amt_ratio20": round(float(nov27_row["mkt_amt_ratio20"]), 2),
            "nov27_amt_jump_1d": round(float(nov27_row["mkt_amt_jump_1d"]), 2),
            "nov27_up_ratio_pct": round(float(nov27_row["up_ratio"]) * 100.0, 1),
            "nov27_zt_cnt": int(nov27_row["zt_cnt"]),
        },
        "monday_20261130_q1_prevleader_candidates": mon_top15,
    }
    with open(OUT_DIR / "policy_bottom_episodes_dna.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"[Step2 DONE] Saved policy_bottom_episodes_dna.json | RSS={rss_mb()} MB | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

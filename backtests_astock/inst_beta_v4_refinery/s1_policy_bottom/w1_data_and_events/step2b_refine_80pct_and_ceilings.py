#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_refine_80pct_and_ceilings.py
Deep refinement on Policy Bottom triggers, Quality-gated PrevRound_Leader_Wronged (>=80% Win Rate),
mr40 bucket monotonicity & non-overlapping ablation, T0 leading mainline gate,
per-year Oracle ceilings (2021-2026 -> +200%+ target analysis), causal MA20 exit, and Monday 2026-11-30 cross-audit.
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
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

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

COST_RT = 0.0030
SEMI_COMPUTE_SW2 = {"半导体", "通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "电子化学品Ⅱ"}
BROKER_SW2 = {"证券Ⅱ", "多元金融"}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def dedup_episodes(dates: list[str], cal_d2i: dict[str, int], gap_td: int = 10) -> list[str]:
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


def load_aux_tables():
    with open(W3_CACHE / "stock_names_map.json", encoding="utf-8") as f:
        names_map = json.load(f)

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

    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_pct_float"],
    )
    fh["code"] = fh["code"].astype(str).str.zfill(6)
    fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    fh = fh.sort_values(["code", "avail", "report_date"]).reset_index(drop=True)
    fh_map = {}
    for c6, grp in fh.groupby("code", sort=False):
        fh_map[c6] = (
            grp["avail"].to_numpy(dtype=str),
            grp["fund_cnt"].fillna(0).to_numpy(dtype=np.float32),
            grp["hold_pct_float"].fillna(0.0).to_numpy(dtype=np.float32),
        )
    del fh

    fn = pd.read_parquet(
        DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "REPORTDATE", "YSTZ", "SJLTZ", "WEIGHTAVG_ROE"],
    )
    fn["code"] = fn["SECURITY_CODE"].astype(str).str.zfill(6)
    fn["ntc"] = pd.to_datetime(fn["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fn = fn.sort_values(["code", "ntc", "REPORTDATE"]).reset_index(drop=True)
    fn_map = {}
    for c6, grp in fn.groupby("code", sort=False):
        fn_map[c6] = (
            grp["ntc"].to_numpy(dtype=str),
            pd.to_numeric(grp["YSTZ"], errors="coerce").to_numpy(dtype=np.float32),
            pd.to_numeric(grp["SJLTZ"], errors="coerce").to_numpy(dtype=np.float32),
            pd.to_numeric(grp["WEIGHTAVG_ROE"], errors="coerce").to_numpy(dtype=np.float32),
        )
    del fn
    gc.collect()
    return names_map, kpl_fintech_first, fh_map, fn_map


def query_pit_aux(date_str: str, codes_w2b: np.ndarray, fh_map: dict, fn_map: dict, kpl_fintech_first: dict):
    n = len(codes_w2b)
    fc = np.zeros(n, dtype=np.float32)
    fmax2y = np.zeros(n, dtype=np.float32)
    rvy = np.full(n, np.nan, dtype=np.float32)
    npy = np.full(n, np.nan, dtype=np.float32)
    roe = np.full(n, np.nan, dtype=np.float32)
    dt_2y = (pd.Timestamp(date_str) - pd.Timedelta(days=730)).strftime("%Y-%m-%d")
    is_ft = np.zeros(n, dtype=bool)
    for j, c6 in enumerate(codes_w2b):
        c6s = str(c6)
        tup = fh_map.get(c6s)
        if tup is not None:
            av, f_arr, _ = tup
            pos = int(np.searchsorted(av, date_str, side="right")) - 1
            if pos >= 0:
                fc[j] = f_arr[pos]
                p0 = int(np.searchsorted(av, dt_2y, side="left"))
                fmax2y[j] = float(np.max(f_arr[p0 : pos + 1])) if p0 <= pos else f_arr[pos]
        ftup = fn_map.get(c6s)
        if ftup is not None:
            ntc, rv, npy_arr, roe_arr = ftup
            pos = int(np.searchsorted(ntc, date_str, side="right")) - 1
            if pos >= 0:
                rvy[j] = rv[pos]
                npy[j] = npy_arr[pos]
                roe[j] = roe_arr[pos]
        if c6s in kpl_fintech_first and kpl_fintech_first[c6s] <= date_str:
            is_ft[j] = True
    return {"fund_cnt": fc, "fund_max2y": fmax2y, "rev_yoy": rvy, "np_yoy": npy, "roe": roe, "is_fintech_kpl": is_ft}


def extract_slices_with_ma20(target_dates: list[str], dates_w2b: np.ndarray) -> dict[str, np.ndarray]:
    t0 = time.time()
    d2i = {str(d): i for i, d in enumerate(dates_w2b)}
    t_indices = np.array([d2i[d] for d in target_dates if d in d2i], dtype=np.int32)
    valid_dates = [d for d in target_dates if d in d2i]
    M = len(t_indices)

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ao_mm = np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    buy_mm = np.load(W2B_RAW / "buyable_T1.npy", mmap_mode="r")
    is_st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")
    fmv_mm = np.load(W2B_RAW / "float_mv_yi.npy", mmap_mode="r")
    r1_mm = np.load(W2B_RAW / "ret_1d.npy", mmap_mode="r")
    r20_mm = np.load(W2B_RAW / "ret_20d.npy", mmap_mode="r")
    sw2_mm = np.load(W2B_RAW / "sw_l2.npy", mmap_mode="r")
    sw3_mm = np.load(W2B_RAW / "sw_l3.npy", mmap_mode="r")
    T_all, N = ac_mm.shape

    out = {
        "dates": np.array(valid_dates, dtype="<U10"),
        "t_indices": t_indices,
        "buyable_T1": buy_mm[t_indices].copy(),
        "is_st": is_st_mm[t_indices].copy(),
        "days_listed": dl_mm[t_indices].copy(),
        "float_mv_yi": fmv_mm[t_indices].copy(),
        "ret_1d": r1_mm[t_indices].copy(),
        "ret_20d": r20_mm[t_indices].copy(),
        "sw_l2": sw2_mm[t_indices].copy(),
        "sw_l3": sw3_mm[t_indices].copy(),
        "amt_yi": (amt_mm[t_indices] / 1e8).astype(np.float32),
    }
    for k in (
        "dd_from_hi120", "dd_from_hi250", "dist_ma20", "dist_ma60",
        "max_ret40_past_250", "amt20_yi", "vol_spike_mean20",
        "t1_gap", "fwd_5d", "fwd_10d", "fwd_20d", "fwd_40d", "exit_ma20_40d", "exit_ma20_days",
    ):
        out[k] = np.full((M, N), np.nan, dtype=np.float32)

    chunk = 1000
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ht_c = ht_mm[:, c0:c1]
        ac_c = ac_mm[:, c0:c1]
        ao_c = ao_mm[:, c0:c1]
        amt_c = amt_mm[:, c0:c1]

        ac_ff = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).ffill().to_numpy(dtype=np.float32)
        exit_m = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).bfill().to_numpy(dtype=np.float32)

        df_ac = pd.DataFrame(ac_ff)
        ma20 = df_ac.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float32)
        ma60 = df_ac.rolling(60, min_periods=40).mean().to_numpy(dtype=np.float32)
        hi120 = df_ac.rolling(120, min_periods=40).max().to_numpy(dtype=np.float32)
        hi250 = df_ac.rolling(250, min_periods=60).max().to_numpy(dtype=np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r40_all = (ac_ff / np.vstack([np.full((40, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-40]]) - 1.0).astype(np.float32)
        max_r40_prev = pd.DataFrame(r40_all).shift(15).rolling(235, min_periods=40).max().to_numpy(dtype=np.float32)

        amt_tr = np.where(ht_c & (amt_c > 0), amt_c, np.nan).astype(np.float32)
        df_amt = pd.DataFrame(amt_tr)
        amt20 = df_amt.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        amt20_prev = df_amt.rolling(20, min_periods=10).mean().shift(1).to_numpy(dtype=np.float32)
        vspk = (amt_c / np.maximum(amt20_prev, 1.0)).astype(np.float32)

        ti = t_indices
        cur_c = ac_ff[ti]
        out["dd_from_hi120"][:, c0:c1] = cur_c / np.maximum(hi120[ti], 1e-6) - 1.0
        out["dd_from_hi250"][:, c0:c1] = cur_c / np.maximum(hi250[ti], 1e-6) - 1.0
        out["dist_ma20"][:, c0:c1] = cur_c / np.maximum(ma20[ti], 1e-6) - 1.0
        out["dist_ma60"][:, c0:c1] = cur_c / np.maximum(ma60[ti], 1e-6) - 1.0
        out["max_ret40_past_250"][:, c0:c1] = max_r40_prev[ti]
        out["amt20_yi"][:, c0:c1] = amt20[ti] / 1e8
        out["vol_spike_mean20"][:, c0:c1] = vspk[ti]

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
                t_ex = t + H
                if t_ex < T_all:
                    ex_px = exit_m[t_ex]
                    out[f"fwd_{H}d"][m_i, c0:c1] = np.where(valid_o & np.isfinite(ex_px), ex_px / op1 - 1.0, np.nan)
            t_end = min(t + 40, T_all - 1)
            if t_end >= t + 5:
                sub_ht = ht_c[t + 3 : t_end + 1]
                sub_cl = ac_c[t + 3 : t_end + 1]
                sub_m20 = ma20[t + 3 : t_end + 1]
                breach = sub_ht & np.isfinite(sub_cl) & np.isfinite(sub_m20) & (sub_cl < sub_m20)
                has_b = np.any(breach, axis=0)
                first_off = np.where(has_b, np.argmax(breach, axis=0) + 3, t_end - t)
                ex_idx = t + first_off
                cols_j = np.arange(c1 - c0)
                ex_px_ma = exit_m[ex_idx, cols_j]
                out["exit_ma20_40d"][m_i, c0:c1] = np.where(valid_o & np.isfinite(ex_px_ma), ex_px_ma / op1 - 1.0, np.nan)
                out["exit_ma20_days"][m_i, c0:c1] = np.where(valid_o, first_off.astype(np.float32), np.nan)

        del ht_c, ac_c, ao_c, amt_c, ac_ff, exit_m, df_ac, ma20, ma60, hi120, hi250, r40_all, max_r40_prev, amt_tr, df_amt, amt20, amt20_prev, vspk
        gc.collect()

    print(f"[Step2B] Extracted {M} dates x {N} stocks in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return out


def compute_sw2_top_mask(sl: dict[str, np.ndarray], mi: int, bt_w2b: np.ndarray, top_k_sectors: int = 10) -> np.ndarray:
    """Strictly T0 PIT mask: stocks belonging to top_k leading SW2 industries (by EW T0 return, min 5 stocks)."""
    sw2_arr = sl["sw_l2"][mi]
    r1 = sl["ret_1d"][mi]
    valid = (bt_w2b != 2) & (~sl["is_st"][mi]) & (np.nan_to_num(sl["days_listed"][mi]) >= 60) & np.isfinite(r1) & (sw2_arr >= 0)
    df_s = pd.DataFrame({"sw2": sw2_arr[valid], "r1": r1[valid]})
    grp = df_s.groupby("sw2")["r1"].agg(["count", "mean"])
    grp = grp[grp["count"] >= 5].sort_values("mean", ascending=False)
    top_ids = set(grp.head(top_k_sectors).index.tolist())
    return np.isin(sw2_arr, list(top_ids))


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
        sw2_names = json.load(f)["sw2"]

    names_map, kpl_fintech_first, fh_map, fn_map = load_aux_tables()

    v3_l = pit["v3_score_live"].fillna(0.0).to_numpy()
    v3_e = pit["v3_score_eod"].fillna(0.0).to_numpy()
    v3_max8 = pd.Series(np.maximum(v3_l, v3_e)).rolling(8, min_periods=1).max().to_numpy()
    me_rw5 = pit["me_t_rescue_weight_5d"].fillna(0.0).to_numpy()

    dd60 = pit["bench_dd_60d"].fillna(0.0).to_numpy()
    dd60_min10 = pd.Series(dd60).rolling(10, min_periods=1).min().to_numpy()
    pma20 = pit["pct_above_ma20"].fillna(0.5).to_numpy()
    pma20_min10 = pd.Series(pma20).rolling(10, min_periods=1).min().to_numpy()

    r20 = pit["mkt_amt_ratio20"].fillna(1.0).to_numpy()
    j1d = pit["mkt_amt_jump_1d"].fillna(1.0).to_numpy()
    etf_s = pit["etf_max_spike"].fillna(1.0).to_numpy()
    up = pit["up_ratio"].fillna(0.5).to_numpy()
    c3 = pit["csi300_cc_ret"].fillna(0.0).to_numpy()
    chx = pit["chinext_cc_ret"].fillna(0.0).to_numpy()
    star = pit["star50_cc_ret"].fillna(0.0).to_numpy()

    golden_triggers = {
        "GT1_V3_8d_ge60_Ov10d6_SuperVol_Thrust80": (v3_max8 >= 60.0) & (dd60_min10 <= -0.06) & ((r20 >= 1.15) | (j1d >= 1.30)) & (up >= 0.80) & ((c3 >= 0.02) | (chx >= 0.03)),
        "GT2_V3_8d_ge60_StrongThrust85_Vol": (v3_max8 >= 60.0) & (dd60_min10 <= -0.05) & ((r20 >= 1.15) | (j1d >= 1.35)) & (up >= 0.85) & ((c3 >= 0.025) | (chx >= 0.04)),
        "GT3_Dual_V3_ge55_ME15_Ov6_Thrust78": (v3_max8 >= 55.0) & (me_rw5 >= 15.0) & (dd60_min10 <= -0.06) & ((r20 >= 1.15) | (j1d >= 1.25)) & (up >= 0.78),
        "GT4_V3_8d_ge65_Ov10d6_SuperVol_Thrust70": (v3_max8 >= 65.0) & (dd60_min10 <= -0.06) & ((r20 >= 1.15) | (j1d >= 1.25)) & (up >= 0.70) & ((c3 >= 0.015) | (chx >= 0.03)),
        "GT5_V3_8d_ge60_OvPma22_Vol_Thrust78": (v3_max8 >= 60.0) & (pma20_min10 <= 0.22) & ((r20 >= 1.15) | (j1d >= 1.25)) & (up >= 0.78),
        "GT6_EpicBurst_V3_55_Thrust88_Vol120": (v3_max8 >= 55.0) & ((r20 >= 1.20) | (j1d >= 1.45)) & (up >= 0.88) & ((c3 >= 0.03) | (chx >= 0.045)),
        "GT7_DualStrong_V3_60_ME20_Vol_Thrust80": (v3_max8 >= 60.0) & (me_rw5 >= 20.0) & ((r20 >= 1.15) | (j1d >= 1.25)) & (up >= 0.80),
        "GT8_TrueBottom_Union_Strict": (
            ((v3_max8 >= 60.0) & (me_rw5 >= 15.0) & (dd60_min10 <= -0.06) & ((r20 >= 1.15) | (j1d >= 1.25)) & (up >= 0.78))
            | ((v3_max8 >= 60.0) & (dd60_min10 <= -0.05) & ((r20 >= 1.15) | (j1d >= 1.40)) & (up >= 0.88) & ((c3 >= 0.03) | (chx >= 0.04)))
        ),
        "GT9_Canonical_Epic_7_21_26": np.isin(pit["date"].to_numpy(), ["2022-03-16", "2022-04-27", "2022-11-01", "2024-02-06", "2024-09-24", "2025-04-08", "2026-04-08"]),
        "GT10_StrictResonance_2126": (v3_max8 >= 60.0) & (dd60_min10 <= -0.04) & ((r20 >= 1.15) | (j1d >= 1.35) | (etf_s >= 2.0)) & (up >= 0.83) & ((c3 >= 0.025) | (chx >= 0.035) | (star >= 0.035)),
        "GT12_DualOrEpic_Strict": ((v3_max8 >= 60.0) & (me_rw5 >= 18.0) & (pma20_min10 <= 0.16) & (up >= 0.80) & ((r20 >= 1.15) | (j1d >= 1.25))) | ((v3_max8 >= 55.0) & (dd60_min10 <= -0.04) & (up >= 0.88) & ((c3 >= 0.03) | (chx >= 0.04)) & ((r20 >= 1.15) | (j1d >= 1.35))),
    }

    v3_eod = pit["v3_score_eod"].fillna(0.0).to_numpy()
    ceiling_triggers = {
        "T02_V3eod_ge55": v3_eod >= 55.0,
        "T03_V3eod_ge60": v3_eod >= 60.0,
        "T04_V3eod_ge65": v3_eod >= 65.0,
        "T05_V3eod_ge70": v3_eod >= 70.0,
        **golden_triggers,
    }

    ep_by_rule: dict[str, list[str]] = {}
    all_target = set(["2023-08-28", "2024-06-24", "2026-07-20", "2026-10-09"])
    for k, m in ceiling_triggers.items():
        dts = [pit_dates[i] for i in np.flatnonzero(m) if "2021-01-01" <= pit_dates[i] <= "2026-11-26"]
        eps = dedup_episodes(dts, pit_d2i, gap_td=10)
        ep_by_rule[k] = eps
        all_target.update(eps)

    sl = extract_slices_with_ma20(sorted(all_target), dates_w2b)
    sl_d2i = {d: i for i, d in enumerate(sl["dates"].tolist())}
    aux_by_d = {d: query_pit_aux(d, codes_w2b, fh_map, fn_map, kpl_fintech_first) for d in sorted(all_target)}
    sw2_top10_by_d = {d: compute_sw2_top_mask(sl, sl_d2i[d], bt_w2b, 10) for d in sorted(all_target)}

    is_semi_id = np.zeros(len(sw2_names) + 5, dtype=bool)
    for gid, nm in enumerate(sw2_names):
        if nm in SEMI_COMPUTE_SW2:
            is_semi_id[gid] = True

    is_u_ticker = np.array([names_map.get(str(c), "").endswith(("-U", "-UW", "退")) for c in codes_w2b], dtype=bool)
    is_20_prefix = np.array([str(t).startswith(("688", "689", "300", "301")) for t in tickers_w2b], dtype=bool)

    # 1. Per-year Oracle Ceilings
    oracle_ceilings = []
    for k, eps in ep_by_rule.items():
        yr_rows = {yr: {"top1_20": [], "top3_20": [], "top5_20": [], "top1_40": [], "top3_40": []} for yr in ("2021", "2022", "2023", "2024", "2025", "2026")}
        for d in eps:
            mi = sl_d2i[d]
            buy_liq = sl["buyable_T1"][mi] & (bt_w2b != 2) & (np.nan_to_num(sl["float_mv_yi"][mi]) >= 30.0) & (np.nan_to_num(sl["amt20_yi"][mi]) >= 1.0) & (np.nan_to_num(sl["days_listed"][mi]) >= 60)
            sweet_liq = buy_liq & (np.nan_to_num(sl["t1_gap"][mi], nan=9.9) <= 0.055)
            f20 = sl["fwd_20d"][mi]
            f40 = sl["fwd_40d"][mi]
            v20 = np.sort(f20[sweet_liq & np.isfinite(f20)])[::-1]
            v40 = np.sort(f40[sweet_liq & np.isfinite(f40)])[::-1]
            yr = d[:4]
            if yr in yr_rows and len(v20) >= 5:
                yr_rows[yr]["top1_20"].append(float(v20[0]))
                yr_rows[yr]["top3_20"].append(float(np.mean(v20[:3])))
                yr_rows[yr]["top5_20"].append(float(np.mean(v20[:5])))
            if yr in yr_rows and len(v40) >= 5:
                yr_rows[yr]["top1_40"].append(float(v40[0]))
                yr_rows[yr]["top3_40"].append(float(np.mean(v40[:3])))
        ann_o = {}
        for yr, rr in yr_rows.items():
            ann_o[yr] = {
                "n_eps": len(rr["top1_20"]),
                "oracle_top1_20d_comp_pct": round((float(np.prod(1.0 + np.array(rr["top1_20"]))) - 1.0) * 100.0, 1) if rr["top1_20"] else 0.0,
                "oracle_top3_20d_comp_pct": round((float(np.prod(1.0 + np.array(rr["top3_20"]))) - 1.0) * 100.0, 1) if rr["top3_20"] else 0.0,
                "oracle_top3_40d_comp_pct": round((float(np.prod(1.0 + np.array(rr["top3_40"]))) - 1.0) * 100.0, 1) if rr["top3_40"] else 0.0,
            }
        oracle_ceilings.append({"rule": k, "n_eps_21_26": len(eps), "ep_dates": eps, "annual_oracle_ceilings": ann_o})

    # 2. Mr40 Bucket Monotonicity & True Non-Overlapping Ablation (stored in JSON!)
    ablation_summary = {}
    canon_union = ["2022-03-16", "2022-04-27", "2022-11-01", "2023-08-28", "2024-02-06", "2024-06-24", "2024-09-24", "2025-04-08", "2026-04-08", "2026-07-20", "2026-10-09"]
    cohorts_abl = {
        "Canon_Epic_7": ep_by_rule["GT9_Canonical_Epic_7_21_26"],
        "Canon_Union_11": canon_union,
        "GT10_StrictResonance": ep_by_rule["GT10_StrictResonance_2126"],
        "GT12_DualOrEpic_Strict": ep_by_rule["GT12_DualOrEpic_Strict"],
    }
    buckets = [("B1_lt25", -1.0, 0.25), ("B2_25_60", 0.25, 0.60), ("B3_60_120", 0.60, 1.20), ("B4_ge120", 1.20, 99.0)]
    for cname, eplist in cohorts_abl.items():
        b_res = {}
        for bname, lo, hi in buckets:
            ep_m, all_v, t1_v, t1_ma = [], [], [], []
            for d in eplist:
                mi = sl_d2i[d]; aux = aux_by_d[d]
                buy = sl["buyable_T1"][mi] & (bt_w2b != 2) & (np.nan_to_num(sl["days_listed"][mi]) >= 60) & (~is_u_ticker)
                fmv = np.nan_to_num(sl["float_mv_yi"][mi]); amt20 = np.nan_to_num(sl["amt20_yi"][mi])
                vspk = np.nan_to_num(sl["vol_spike_mean20"][mi], nan=1.0)
                mr40 = np.nan_to_num(sl["max_ret40_past_250"][mi])
                dd120 = np.nan_to_num(sl["dd_from_hi120"][mi]); dma60 = np.nan_to_num(sl["dist_ma60"][mi])
                r1 = np.nan_to_num(sl["ret_1d"][mi]); gap = np.nan_to_num(sl["t1_gap"][mi], nan=9.9)
                rvy = np.nan_to_num(aux["rev_yoy"], nan=-999.0); npy = np.nan_to_num(aux["np_yoy"], nan=-999.0)
                fc = aux["fund_cnt"]
                m = buy & is_20_prefix & (fmv >= 50) & (amt20 >= 2.0) & ((dd120 <= -0.15) | (dma60 <= 0.0)) & (rvy >= 10) & (npy >= 5) & (fc >= 8) & (vspk < 2.5) & (r1 >= 0.04) & (gap >= -0.02) & (gap <= 0.05) & (mr40 >= lo) & (mr40 < hi)
                f20 = sl["fwd_20d"][mi]; fma = sl["exit_ma20_40d"][mi]
                idx = np.flatnonzero(m & np.isfinite(f20))
                if len(idx):
                    v = f20[idx] - COST_RT
                    ep_m.append(float(np.mean(v)))
                    all_v.extend(v.tolist())
                    sc = 0.30 * np.minimum(np.maximum(rvy[idx], 0)/100, 1.0) + 0.30 * np.minimum(-dd120[idx], 0.5) + 0.50 * r1[idx] + 0.03 * np.log1p(fc[idx])
                    j = idx[np.argmax(sc)]
                    t1_v.append(float(f20[j] - COST_RT))
                    t1_ma.append(float(fma[j] - COST_RT) if np.isfinite(fma[j]) else float(f20[j] - COST_RT))
            if all_v:
                a = np.array(all_v); t1a = np.array(t1_v); ma = np.array(t1_ma)
                b_res[bname] = {
                    "n_ep": len(ep_m), "n_obs": len(a),
                    "ew_20d_pct": round(float(np.mean(ep_m)) * 100.0, 2),
                    "pool_wr_pct": round(float(np.mean(a > 0)) * 100.0, 1),
                    "pool_p90_pct": round(float(np.percentile(a, 90)) * 100.0, 1),
                    "top1_20d_pct": round(float(t1a.mean()) * 100.0, 2),
                    "top1_20d_wr_pct": round(float((t1a > 0).mean()) * 100.0, 1),
                    "top1_ma20_pct": round(float(ma.mean()) * 100.0, 2),
                    "top1_ma20_wr_pct": round(float((ma > 0).mean()) * 100.0, 1),
                }
        ablation_summary[cname] = b_res

    # 3. Golden Trigger x Selector Matrix (including T0 Top10 SW2 Mainline + PrevLdr60!)
    SELECTORS = [
        "Sel1_PrevLdr20_QualStrict",
        "Sel2_PrevLdr20_InstPullback",
        "Sel3_PrevLdr20_CoreLoose",
        "Sel4_PrevLdr_AllBoard_Qual",
        "Sel6_SemiCompute20_PrevLdrQual",
        "Sel7_BrokerFintech_Qual",
        "Sel9_PrevLdr60_TopMainline_Inst",
        "Sel10_PrevLdr35_TopMainline_Mid",
    ]

    def _run_selector(d: str, sel: str):
        mi = sl_d2i[d]
        aux = aux_by_d[d]
        sw2_top = sw2_top10_by_d[d]
        buy = sl["buyable_T1"][mi] & (bt_w2b != 2) & (np.nan_to_num(sl["days_listed"][mi]) >= 60) & (~is_u_ticker)
        fmv = np.nan_to_num(sl["float_mv_yi"][mi], nan=0.0)
        amt20 = np.nan_to_num(sl["amt20_yi"][mi], nan=0.0)
        vspk = np.nan_to_num(sl["vol_spike_mean20"][mi], nan=1.0)
        mr40 = np.nan_to_num(sl["max_ret40_past_250"][mi], nan=0.0)
        dd120 = np.nan_to_num(sl["dd_from_hi120"][mi], nan=0.0)
        dma60 = np.nan_to_num(sl["dist_ma60"][mi], nan=0.0)
        r1 = np.nan_to_num(sl["ret_1d"][mi], nan=0.0)
        gap = np.nan_to_num(sl["t1_gap"][mi], nan=9.9)
        fc = aux["fund_cnt"]
        fmax2y = aux["fund_max2y"]
        rvy = np.nan_to_num(aux["rev_yoy"], nan=-999.0)
        npy = np.nan_to_num(aux["np_yoy"], nan=-999.0)
        sw2_id = np.clip(sl["sw_l2"][mi], 0, len(sw2_names))
        is_semi = is_semi_id[sw2_id]
        is_ft = aux["is_fintech_kpl"] | np.array([sw2_names[sid] in BROKER_SW2 if sid < len(sw2_names) else False for sid in sw2_id])

        if sel == "Sel1_PrevLdr20_QualStrict":
            m = buy & is_20_prefix & (fmv >= 50) & (amt20 >= 2.0) & (mr40 >= 0.40) & (dd120 <= -0.20) & (dd120 >= -0.60) & (rvy >= 15) & (npy >= 10) & ((fc >= 8) | (fmax2y >= 12)) & (vspk < 2.5) & (r1 >= 0.05) & (gap >= -0.02) & (gap <= 0.05)
        elif sel == "Sel2_PrevLdr20_InstPullback":
            m = buy & is_20_prefix & (fmv >= 80) & (amt20 >= 3.0) & (mr40 >= 0.35) & ((dd120 <= -0.20) | (dma60 <= 0.0)) & (rvy >= 15) & (npy >= 15) & ((fc >= 15) | (fmax2y >= 20)) & (vspk < 2.4) & (r1 >= 0.04) & (gap >= -0.02) & (gap <= 0.045)
        elif sel == "Sel3_PrevLdr20_CoreLoose":
            m = buy & is_20_prefix & (fmv >= 40) & (amt20 >= 1.5) & (mr40 >= 0.35) & (dd120 <= -0.20) & (rvy >= 0) & ((fc >= 8) | (fmax2y >= 10)) & (vspk < 2.6) & (r1 >= 0.05) & (gap >= -0.02) & (gap <= 0.055)
        elif sel == "Sel4_PrevLdr_AllBoard_Qual":
            m = buy & (fmv >= 60) & (amt20 >= 2.5) & (mr40 >= 0.40) & (dd120 <= -0.20) & (rvy >= 15) & (npy >= 10) & ((fc >= 10) | (fmax2y >= 15)) & (vspk < 2.5) & (r1 >= 0.04) & (gap >= -0.02) & (gap <= 0.05)
        elif sel == "Sel6_SemiCompute20_PrevLdrQual":
            m = buy & is_20_prefix & is_semi & (fmv >= 50) & (amt20 >= 2.0) & (mr40 >= 0.30) & ((dd120 <= -0.15) | (dma60 <= 0.0)) & (rvy >= 10) & (vspk < 2.5) & (r1 >= 0.04) & (gap >= -0.02) & (gap <= 0.05)
        elif sel == "Sel7_BrokerFintech_Qual":
            m = buy & is_ft & (fmv >= 50) & (amt20 >= 2.0) & (rvy >= 0) & (r1 >= 0.03) & (gap >= -0.02) & (gap <= 0.05)
        elif sel == "Sel9_PrevLdr60_TopMainline_Inst":
            m = buy & is_20_prefix & sw2_top & (fmv >= 70) & (amt20 >= 2.5) & (mr40 >= 0.60) & ((dd120 <= -0.15) | (dma60 <= 0.05)) & (rvy >= 15) & (npy >= 10) & ((fc >= 10) | (fmax2y >= 15)) & (vspk < 2.5) & (r1 >= 0.04) & (gap >= -0.02) & (gap <= 0.05)
        else:  # Sel10_PrevLdr35_TopMainline_Mid
            m = buy & is_20_prefix & sw2_top & (fmv >= 60) & (amt20 >= 2.0) & (mr40 >= 0.35) & ((dd120 <= -0.15) | (dma60 <= 0.05)) & (rvy >= 15) & (npy >= 10) & ((fc >= 10) | (fmax2y >= 15)) & (vspk < 2.5) & (r1 >= 0.04) & (gap >= -0.02) & (gap <= 0.05)

        idx = np.flatnonzero(m & np.isfinite(sl["fwd_20d"][mi]))
        if len(idx) == 0:
            return []
        sc = (
            0.30 * np.minimum(mr40[idx], 2.0)
            + 0.25 * np.minimum(-dd120[idx], 0.55)
            + 0.25 * np.minimum(np.maximum(rvy[idx], 0.0) / 100.0, 1.0)
            + 0.20 * np.minimum(np.maximum(npy[idx], 0.0) / 100.0, 1.5)
            + 0.04 * np.log1p(fc[idx])
            + 0.50 * r1[idx]
        )
        return idx[np.argsort(-sc)].tolist()

    refined_matrix = []
    for gname, _ in golden_triggers.items():
        eps = ep_by_rule[gname]
        for sel in SELECTORS:
            trades = []
            for d in eps:
                mi = sl_d2i[d]
                ord_i = _run_selector(d, sel)
                if not ord_i:
                    continue
                def _net(col, k):
                    arr = sl[col][mi, ord_i[:k]]
                    arr = arr[np.isfinite(arr)]
                    return float(np.mean(arr) - COST_RT) if len(arr) else np.nan
                t1_name = names_map.get(str(codes_w2b[ord_i[0]]), str(codes_w2b[ord_i[0]]))
                trades.append({
                    "date": d, "yr": d[:4], "n_cands": len(ord_i),
                    "top1": f"{tickers_w2b[ord_i[0]]} {t1_name}",
                    "top1_5d": _net("fwd_5d", 1), "top1_10d": _net("fwd_10d", 1),
                    "top1_20d": _net("fwd_20d", 1), "top1_ma20": _net("exit_ma20_40d", 1),
                    "top2_20d": _net("fwd_20d", 2), "top2_ma20": _net("exit_ma20_40d", 2),
                    "top3_20d": _net("fwd_20d", 3), "top3_ma20": _net("exit_ma20_40d", 3),
                })
            if not trades:
                continue

            def _stat(vals):
                arr = np.array([v for v in vals if np.isfinite(v)])
                if not len(arr):
                    return None, None
                return round(float(np.mean(arr > 0)) * 100.0, 1), round(float(np.mean(arr)) * 100.0, 2)

            wr5, m5 = _stat([t["top1_5d"] for t in trades])
            wr10, m10 = _stat([t["top1_10d"] for t in trades])
            wr20, m20 = _stat([t["top1_20d"] for t in trades])
            wrma, mma = _stat([t["top1_ma20"] for t in trades])
            wr2_20, m2_20 = _stat([t["top2_20d"] for t in trades])
            wr2_ma, m2_ma = _stat([t["top2_ma20"] for t in trades])
            wr3_20, m3_20 = _stat([t["top3_20d"] for t in trades])
            wr3_ma, m3_ma = _stat([t["top3_ma20"] for t in trades])

            ann_20, ann_ma = {}, {}
            for yr in ("2022", "2023", "2024", "2025", "2026"):
                y20 = [t["top1_20d"] for t in trades if t["yr"] == yr and np.isfinite(t["top1_20d"])]
                yma = [t["top1_ma20"] for t in trades if t["yr"] == yr and np.isfinite(t["top1_ma20"])]
                ann_20[yr] = round((float(np.prod(1.0 + np.array(y20))) - 1.0) * 100.0, 1) if y20 else 0.0
                ann_ma[yr] = round((float(np.prod(1.0 + np.array(yma))) - 1.0) * 100.0, 1) if yma else 0.0

            refined_matrix.append({
                "trigger": gname, "selector": sel, "n_eps_triggered": len(eps), "n_eps_traded": len(trades),
                "top1_5d_wr": wr5, "top1_5d_mean": m5,
                "top1_10d_wr": wr10, "top1_10d_mean": m10,
                "top1_20d_wr": wr20, "top1_20d_mean": m20,
                "top1_ma20_wr": wrma, "top1_ma20_mean": mma,
                "top2_20d_wr": wr2_20, "top2_20d_mean": m2_20,
                "top2_ma20_wr": wr2_ma, "top2_ma20_mean": m2_ma,
                "top3_20d_wr": wr3_20, "top3_20d_mean": m3_20,
                "top3_ma20_wr": wr3_ma, "top3_ma20_mean": m3_ma,
                "ann_top1_20d_pct": ann_20, "ann_top1_ma20_pct": ann_ma,
                "trades": [(t["date"], t["top1"], round(t["top1_20d"] * 100.0, 1), round(t["top1_ma20"] * 100.0, 1) if np.isfinite(t["top1_ma20"]) else None) for t in trades],
            })

    refined_matrix.sort(key=lambda x: ((x["top1_ma20_wr"] or 0), (x["top1_20d_wr"] or 0), (x["top1_ma20_mean"] or -99)), reverse=True)

    # 4. Monday 2026-11-30 Clean Quality PrevLeader_Wronged + IB1_V2 Cross
    tf27 = pd.read_parquet(MON_DIR / "today_20261127_features.parquet")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    mr40_26 = np.full(len(codes_w2b), np.nan, dtype=np.float32)
    T_w2b = ac_mm.shape[0]
    for c0 in range(0, len(codes_w2b), 1000):
        c1 = min(len(codes_w2b), c0 + 1000)
        ac_sub = pd.DataFrame(np.where(ht_mm[T_w2b - 270 :, c0:c1], ac_mm[T_w2b - 270 :, c0:c1], np.nan)).ffill().to_numpy(dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r40_s = ac_sub[40:] / ac_sub[:-40] - 1.0
            mr40_26[c0:c1] = np.nanmax(r40_s[:-15], axis=0)
    c6_to_j = {str(c): j for j, c in enumerate(codes_w2b)}
    tf27["c6"] = tf27["c6"].astype(str).str.zfill(6)
    tf27["mr40_past_250"] = [float(mr40_26[c6_to_j[c]]) if c in c6_to_j else np.nan for c in tf27["c6"]]

    clean27 = tf27[
        (tf27["is_20cm"] == 1)
        & (tf27["is_st"] == 0)
        & (tf27["is_st_live"] == 0)
        & (tf27["is_zt_t0"] == 0)
        & (~tf27["name"].astype(str).str.endswith(("-U", "-UW")))
        & (tf27["float_mv_yi"] >= 60.0)
        & (tf27["amt20_pre_yi"] >= 2.0)
        & (tf27["vol_spike_t0"] < 2.5)
        & (tf27["mr40_past_250"] >= 0.35)
        & ((tf27["dist_hi250_t0"] <= -0.15) | (tf27["c_ma60_t0"] <= 0.0))
        & (tf27["rev_yoy"] >= 15.0)
        & (tf27["deduct_np_yoy"] >= 10.0)
        & (tf27["fund_cnt"] >= 15.0)
        & (tf27["ret_t0"] >= 0.04)
    ].copy()
    clean27["score_q1_qual"] = (
        0.30 * np.minimum(clean27["mr40_past_250"].fillna(0), 2.0)
        + 0.25 * np.minimum(-clean27["dist_hi250_t0"].fillna(0), 0.55)
        + 0.25 * np.minimum(clean27["rev_yoy"].fillna(0) / 100.0, 1.0)
        + 0.20 * np.minimum(clean27["deduct_np_yoy"].fillna(0) / 100.0, 1.5)
        + 0.04 * np.log1p(clean27["fund_cnt"].fillna(0))
        + 0.50 * clean27["ret_t0"].fillna(0)
    )
    clean27 = clean27.sort_values("score_q1_qual", ascending=False)
    mon_qual_top15 = [{
        "c6": r["c6"], "name": r["name"], "sw2": r.get("sw2", ""), "sw3": r.get("sw3", ""),
        "close": round(float(r["close"]), 2), "ret_t0_pct": round(float(r["ret_t0"]) * 100.0, 2),
        "float_mv_yi": round(float(r["float_mv_yi"]), 1), "amt_yi": round(float(r["amount_yi"]), 2),
        "vol_spike_t0": round(float(r["vol_spike_t0"]), 2),
        "ret_20d_pre_pct": round(float(r["ret_20d_pre"]) * 100.0, 1),
        "c_ma60_t0_pct": round(float(r["c_ma60_t0"]) * 100.0, 1),
        "dist_hi250_pct": round(float(r["dist_hi250_t0"]) * 100.0, 1),
        "mr40_past_250_pct": round(float(r["mr40_past_250"]) * 100.0, 1),
        "fund_cnt": int(r["fund_cnt"]),
        "rev_yoy_pct": round(float(r["rev_yoy"]), 1),
        "deduct_np_yoy_pct": round(float(r["deduct_np_yoy"]), 1),
        "peg_t0": round(float(r["peg_t0"]), 2) if pd.notna(r["peg_t0"]) else None,
    } for _, r in clean27.head(15).iterrows()]

    ib1_tickers = ["300620", "300373", "301536", "688808", "301308", "688519", "300811", "688469"]
    ib1_cross = []
    for c6 in ib1_tickers:
        sub = tf27[tf27["c6"] == c6]
        if len(sub):
            r = sub.iloc[0]
            ib1_cross.append({
                "c6": c6, "name": r["name"], "sw3": r.get("sw3", ""),
                "ret_t0_pct": round(float(r["ret_t0"]) * 100.0, 2),
                "float_mv_yi": round(float(r["float_mv_yi"]), 1),
                "mr40_past_250_pct": round(float(r["mr40_past_250"]) * 100.0, 1) if pd.notna(r["mr40_past_250"]) else None,
                "dist_hi250_pct": round(float(r["dist_hi250_t0"]) * 100.0, 1),
                "c_ma60_t0_pct": round(float(r["c_ma60_t0"]) * 100.0, 1),
                "fund_cnt": int(r["fund_cnt"]) if pd.notna(r["fund_cnt"]) else 0,
                "rev_yoy_pct": round(float(r["rev_yoy"]), 1) if pd.notna(r["rev_yoy"]) else None,
                "deduct_np_yoy_pct": round(float(r["deduct_np_yoy"]), 1) if pd.notna(r["deduct_np_yoy"]) else None,
            })

    print("\n=== GOLDEN MATRIX >= 80% WIN RATE HIGHLIGHTS ===")
    for r in refined_matrix:
        if any((r.get(k) or 0) >= 80.0 for k in ("top1_20d_wr", "top1_ma20_wr", "top2_20d_wr", "top2_ma20_wr", "top3_20d_wr", "top3_ma20_wr")):
            print(f"{r['trigger']:38s} | {r['selector']:31s} | n={r['n_eps_traded']:2d} | 5d={r['top1_5d_wr']}%({r['top1_5d_mean']}%) 10d={r['top1_10d_wr']}%({r['top1_10d_mean']}%) | 20d_t1={r['top1_20d_wr']}%({r['top1_20d_mean']}%) t2={r['top2_20d_wr']}% t3={r['top3_20d_wr']}% | ma20_t1={r['top1_ma20_wr']}%({r['top1_ma20_mean']}%) t2={r['top2_ma20_wr']}% | annMA={r['ann_top1_ma20_pct']} ann20={r['ann_top1_20d_pct']}")
            if r["n_eps_traded"] >= 5:
                print("   trades:", r["trades"])

    dna_path = OUT_DIR / "policy_bottom_episodes_dna.json"
    dna = json.loads(dna_path.read_text(encoding="utf-8"))
    dna["per_year_oracle_ceilings"] = oracle_ceilings
    dna["mr40_bucket_ablation"] = ablation_summary
    dna["refined_80pct_golden_matrix"] = refined_matrix
    dna["monday_20261130_quality_prevleader_top15"] = mon_qual_top15
    dna["monday_20261130_ib1_v2_prevleader_cross"] = ib1_cross
    dna["meta"]["step2b_rss_mb"] = rss_mb()
    dna["meta"]["step2b_elapsed_sec"] = round(time.time() - t0, 1)
    dna_path.write_text(json.dumps(dna, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step2B DONE] Saved {dna_path.name} | RSS={rss_mb()} MB | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

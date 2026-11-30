#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_six_archetypes_pk_and_pm_leaders.py
W1B Step 2:
1) Tests 10-year Top-50 Public Mutual Fund strictly PIT pool (`prev_year_top50_pit` + `pit_avail_date <= T`)
   against W2B_MMAP + SW2 + Earnings Preannounce + Policy LLM across 6 Archetypes (+ hybrids):
   - A: 上轮公募 Top 50 重仓错杀龙 (A_Top50PM_Wronged / A2_Top50PM_20cm)
   - B: 上轮市场动量真龙头错杀反抽 (B_PrevMom_Wronged)
   - AB: Top 50 公募重仓 × 上轮动量真龙头错杀双核 (AB_Top50PM_x_PrevMom)
   - C: 政策大模型原文点名受益行业龙一 (C_PolicyLLM_Named_Leader)
   - D: 高弹性 20cm 科创/创业板超跌反攻王 (D_20cm_Oversold_Rebound)
   - E: 券商 / 互联网金融 / 非银流动性第一旗手 (E_Broker_Fintech_Flag)
   - F: 轻筹码次新 + 业绩预增高弹性机构票 (F_LightChip_SubNew_Preann)
   - R: 三路资金路由律动态切换 (R_3Way_Capital_Router)
2) Tests Trigger Regimes (Golden 80%+ Triggers + Research Triangle + V3 Surge + Canonical Major Bottoms)
   x Slots (1 / 2 / 3) x Holding Periods (5d / 10d / 15d / 20d / DynTrail) x Auction Sweet Gap.
3) Verifies 2024-12-31 physical truncation parity (max_abs_diff == 0.0) on stock-level PIT features.
4) Outputs Guard 16-20, IS 21-24, OOS 25-26, 2021-2026 annual returns, CSI300 excess, win rate,
   P/L ratio, max DD, ex-Top2-winners, canonical trade ledger, and Monday 2026-11-30 watchlist.

Hard Constraints: ZERO akshare, ZERO yfinance, peak RSS < 2.0 GB.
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

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
W3_CACHE = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache"
PM_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
MON_DIR = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COST_RT = 0.0030  # 30bps round-trip cost


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def dedup_episodes(dates: list[str], d2i: dict[str, int], gap_td: int = 10) -> list[str]:
    kept = []
    last_i = -999
    for d in sorted(dates):
        idx = d2i.get(d)
        if idx is None:
            continue
        if idx - last_i >= gap_td:
            kept.append(d)
            last_i = idx
    return kept


def load_aux_pit(cutoff_date: str | None = None):
    """Load strictly PIT auxiliary lookups truncated <= cutoff_date."""
    with open(W3_CACHE / "stock_names_map.json", encoding="utf-8") as f:
        names_map = json.load(f)

    # 1. Top-50 PM Quarterly Consensus (STRICTLY prev_year_top50_pit ONLY!)
    pm = pd.read_parquet(PM_PARQ)
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["stock_code"] = pm["stock_code"].astype(str).str.zfill(6)
    pm["avail"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        pm = pm[pm["avail"] <= cutoff_date].copy()
    pm = pm.sort_values(["avail", "quarter", "stock_code"]).reset_index(drop=True)

    # Group by (avail, quarter) so we can find all quarters with avail <= T efficiently
    pm_q_list = []
    for (av, qtr), g in pm.groupby(["avail", "quarter"], sort=True):
        pm_q_list.append((av, qtr, g.set_index("stock_code")))

    # 2. Full Fund Holdings PIT (for Archetype F light-fund crowding check & backup fund_cnt)
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_pct_float"],
    )
    fh["code"] = fh["code"].astype(str).str.zfill(6)
    fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        fh = fh[fh["avail"] <= cutoff_date].copy()
    fh = fh.sort_values(["code", "avail", "report_date"]).reset_index(drop=True)
    fh_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in fh.groupby("code", sort=False):
        fh_map[c6] = (
            grp["avail"].to_numpy(dtype=str),
            grp["fund_cnt"].fillna(0).to_numpy(dtype=np.float32),
            grp["hold_pct_float"].fillna(0.0).to_numpy(dtype=np.float32),
        )
    del fh

    # 3. Fundamentals PIT (rev_yoy, np_yoy, roe)
    fn = pd.read_parquet(
        DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "REPORTDATE", "YSTZ", "SJLTZ", "WEIGHTAVG_ROE"],
    )
    fn["code"] = fn["SECURITY_CODE"].astype(str).str.zfill(6)
    fn["ntc"] = pd.to_datetime(fn["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        fn = fn[fn["ntc"] <= cutoff_date].copy()
    fn = fn.sort_values(["code", "ntc", "REPORTDATE"]).reset_index(drop=True)
    fn_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in fn.groupby("code", sort=False):
        fn_map[c6] = (
            grp["ntc"].to_numpy(dtype=str),
            pd.to_numeric(grp["YSTZ"], errors="coerce").to_numpy(dtype=np.float32),
            pd.to_numeric(grp["SJLTZ"], errors="coerce").to_numpy(dtype=np.float32),
            pd.to_numeric(grp["WEIGHTAVG_ROE"], errors="coerce").to_numpy(dtype=np.float32),
        )
    del fn

    # 4. Earnings Preannounce PIT (for Archetype F: positive preannounce!)
    ep = pd.read_parquet(
        DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER"],
    )
    ep["code"] = ep["SECURITY_CODE"].astype(str).str.zfill(6)
    ep["ntc"] = pd.to_datetime(ep["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    if cutoff_date is not None:
        ep = ep[ep["ntc"] <= cutoff_date].copy()
    ep["is_pos"] = ep["PREDICT_TYPE"].isin(["预增", "略增", "扭亏", "减亏"]).astype(np.int8)
    ep["is_neg"] = ep["PREDICT_TYPE"].isin(["预减", "首亏", "增亏", "续亏"]).astype(np.int8)
    amp_mid = np.nanmean(
        np.vstack([
            pd.to_numeric(ep["ADD_AMP_LOWER"], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(ep["ADD_AMP_UPPER"], errors="coerce").to_numpy(dtype=np.float64),
        ]),
        axis=0,
    )
    ep["amp_mid"] = np.where(np.isfinite(amp_mid), amp_mid, 0.0).astype(np.float32)
    ep = ep.sort_values(["code", "ntc"]).reset_index(drop=True)
    ep_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, grp in ep.groupby("code", sort=False):
        ep_map[c6] = (
            grp["ntc"].to_numpy(dtype=str),
            grp["is_pos"].to_numpy(dtype=np.int8),
            grp["is_neg"].to_numpy(dtype=np.int8),
            grp["amp_mid"].to_numpy(dtype=np.float32),
        )
    del ep

    # 5. KPL Fintech Concept first appearance date <= cutoff_date
    kpl_fintech_first: dict[str, str] = {}
    kpl_fintech_kw = ("互联网金融", "金融科技", "券商", "跨境支付")
    kp_path = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
    if kp_path.exists():
        with open(kp_path, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                dt = str(obj.get("date", ""))[:10]
                if cutoff_date is not None and dt > cutoff_date:
                    continue
                for pl in obj.get("plates", []):
                    pname = str(pl.get("plate", ""))
                    if any(kw in pname for kw in kpl_fintech_kw):
                        for st in pl.get("stocks", []):
                            if isinstance(st, list) and len(st) >= 1:
                                c6 = str(st[0]).zfill(6)
                                if c6 not in kpl_fintech_first or dt < kpl_fintech_first[c6]:
                                    kpl_fintech_first[c6] = dt

    gc.collect()
    return names_map, pm_q_list, fh_map, fn_map, ep_map, kpl_fintech_first


def query_pit_stock_aux(
    date_str: str,
    codes_w2b: np.ndarray,
    pm_q_list: list,
    fh_map: dict,
    fn_map: dict,
    ep_map: dict,
    kpl_fintech_first: dict,
) -> dict[str, object]:
    """Query strictly PIT PM consensus, fund holdings, financials, earnings preannounce, and fintech flag <= date_str."""
    n = len(codes_w2b)
    pm_hold = np.zeros(n, dtype=np.float32)
    pm_max4q = np.zeros(n, dtype=np.float32)
    pm_nav_wt = np.zeros(n, dtype=np.float32)
    pm_add_cnt = np.zeros(n, dtype=np.float32)
    pm_wt_chg = np.zeros(n, dtype=np.float32)
    pm_funds_str = [""] * n

    # Filter quarters strictly available <= date_str
    avail_qs = [item for item in pm_q_list if item[0] <= date_str]
    c6_to_idx = {str(c): j for j, c in enumerate(codes_w2b)}
    if avail_qs:
        _, _, df_lat = avail_qs[-1]
        for c6, row in df_lat.iterrows():
            j = c6_to_idx.get(str(c6))
            if j is not None:
                pm_hold[j] = float(row["n_top_pm_hold"])
                pm_nav_wt[j] = float(row["sum_nav_weight"])
                pm_add_cnt[j] = float(row["n_top_pm_new_or_heavy_add"])
                pm_wt_chg[j] = float(row["sum_weight_chg_pp"])
                pm_funds_str[j] = str(row["top_holding_funds"])
        # Max across trailing up to 4 quarters <= date_str
        for _, _, df_q in avail_qs[-4:]:
            for c6, row in df_q.iterrows():
                j = c6_to_idx.get(str(c6))
                if j is not None:
                    h_val = float(row["n_top_pm_hold"])
                    if h_val > pm_max4q[j]:
                        pm_max4q[j] = h_val

    fund_cnt = np.zeros(n, dtype=np.float32)
    hold_pct = np.zeros(n, dtype=np.float32)
    rev_yoy = np.full(n, np.nan, dtype=np.float32)
    np_yoy = np.full(n, np.nan, dtype=np.float32)
    roe_v = np.full(n, np.nan, dtype=np.float32)
    preann_pos = np.zeros(n, dtype=np.int8)
    preann_neg = np.zeros(n, dtype=np.int8)
    preann_amp = np.zeros(n, dtype=np.float32)
    is_kpl_ft = np.zeros(n, dtype=bool)

    dt_120_ago = (pd.Timestamp(date_str) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")

    for j, c6 in enumerate(codes_w2b):
        c6s = str(c6)
        if c6s in kpl_fintech_first and kpl_fintech_first[c6s] <= date_str:
            is_kpl_ft[j] = True
        tup = fh_map.get(c6s)
        if tup is not None:
            av, fc, hp = tup
            pos = int(np.searchsorted(av, date_str, side="right")) - 1
            if pos >= 0:
                fund_cnt[j] = fc[pos]
                hold_pct[j] = hp[pos]
        ftup = fn_map.get(c6s)
        if ftup is not None:
            ntc, rv, npy, roe = ftup
            pos = int(np.searchsorted(ntc, date_str, side="right")) - 1
            if pos >= 0:
                rev_yoy[j] = rv[pos]
                np_yoy[j] = npy[pos]
                roe_v[j] = roe[pos]
        etup = ep_map.get(c6s)
        if etup is not None:
            ntc, ipos, ineg, amp = etup
            pos = int(np.searchsorted(ntc, date_str, side="right")) - 1
            if pos >= 0 and ntc[pos] >= dt_120_ago:
                preann_pos[j] = ipos[pos]
                preann_neg[j] = ineg[pos]
                preann_amp[j] = amp[pos]

    return {
        "pm_hold": pm_hold,
        "pm_max4q": pm_max4q,
        "pm_nav_wt": pm_nav_wt,
        "pm_add_cnt": pm_add_cnt,
        "pm_wt_chg": pm_wt_chg,
        "pm_funds": pm_funds_str,
        "fund_cnt": fund_cnt,
        "hold_pct": hold_pct,
        "rev_yoy": rev_yoy,
        "np_yoy": np_yoy,
        "roe": roe_v,
        "preann_pos": preann_pos,
        "preann_neg": preann_neg,
        "preann_amp": preann_amp,
        "is_kpl_ft": is_kpl_ft,
    }


def extract_w2b_slices_with_paths(
    target_dates: list[str],
    dates_w2b: np.ndarray,
    mkt_amt_ratio20_by_w2b_idx: np.ndarray,
    cutoff_date: str | None = None,
) -> dict[str, np.ndarray]:
    """
    Chunked <500 MB extraction of strictly PIT pre-T features AND T+1 open forward returns
    (5d, 10d, 15d, 20d, DynTrail) + exact exit index for CSI300 benchmark matching!
    When cutoff_date is set, W2B arrays are sliced strictly <= cutoff_date before rolling!
    """
    t0 = time.time()
    if cutoff_date is not None:
        t_lim = int(np.searchsorted(dates_w2b, cutoff_date, side="right"))
        dates_use = dates_w2b[:t_lim]
    else:
        t_lim = len(dates_w2b)
        dates_use = dates_w2b

    d2i = {str(d): i for i, d in enumerate(dates_use)}
    t_indices = np.array([d2i[d] for d in target_dates if d in d2i], dtype=np.int32)
    valid_dates = [d for d in target_dates if d in d2i]
    M = len(t_indices)

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ao_mm = np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    buy_mm = np.load(W2B_RAW / "buyable_T1.npy", mmap_mode="r")
    trad_mm = np.load(W2B_RAW / "tradable_T.npy", mmap_mode="r")
    is_st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")
    fmv_mm = np.load(W2B_RAW / "float_mv_yi.npy", mmap_mode="r")
    r1_mm = np.load(W2B_RAW / "ret_1d.npy", mmap_mode="r")
    r20_mm = np.load(W2B_RAW / "ret_20d.npy", mmap_mode="r")
    sw1_mm = np.load(W2B_RAW / "sw_l1.npy", mmap_mode="r")
    sw2_mm = np.load(W2B_RAW / "sw_l2.npy", mmap_mode="r")
    bt = np.load(W2B_RAW / "board_type.npy")
    tickers = np.load(W2B_RAW / "tickers.npy")

    T_all, N = t_lim, ac_mm.shape[1]

    out: dict[str, np.ndarray] = {
        "dates": np.array(valid_dates, dtype="<U10"),
        "t_indices": t_indices,
        "buyable_T1": buy_mm[t_indices].copy(),
        "tradable_T": trad_mm[t_indices].copy(),
        "is_st": is_st_mm[t_indices].copy(),
        "days_listed": dl_mm[t_indices].copy(),
        "float_mv_yi": fmv_mm[t_indices].copy(),
        "ret_1d": r1_mm[t_indices].copy(),
        "ret_20d": r20_mm[t_indices].copy(),
        "sw_l1": sw1_mm[t_indices].copy(),
        "sw_l2": sw2_mm[t_indices].copy(),
        "amt_yi": (amt_mm[t_indices] / 1e8).astype(np.float32),
    }
    for k in (
        "dd_from_hi60", "dd_from_hi120", "dist_ma20", "max_ret40_past_250", "zt_cnt_250d",
        "amt20_yi", "amt_spike_t0", "t1_gap",
        "fwd_5d", "fwd_10d", "fwd_15d", "fwd_20d", "fwd_dyn",
    ):
        out[k] = np.full((M, N), np.nan, dtype=np.float32)
    for k in ("exit_idx_5d", "exit_idx_10d", "exit_idx_15d", "exit_idx_20d", "exit_idx_dyn"):
        out[k] = np.full((M, N), -1, dtype=np.int32)

    is_20_global = np.array([str(t).startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb_global = np.array([str(t).startswith(("300", "301")) for t in tickers], dtype=bool)
    i20_dt = int(np.searchsorted(dates_use, "2020-08-24"))

    chunk = 1000
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ht_c = ht_mm[:T_all, c0:c1]
        ac_c = ac_mm[:T_all, c0:c1]
        ao_c = ao_mm[:T_all, c0:c1]
        amt_c = amt_mm[:T_all, c0:c1]
        r1_c = r1_mm[:T_all, c0:c1]

        ac_ff = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).ffill().to_numpy(dtype=np.float32)
        exit_m = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).bfill().to_numpy(dtype=np.float32)

        df_ac = pd.DataFrame(ac_ff)
        ma20 = df_ac.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float32)
        hi60 = df_ac.rolling(60, min_periods=20).max().to_numpy(dtype=np.float32)
        hi120 = df_ac.rolling(120, min_periods=40).max().to_numpy(dtype=np.float32)

        r40_all = (ac_ff / np.vstack([np.full((40, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-40]]) - 1.0).astype(np.float32)
        max_r40_prev = pd.DataFrame(r40_all).shift(15).rolling(235, min_periods=40).max().to_numpy(dtype=np.float32)

        amt_tr = np.where(ht_c & (amt_c > 0), amt_c, np.nan).astype(np.float32)
        df_amt = pd.DataFrame(amt_tr)
        amt20 = df_amt.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        amt_med_prev = df_amt.rolling(20, min_periods=10).median().shift(1).to_numpy(dtype=np.float32)
        amt_spk = (amt_c / np.maximum(amt_med_prev, 1.0)).astype(np.float32)

        bt_c = bt[c0:c1]
        lim_c = np.full((T_all, c1 - c0), 0.095, dtype=np.float32)
        lim_c[:, is_20_global[c0:c1]] = 0.195
        if i20_dt < T_all:
            lim_c[i20_dt:, is_cyb_global[c0:c1]] = 0.195
        lim_c[:, bt_c == 2] = 0.292
        zt_c = (ht_c & (r1_c >= lim_c)).astype(np.float32)
        zt250 = pd.DataFrame(zt_c).rolling(250, min_periods=20).sum().to_numpy(dtype=np.float32)

        ti = t_indices
        cur_c = ac_ff[ti]
        out["dd_from_hi60"][:, c0:c1] = cur_c / np.maximum(hi60[ti], 1e-6) - 1.0
        out["dd_from_hi120"][:, c0:c1] = cur_c / np.maximum(hi120[ti], 1e-6) - 1.0
        out["dist_ma20"][:, c0:c1] = cur_c / np.maximum(ma20[ti], 1e-6) - 1.0
        out["max_ret40_past_250"][:, c0:c1] = max_r40_prev[ti]
        out["zt_cnt_250d"][:, c0:c1] = zt250[ti]
        out["amt20_yi"][:, c0:c1] = amt20[ti] / 1e8
        out["amt_spike_t0"][:, c0:c1] = amt_spk[ti]

        # Skip forward return calculation during truncation parity check
        if cutoff_date is None:
            for m_i, t in enumerate(ti):
                t1 = int(t) + 1
                if t1 >= T_all:
                    continue
                buy_row = out["buyable_T1"][m_i, c0:c1]
                op1 = ao_c[t1]
                c0_px = ac_ff[t]
                valid_o = buy_row & np.isfinite(op1) & (op1 > 0) & np.isfinite(c0_px) & (c0_px > 0)
                out["t1_gap"][m_i, c0:c1] = np.where(valid_o, op1 / c0_px - 1.0, np.nan)

                for H in (5, 10, 15, 20):
                    t_ex = min(int(t) + H, T_all - 1)
                    if t_ex >= t1:
                        ex_px = exit_m[t_ex]
                        out[f"fwd_{H}d"][m_i, c0:c1] = np.where(valid_o & np.isfinite(ex_px), ex_px / op1 - 1.0, np.nan)
                        out[f"exit_idx_{H}d"][m_i, c0:c1] = np.where(valid_o, t_ex, -1)

                # Dynamic Trailing Stop + T+3 Fake-Bottom Fail-Safe
                # Vectorized over valid_o columns inside chunk!
                v_cols = np.flatnonzero(valid_o)
                if len(v_cols) > 0:
                    is20_row = is_20_global[c0:c1] | (is_cyb_global[c0:c1] if dates_use[t] >= "2020-08-24" else False)
                    for j_loc in v_cols:
                        o_px = float(op1[j_loc])
                        hard_sl = -0.09 if is20_row[j_loc] else -0.07
                        max_cl = o_px
                        ex_day = min(int(t) + 20, T_all - 1)
                        ex_px_f = float(exit_m[ex_day, j_loc])
                        regime_hi = False
                        max_k = min(20, T_all - 1 - int(t))
                        # If strong regime shift (>= 1.25x for 3+ days), extend cap up to 25d
                        if T_all - 1 - int(t) >= 22:
                            r_m5 = mkt_amt_ratio20_by_w2b_idx[t1 : min(T_all, int(t) + 6)]
                            if np.sum(r_m5 >= 1.25) >= 3:
                                regime_hi = True
                                max_k = min(25, T_all - 1 - int(t))
                                ex_day = int(t) + max_k
                                ex_px_f = float(exit_m[ex_day, j_loc])

                        for k in range(1, max_k):
                            tk = int(t) + k
                            cl_k = float(ac_ff[tk, j_loc])
                            if not np.isfinite(cl_k) or cl_k <= 0:
                                continue
                            if cl_k > max_cl:
                                max_cl = cl_k
                            cur_ret = cl_k / o_px - 1.0
                            max_ret = max_cl / o_px - 1.0
                            dd_peak = cl_k / max_cl - 1.0

                            trig_exit = False
                            if cur_ret <= hard_sl:
                                trig_exit = True
                            elif k == 3 and (mkt_amt_ratio20_by_w2b_idx[tk] < 1.05) and (cur_ret < 0.0):
                                trig_exit = True
                            elif max_ret >= 0.25 and dd_peak <= -0.10:
                                trig_exit = True
                            elif max_ret >= 0.12 and dd_peak <= -0.08:
                                trig_exit = True

                            if trig_exit and tk + 1 < T_all:
                                # Exit at tk+1 open if tradable (or next valid close)
                                op_next = float(ao_c[tk + 1, j_loc])
                                if ht_c[tk + 1, j_loc] and np.isfinite(op_next) and op_next > 0:
                                    ex_day = tk + 1
                                    ex_px_f = op_next
                                    break
                                elif np.isfinite(exit_m[tk + 1, j_loc]):
                                    ex_day = tk + 1
                                    ex_px_f = float(exit_m[tk + 1, j_loc])
                                    break
                        if np.isfinite(ex_px_f):
                            out["fwd_dyn"][m_i, c0 + j_loc] = ex_px_f / o_px - 1.0
                            out["exit_idx_dyn"][m_i, c0 + j_loc] = ex_day

        del ht_c, ac_c, ao_c, amt_c, r1_c, ac_ff, exit_m, df_ac, ma20, hi60, hi120
        del r40_all, max_r40_prev, amt_tr, df_amt, amt20, amt_med_prev, amt_spk, lim_c, zt_c, zt250
        gc.collect()

    print(f"[ExtractW2B] {M} dates x {N} stocks (cutoff={cutoff_date}) in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return out


def verify_stock_level_truncation(dates_w2b: np.ndarray, codes_w2b: np.ndarray, mkt_amt_arr: np.ndarray) -> dict:
    """Verify 2024-12-31 physical truncation parity (max_abs_diff == 0.0) on stock-level PIT features."""
    test_dates = ["2024-02-06", "2024-09-24", "2024-10-11"]
    sl_full = extract_w2b_slices_with_paths(test_dates, dates_w2b, mkt_amt_arr, cutoff_date=None)
    sl_trun = extract_w2b_slices_with_paths(test_dates, dates_w2b, mkt_amt_arr, cutoff_date="2024-12-31")

    max_diff = 0.0
    diffs = {}
    for k in ("dd_from_hi60", "dd_from_hi120", "dist_ma20", "max_ret40_past_250", "zt_cnt_250d", "amt20_yi", "amt_spike_t0"):
        a = sl_full[k]
        b = sl_trun[k]
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mismatch on {k}"
        both = np.isfinite(a) & np.isfinite(b)
        d = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
        if d > 1e-6:
            diffs[k] = d
        max_diff = max(max_diff, d)

    # Check auxiliary PIT tables (PM consensus, fund holdings, financials, earnings preannounce)
    _, pm_f, fh_f, fn_f, ep_f, kpl_f = load_aux_pit(cutoff_date=None)
    _, pm_t, fh_t, fn_t, ep_t, kpl_t = load_aux_pit(cutoff_date="2024-12-31")
    for td in test_dates:
        af = query_pit_stock_aux(td, codes_w2b, pm_f, fh_f, fn_f, ep_f, kpl_f)
        at = query_pit_stock_aux(td, codes_w2b, pm_t, fh_t, fn_t, ep_t, kpl_t)
        for k in ("pm_hold", "pm_max4q", "pm_nav_wt", "pm_add_cnt", "pm_wt_chg", "fund_cnt", "hold_pct", "rev_yoy", "np_yoy", "preann_pos", "preann_neg", "preann_amp"):
            a = np.asarray(af[k], dtype=np.float64)
            b = np.asarray(at[k], dtype=np.float64)
            assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mismatch aux {k} on {td}"
            both = np.isfinite(a) & np.isfinite(b)
            d = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
            if d > 1e-12:
                diffs[f"{td}_{k}"] = d
            max_diff = max(max_diff, d)

    assert max_diff == 0.0, f"Stock-level truncation leak: {diffs}"
    proof = {"test_dates": test_dates, "max_abs_diff": max_diff, "diffs": diffs, "status": "PASS"}
    print(f"[StockTruncCheck PASS] test_dates={test_dates} | max_abs_diff={max_diff}", flush=True)
    return proof


def build_archetype_selections(
    d: str,
    mi: int,
    sl: dict,
    aux: dict,
    p_row: pd.Series,
    tickers_w2b: np.ndarray,
    sw1_names: list[str],
    sw2_names: list[str],
    use_sweet_gap: bool,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Returns {archetype_name: (candidate_indices, causal_ranking_scores)} sorted descending by score.
    """
    buy = sl["buyable_T1"][mi]
    bt = sl["board_type"]
    is_20 = np.array([str(t).startswith(("688", "689")) for t in tickers_w2b], dtype=bool)
    if d >= "2020-08-24":
        is_20 = is_20 | np.array([str(t).startswith(("300", "301")) for t in tickers_w2b], dtype=bool)
    is_10 = (bt != 2) & (~is_20)
    is_non_bj = (bt != 2)

    fmv = np.nan_to_num(sl["float_mv_yi"][mi], nan=0.0)
    amt20 = np.nan_to_num(sl["amt20_yi"][mi], nan=0.0)
    amt_spk = np.nan_to_num(sl["amt_spike_t0"][mi], nan=1.0)
    dl = np.nan_to_num(sl["days_listed"][mi], nan=0.0)
    r1 = np.nan_to_num(sl["ret_1d"][mi], nan=0.0)
    r20 = np.nan_to_num(sl["ret_20d"][mi], nan=0.0)
    dd60 = np.nan_to_num(sl["dd_from_hi60"][mi], nan=0.0)
    dd120 = np.nan_to_num(sl["dd_from_hi120"][mi], nan=0.0)
    dma20 = np.nan_to_num(sl["dist_ma20"][mi], nan=0.0)
    mr40 = np.nan_to_num(sl["max_ret40_past_250"][mi], nan=0.0)
    zt250 = np.nan_to_num(sl["zt_cnt_250d"][mi], nan=0.0)
    gap = np.nan_to_num(sl["t1_gap"][mi], nan=9.9)

    pm_hold = aux["pm_hold"]
    pm_max4q = aux["pm_max4q"]
    pm_wt = aux["pm_nav_wt"]
    pm_add = aux["pm_add_cnt"]
    fc = aux["fund_cnt"]
    rvy = np.nan_to_num(aux["rev_yoy"], nan=-999.0)
    npy = np.nan_to_num(aux["np_yoy"], nan=-999.0)
    p_pos = aux["preann_pos"] == 1
    p_neg = aux["preann_neg"] == 1
    p_amp = np.clip(aux["preann_amp"], 0.0, 300.0) / 100.0

    sw1_arr = np.array(sw1_names + ["未知"])
    sw2_arr = np.array(sw2_names + ["未知"])
    sw1_id = np.clip(sl["sw_l1"][mi], 0, len(sw1_names))
    sw2_id = np.clip(sl["sw_l2"][mi], 0, len(sw2_names))
    s1_str = sw1_arr[sw1_id]
    s2_str = sw2_arr[sw2_id]

    is_broker = np.isin(s2_str, ["证券Ⅱ", "多元金融"])
    is_fintech = is_broker | (np.isin(s2_str, ["软件开发", "IT服务Ⅱ", "计算机设备", "互联网电商"]) & aux["is_kpl_ft"])
    is_semi_ai = np.isin(s2_str, ["半导体", "通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ"]) | np.isin(s1_str, ["电子", "计算机", "通信"])
    is_ne_bio = np.isin(s2_str, ["电池", "光伏设备", "电网设备", "风电设备", "自动化设备", "化学制药", "生物制品", "医疗器械", "医疗服务", "汽车零部件"])
    is_bank_div = np.isin(s1_str, ["银行", "公用事业", "煤炭", "石油石化", "交通运输"]) | (s2_str == "保险Ⅱ")
    is_cons_re = np.isin(s1_str, ["房地产", "食品饮料", "家用电器", "社会服务"])

    gap_ok = (gap >= -0.025) & (gap <= 0.055) if use_sweet_gap else np.ones(len(tickers_w2b), dtype=bool)
    liq = buy & is_non_bj & (fmv >= 25.0) & (amt20 >= 1.0) & (dl >= 60) & gap_ok
    liq_subnew = buy & is_non_bj & (fmv >= 20.0) & (amt20 >= 0.8) & (dl >= 20) & gap_ok

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    def _rank(mask: np.ndarray, score: np.ndarray, key: str):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            out[key] = (idx, np.array([], dtype=np.float64))
            return
        sc = score[idx]
        ord_i = np.argsort(-sc)
        out[key] = (idx[ord_i], sc[ord_i])

    # 流派 A: 上轮公募 Top 50 重仓错杀龙 (prev_year_top50_pit strictly, genuine recent dd60 <= -15%!)
    m_A_strict = liq & ((pm_max4q >= 2.0) | (pm_wt >= 1.5)) & (dd60 <= -0.15) & (r1 >= 0.02) & (amt_spk >= 1.10) & (~p_neg)
    if not np.any(m_A_strict) and d >= "2016-05-01":
        m_A_strict = liq & (pm_max4q >= 1.0) & (dd60 <= -0.12) & (r1 >= 0.01)
    sc_A = 0.35 * np.log1p(pm_max4q) + 0.20 * np.log1p(pm_wt) + 0.55 * (-dd60) + 0.45 * r1 + 0.12 * np.minimum(amt_spk, 3.0)
    _rank(m_A_strict, sc_A, "A_Top50PM_Wronged")

    # A2: 高弹性 20cm 公募 Top 50 错杀龙 (20cm growth/tech + prev_year_top50_pit + dd60 <= -15%)
    m_A2 = liq & is_20 & ((pm_max4q >= 1.0) | (pm_wt >= 0.8)) & (dd60 <= -0.15) & (r1 >= 0.03) & (amt_spk >= 1.15) & (~p_neg)
    _rank(m_A2, sc_A, "A2_Top50PM_20cm")

    # 流派 B: 上轮市场动量真龙头错杀反抽
    m_B = liq & ((mr40 >= 0.35) | (zt250 >= 4.0)) & ((dd60 <= -0.18) | (dd120 <= -0.25)) & (r1 >= 0.03) & (amt_spk >= 1.15)
    sc_B = 0.45 * np.minimum(mr40, 1.5) + 0.45 * (-dd60) + 0.40 * r1 + 0.15 * np.minimum(amt_spk, 3.5)
    _rank(m_B, sc_B, "B_PrevMom_Wronged")

    # 流派 AB: 双核交叉 —— 去年 Top 50 公募持有 + 上轮动量龙头 + 近期真错杀(dd60<=-15%)放量反攻
    m_AB = liq & (pm_max4q >= 1.0) & ((mr40 >= 0.25) | (zt250 >= 2.0)) & (dd60 <= -0.15) & (r1 >= 0.025) & (amt_spk >= 1.10) & (~p_neg)
    if not np.any(m_AB):
        m_AB = m_A_strict
    sc_AB = 0.25 * np.log1p(pm_max4q) + 0.35 * np.minimum(mr40, 1.5) + 0.50 * (-dd60) + 0.40 * r1 + 0.12 * np.minimum(amt_spk, 3.0)
    _rank(m_AB, sc_AB, "AB_Top50PM_x_PrevMom")

    # 流派 C: 政策大模型原文点名受益行业龙一
    named_mask = np.zeros(len(tickers_w2b), dtype=bool)
    if p_row.get("llm_ns_broker_fintech_5d", 0) > 0:
        named_mask |= is_fintech
    if p_row.get("llm_ns_semi_ai_tech_5d", 0) > 0:
        named_mask |= is_semi_ai
    if p_row.get("llm_ns_new_energy_bio_5d", 0) > 0:
        named_mask |= is_ne_bio
    if p_row.get("llm_ns_soe_div_bank_5d", 0) > 0:
        named_mask |= is_bank_div
    if p_row.get("llm_ns_cons_re_5d", 0) > 0:
        named_mask |= is_cons_re
    if not np.any(named_mask):
        named_mask = is_fintech | is_semi_ai
    m_C = liq & named_mask & (r1 >= 0.025) & (amt_spk >= 1.10)
    sc_C = 0.50 * r1 + 0.15 * np.minimum(amt_spk, 3.5) + 0.15 * np.log1p(amt20) + 0.05 * np.log1p(fmv)
    _rank(m_C, sc_C, "C_PolicyLLM_Named_Leader")

    # 流派 D: 高弹性 20cm 科创/创业板超跌反攻王 (不限 Top50 / 不限前牛股，纯超跌高弹性!)
    m_D = liq & is_20 & ((dd60 <= -0.20) | (dd120 <= -0.30)) & (r1 >= 0.045) & (amt_spk >= 1.20)
    sc_D = 0.45 * (-dd60) + 0.50 * r1 + 0.15 * np.minimum(amt_spk, 3.5)
    _rank(m_D, sc_D, "D_20cm_Oversold_Rebound")

    # 流派 E: 券商 / 互联网金融 / 非银流动性第一旗手
    m_E = liq & is_fintech & (r1 >= 0.02)
    sc_E = 0.60 * r1 + 0.15 * np.minimum(amt_spk, 3.5) + 0.10 * is_20.astype(float) + 0.05 * np.log1p(amt20)
    _rank(m_E, sc_E, "E_Broker_Fintech_Flag")

    # 流派 F: 轻筹码次新 + 业绩预增高弹性机构票
    m_F = liq_subnew & ((dl <= 750) | ((fc > 0) & (fc <= 25))) & (p_pos | (rvy >= 15.0) | (npy >= 20.0)) & (~p_neg) & (r1 >= 0.025)
    sc_F = 0.40 * r1 + 0.25 * p_amp + 0.15 * np.minimum(amt_spk, 3.0) + 0.15 * (-dd60)
    _rank(m_F, sc_F, "F_LightChip_SubNew_Preann")

    # 路由 R: 三路资金路由律 (信用/券商松绑 -> E; 外部/国家队托底 -> AB/A; 科技改革点名 -> C)
    is_broker_lever = (p_row.get("llm_hl_MARGIN_BROKERAGE_10d", 0) >= 1) and (p_row.get("w1b_amt_ratio20", 1.0) >= 1.25)
    is_tech_named = (p_row.get("llm_hl_TECH_BOARD_REFORM_10d", 0) >= 1) and (p_row.get("v3_score_eod", 0) < 75)
    if is_broker_lever and len(out["E_Broker_Fintech_Flag"][0]) > 0:
        out["R_3Way_Capital_Router"] = out["E_Broker_Fintech_Flag"]
    elif is_tech_named and len(out["C_PolicyLLM_Named_Leader"][0]) > 0:
        out["R_3Way_Capital_Router"] = out["C_PolicyLLM_Named_Leader"]
    elif len(out["AB_Top50PM_x_PrevMom"][0]) > 0:
        out["R_3Way_Capital_Router"] = out["AB_Top50PM_x_PrevMom"]
    else:
        out["R_3Way_Capital_Router"] = out["B_PrevMom_Wronged"]

    return out


def compute_portfolio_stats(trades: list[dict], dates_w2b: np.ndarray, csi300_open_map: dict, csi300_close_map: dict) -> dict:
    """Compute Guard 16-20, IS 21-24, OOS 25-26, 2021-2026 annuals, CSI300 excess, WR, P/L ratio, max DD, ex-Top2."""
    if not trades:
        return {}
    df = pd.DataFrame(trades).sort_values("signal_date").reset_index(drop=True)
    rets = df["net_ret"].to_numpy(dtype=np.float64)
    bench = df["bench_ret"].to_numpy(dtype=np.float64)

    def _slice_stats(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {"n": 0, "comp_pct": 0.0, "bench_pct": 0.0, "excess_pct": 0.0, "wr_pct": None, "mean_pct": None, "pl_ratio": None, "max_dd_pct": None}
        r = sub["net_ret"].to_numpy(dtype=np.float64)
        b = sub["bench_ret"].to_numpy(dtype=np.float64)
        comp = (float(np.prod(1.0 + r)) - 1.0) * 100.0
        b_comp = (float(np.prod(1.0 + b)) - 1.0) * 100.0
        wins = r[r > 0]
        losses = r[r <= 0]
        pl = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 1e-9) else (99.0 if len(losses) == 0 else 0.0)
        eq = np.cumprod(1.0 + r)
        pk = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
        mdd = float(np.min(eq / np.maximum(pk, 1e-9) - 1.0)) * 100.0
        return {
            "n": int(len(sub)),
            "comp_pct": round(comp, 1),
            "bench_pct": round(b_comp, 1),
            "excess_pct": round(comp - b_comp, 1),
            "wr_pct": round(float(np.mean(r > 0)) * 100.0, 1),
            "mean_pct": round(float(np.mean(r)) * 100.0, 2),
            "pl_ratio": round(pl, 2),
            "max_dd_pct": round(mdd, 1),
        }

    # Ex-Top-2 Winners across full sample and 2021-2026
    if len(rets) > 2:
        ord_desc = np.argsort(-rets)
        keep_ex2 = np.ones(len(rets), dtype=bool)
        keep_ex2[ord_desc[:2]] = False
        ex2_full = (float(np.prod(1.0 + rets[keep_ex2])) - 1.0) * 100.0
    else:
        ex2_full = 0.0

    sub_2126 = df[df["signal_date"] >= "2021-01-01"]
    if len(sub_2126) > 2:
        r21 = sub_2126["net_ret"].to_numpy(dtype=np.float64)
        o21 = np.argsort(-r21)
        k21 = np.ones(len(r21), dtype=bool)
        k21[o21[:2]] = False
        ex2_2126 = (float(np.prod(1.0 + r21[k21])) - 1.0) * 100.0
    else:
        ex2_2126 = 0.0

    # Calendar year CSI300 buy-and-hold benchmark for annual excess!
    ann = {}
    for yr in ("2021", "2022", "2023", "2024", "2025", "2026"):
        sub_y = df[df["year"] == yr]
        st_y = _slice_stats(sub_y)
        # Full-year CSI300 return from first trading day close/open in year to last
        yr_dts = [dt for dt in sorted(csi300_close_map.keys()) if dt[:4] == yr]
        if len(yr_dts) >= 2:
            c300_cal = (csi300_close_map[yr_dts[-1]] / csi300_open_map[yr_dts[0]] - 1.0) * 100.0
        else:
            c300_cal = 0.0
        st_y["csi300_cal_pct"] = round(c300_cal, 1)
        st_y["excess_vs_cal_pct"] = round(st_y["comp_pct"] - c300_cal, 1)
        ann[yr] = st_y

    return {
        "Guard_16_20": _slice_stats(df[df["signal_date"] <= "2020-12-31"]),
        "IS_21_24": _slice_stats(df[(df["signal_date"] >= "2021-01-01") & (df["signal_date"] <= "2024-12-31")]),
        "OOS_25_26": _slice_stats(df[df["signal_date"] >= "2025-01-01"]),
        "Full_10Y": _slice_stats(df),
        "All_21_26": _slice_stats(sub_2126),
        "ex_top2_full_pct": round(ex2_full, 1),
        "ex_top2_2126_pct": round(ex2_2126, 1),
        "Annual": ann,
    }


def main() -> None:
    t0 = time.time()
    pit = pd.read_parquet(OUT_DIR / "w1b_daily_pit_panel_2016_2026.parquet")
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

    # Map w1b_amt_ratio20 onto W2B_MMAP date axis
    amt_r20_w2b = np.ones(len(dates_w2b), dtype=np.float32)
    w2b_d2i = {str(d): i for i, d in enumerate(dates_w2b)}
    for idx_p, d_p in enumerate(pit_dates):
        wi = w2b_d2i.get(d_p)
        if wi is not None:
            v = pit.at[idx_p, "w1b_amt_ratio20"]
            amt_r20_w2b[wi] = float(v) if pd.notna(v) else 1.0

    # 1. Verify stock-level 2024-12-31 truncation parity FIRST!
    stock_trunc_proof = verify_stock_level_truncation(dates_w2b, codes_w2b, amt_r20_w2b)

    # 2. Define 7 Test Trigger Regimes (covering Golden 100%, Policy+V3, High-Freq V3, Canonical Major)
    def col(c: str, dflt: float = 0.0) -> np.ndarray:
        return pit[c].fillna(dflt).to_numpy(dtype=np.float64)

    dd60 = col("bench_dd_60d")
    dd60_m5 = col("w1b_bench_dd60_min5d")
    amtr20 = col("w1b_amt_ratio20", 1.0)
    amtj1 = col("w1b_amt_jump1d", 1.0)
    etf_spk = col("etf_max_spike", 1.0)
    cl10 = col("pos_cluster_causal_10d")
    hr5 = col("llm_is_hard_action_rescue_5d")
    rwt10 = col("llm_rescue_wt_10d")
    sm10 = col("llm_is_state_min_rescue_10d")
    v3_eod = col("v3_score_eod")
    v3_m5 = col("w1b_v3_max5_eod_or_live")
    v3_m10 = col("w1b_v3_max10_eod_or_live")
    v3_j1 = np.maximum(col("v3_eod_jump_1d"), col("v3_live_jump_1d"))
    up_r = col("up_ratio", 0.5)
    p_ma20_m5 = col("w1b_pct_ma20_min5d", 0.5)
    dt_p5 = col("w1b_dt_prev5max")

    regimes_raw = {
        "TR1_Research_Exact_100WR": (dd60 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2),
        "TR2_ResTri_Or_V3ge65": ((dd60 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2)) | ((v3_eod >= 65) & (dd60 <= -0.08)),
        "TR3_ResTri_Min5d_HardOrV3": (dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2) & ((hr5 >= 1) | (v3_m5 >= 65)),
        "TR4_Heavy4D_Golden": (((v3_m10 >= 60) & (sm10 >= 1)) | (rwt10 >= 28) | ((v3_m5 >= 75) & (cl10 >= 1))) & ((dd60 <= -0.08) | (p_ma20_m5 <= 0.16) | (dt_p5 >= 50)) & ((amtr20 >= 1.20) | (amtj1 >= 1.30)) & (up_r >= 0.70),
        "TR5_V3_Surge_Jump15": (v3_eod >= 60) & (v3_j1 >= 15),
        "TR6_Broad_Golden_Union": (
            ((dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (cl10 >= 2) & ((hr5 >= 1) | (v3_m5 >= 65)))
            | ((v3_eod >= 65) & (dd60_m5 <= -0.06) & (amtr20 >= 1.15) & (up_r >= 0.72))
            | (((v3_m10 >= 60) & (sm10 >= 1)) & (dd60_m5 <= -0.08) & (amtr20 >= 1.20) & (up_r >= 0.70))
        ),
    }

    CANONICAL_DATES = [
        "2016-03-18", "2018-10-19", "2018-10-22", "2019-01-04", "2020-02-04",
        "2022-03-16", "2022-04-27", "2022-11-01", "2023-07-24", "2023-10-25",
        "2024-02-06", "2024-06-24", "2024-09-24", "2025-04-08",
        "2026-04-08", "2026-07-20", "2026-10-09", "2026-11-04", "2026-11-27",
    ]
    # Keep canonical deduplicated by 10d except show exact historical episodes (2026-11-27 is pending Monday)
    regimes_eps: dict[str, list[str]] = {}
    all_target_dates = set()
    for rname, rmask in regimes_raw.items():
        dts = [pit_dates[i] for i in np.flatnonzero(rmask) if pit_dates[i] <= "2026-11-25"]
        eps = dedup_episodes(dts, pit_d2i, gap_td=10)
        regimes_eps[rname] = eps
        all_target_dates.update(eps)

    canon_backtest = [d for d in CANONICAL_DATES if d <= "2026-11-25"]
    regimes_eps["TR7_Canonical_Major"] = canon_backtest
    all_target_dates.update(canon_backtest)

    # Also add episodes for Three-Way Capital Routing check
    for d in all_target_dates.copy():
        pass
    target_sorted = sorted(all_target_dates)
    print(f"[W1B-Step2] Total unique episode dates across all regimes: {len(target_sorted)}", flush=True)

    # 3. Extract W2B_MMAP slices & attach full PIT aux tables
    sl = extract_w2b_slices_with_paths(target_sorted, dates_w2b, amt_r20_w2b, cutoff_date=None)
    sl["board_type"] = bt_w2b
    sl_dates = sl["dates"].tolist()
    sl_d2i = {d: i for i, d in enumerate(sl_dates)}

    names_map, pm_q_list, fh_map, fn_map, ep_map, kpl_fintech_first = load_aux_pit(cutoff_date=None)
    aux_by_date = {}
    for d in sl_dates:
        aux_by_date[d] = query_pit_stock_aux(d, codes_w2b, pm_q_list, fh_map, fn_map, ep_map, kpl_fintech_first)
    print(f"[W1B-Step2] Attached PIT Top50-PM + Fund + Fin + Preann + KPL on {len(sl_dates)} dates | RSS={rss_mb()} MB", flush=True)

    # Build CSI300 open/close maps on W2B_MMAP index
    csi300_open_by_idx = {}
    csi300_close_by_idx = {}
    csi300_open_by_date = {}
    csi300_close_by_date = {}
    for idx_p, d_p in enumerate(pit_dates):
        o_v = pit.at[idx_p, "dmp_csi300_open"]
        c_v = pit.at[idx_p, "dmp_csi300_close"]
        if pd.notna(o_v) and pd.notna(c_v):
            csi300_open_by_date[d_p] = float(o_v)
            csi300_close_by_date[d_p] = float(c_v)
            wi = w2b_d2i.get(d_p)
            if wi is not None:
                csi300_open_by_idx[wi] = float(o_v)
                csi300_close_by_idx[wi] = float(c_v)

    # 4. Run Full Arena: 7 Trigger Regimes x 9 Archetypes x 3 Slots (1/2/3) x 5 Horizons (5d/10d/15d/20d/DynTrail) x 2 GapModes
    ARCHETYPES = [
        "A_Top50PM_Wronged",
        "A2_Top50PM_20cm",
        "B_PrevMom_Wronged",
        "AB_Top50PM_x_PrevMom",
        "C_PolicyLLM_Named_Leader",
        "D_20cm_Oversold_Rebound",
        "E_Broker_Fintech_Flag",
        "F_LightChip_SubNew_Preann",
        "R_3Way_Capital_Router",
    ]
    HORIZONS = [
        ("5d", "fwd_5d", "exit_idx_5d"),
        ("10d", "fwd_10d", "exit_idx_10d"),
        ("15d", "fwd_15d", "exit_idx_15d"),
        ("20d", "fwd_20d", "exit_idx_20d"),
        ("DynTrail", "fwd_dyn", "exit_idx_dyn"),
    ]

    # Pre-build archetype candidate rankings per (date, sweet_gap)
    sel_cache: dict[tuple[str, bool], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for d in sl_dates:
        mi = sl_d2i[d]
        pi = pit_d2i[d]
        p_row = pit.iloc[pi]
        aux = aux_by_date[d]
        for sg in (True, False):
            sel_cache[(d, sg)] = build_archetype_selections(
                d, mi, sl, aux, p_row, tickers_w2b, sw1_names, sw2_names, use_sweet_gap=sg
            )

    summary_rows = []
    best_ledger_records = []

    for sg in (True, False):
        gap_lbl = "SweetGap" if sg else "NoGapFilter"
        for rname, eps in regimes_eps.items():
            for aname in ARCHETYPES:
                for slots in (1, 2, 3):
                    for h_lbl, f_col, ex_col in HORIZONS:
                        # Skip non-core combos for NoGapFilter to keep CSV compact while preserving full SweetGap grid
                        if (not sg) and (slots != 1 or h_lbl not in ("10d", "20d", "DynTrail")):
                            continue
                        trades = []
                        for d in eps:
                            if d not in sl_d2i:
                                continue
                            mi = sl_d2i[d]
                            t_entry = int(sl["t_indices"][mi]) + 1
                            if t_entry >= len(dates_w2b):
                                continue
                            cands, _ = sel_cache[(d, sg)][aname]
                            f_arr = sl[f_col][mi]
                            ex_arr = sl[ex_col][mi]
                            picked = [int(j) for j in cands if np.isfinite(f_arr[j]) and ex_arr[j] >= t_entry][:slots]
                            if not picked:
                                continue
                            ep_rets = [float(f_arr[j]) - COST_RT for j in picked]
                            # Average exit index for benchmark window
                            ex_b = int(round(np.mean([int(ex_arr[j]) for j in picked])))
                            o_c3 = csi300_open_by_idx.get(t_entry, np.nan)
                            c_c3 = csi300_close_by_idx.get(ex_b, np.nan)
                            b_ret = (c_c3 / o_c3 - 1.0) if (np.isfinite(o_c3) and np.isfinite(c_c3) and o_c3 > 0) else 0.0
                            trades.append({
                                "signal_date": d,
                                "year": d[:4],
                                "net_ret": float(np.mean(ep_rets)),
                                "bench_ret": float(b_ret),
                                "n_filled": len(picked),
                            })
                        st = compute_portfolio_stats(trades, dates_w2b, csi300_open_by_date, csi300_close_by_date)
                        if not st:
                            continue
                        rec = {
                            "gap_mode": gap_lbl,
                            "trigger_regime": rname,
                            "archetype": aname,
                            "slots": slots,
                            "horizon": h_lbl,
                            "n_trades_10y": st["Full_10Y"]["n"],
                            "full_10y_comp_pct": st["Full_10Y"]["comp_pct"],
                            "full_10y_excess_pct": st["Full_10Y"]["excess_pct"],
                            "full_10y_wr_pct": st["Full_10Y"]["wr_pct"],
                            "full_10y_mean_pct": st["Full_10Y"]["mean_pct"],
                            "full_10y_pl_ratio": st["Full_10Y"]["pl_ratio"],
                            "full_10y_mdd_pct": st["Full_10Y"]["max_dd_pct"],
                            "ex_top2_10y_pct": st["ex_top2_full_pct"],
                            "guard_16_20_n": st["Guard_16_20"]["n"],
                            "guard_16_20_comp_pct": st["Guard_16_20"]["comp_pct"],
                            "guard_16_20_excess_pct": st["Guard_16_20"]["excess_pct"],
                            "guard_16_20_wr_pct": st["Guard_16_20"]["wr_pct"],
                            "is_21_24_n": st["IS_21_24"]["n"],
                            "is_21_24_comp_pct": st["IS_21_24"]["comp_pct"],
                            "is_21_24_excess_pct": st["IS_21_24"]["excess_pct"],
                            "is_21_24_wr_pct": st["IS_21_24"]["wr_pct"],
                            "oos_25_26_n": st["OOS_25_26"]["n"],
                            "oos_25_26_comp_pct": st["OOS_25_26"]["comp_pct"],
                            "oos_25_26_excess_pct": st["OOS_25_26"]["excess_pct"],
                            "oos_25_26_wr_pct": st["OOS_25_26"]["wr_pct"],
                            "all_21_26_comp_pct": st["All_21_26"]["comp_pct"],
                            "all_21_26_wr_pct": st["All_21_26"]["wr_pct"],
                            "ex_top2_2126_pct": st["ex_top2_2126_pct"],
                        }
                        for yr in ("2021", "2022", "2023", "2024", "2025", "2026"):
                            rec[f"yr_{yr}_pct"] = st["Annual"][yr]["comp_pct"]
                            rec[f"yr_{yr}_csi300_cal_pct"] = st["Annual"][yr]["csi300_cal_pct"]
                            rec[f"yr_{yr}_excess_vs_cal_pct"] = st["Annual"][yr]["excess_vs_cal_pct"]
                        summary_rows.append(rec)

    df_pk = pd.DataFrame(summary_rows).sort_values(
        ["full_10y_wr_pct", "full_10y_comp_pct"], ascending=[False, False]
    ).reset_index(drop=True)
    df_pk.to_csv(OUT_DIR / "six_archetypes_pk_summary.csv", index=False, encoding="utf-8-sig")

    # 5. Three-Way Capital Routing Empirical Audit across Regimes (5d vs 10d vs 20d)
    # Classify TR6_Broad_Golden_Union + TR7_Canonical_Major union episodes by Crisis Origin!
    routing_union = sorted(set(regimes_eps["TR6_Broad_Golden_Union"]) | set(regimes_eps["TR7_Canonical_Major"]))
    routing_rows = []
    for d in routing_union:
        if d not in sl_d2i:
            continue
        mi = sl_d2i[d]
        pi = pit_d2i[d]
        pr = pit.iloc[pi]
        # Crisis bucket
        if (pr.get("llm_hl_MARGIN_BROKERAGE_10d", 0) >= 1) and (pr.get("w1b_amt_ratio20", 1.0) >= 1.20):
            crisis = "Credit_Broker_Liquidity"
        elif (pr.get("v3_score_eod", 0) >= 70) or (pr.get("llm_hl_HUIJIN_BUY_10d", 0) >= 1) or (pr.get("llm_hl_PBOC_SFISF_10d", 0) >= 1):
            crisis = "External_NT_Floor"
        else:
            crisis = "Tech_Reform_or_Broad"

        for aname in ("A_Top50PM_Wronged", "AB_Top50PM_x_PrevMom", "B_PrevMom_Wronged", "C_PolicyLLM_Named_Leader", "E_Broker_Fintech_Flag", "F_LightChip_SubNew_Preann"):
            cands, _ = sel_cache[(d, True)][aname]
            picked = [int(j) for j in cands if np.isfinite(sl["fwd_20d"][mi, j])][:2]
            if not picked:
                continue
            routing_rows.append({
                "date": d, "crisis": crisis, "archetype": aname,
                "r5d": float(np.mean(sl["fwd_5d"][mi, picked]) - COST_RT) * 100.0,
                "r10d": float(np.mean(sl["fwd_10d"][mi, picked]) - COST_RT) * 100.0,
                "r20d": float(np.mean(sl["fwd_20d"][mi, picked]) - COST_RT) * 100.0,
            })
    df_route = pd.DataFrame(routing_rows)
    route_agg = df_route.groupby(["crisis", "archetype"]).agg(
        n=("date", "count"),
        r5d_mean=("r5d", "mean"), r5d_wr=("r5d", lambda s: float(np.mean(s > 0)) * 100.0),
        r10d_mean=("r10d", "mean"), r10d_wr=("r10d", lambda s: float(np.mean(s > 0)) * 100.0),
        r20d_mean=("r20d", "mean"), r20d_wr=("r20d", lambda s: float(np.mean(s > 0)) * 100.0),
    ).round(2).reset_index()
    route_agg.to_csv(OUT_DIR / "three_way_routing_audit.csv", index=False, encoding="utf-8-sig")

    # 6. Major Policy Bottoms Trade-by-Trade Buy Ledger (1-slot & 2-slot for Top50PM_Wronged & AB & B)
    sw2_arr = np.array(sw2_names + ["未知"])
    ledger_rows = []
    for d in canon_backtest:
        if d not in sl_d2i:
            continue
        mi = sl_d2i[d]
        aux = aux_by_date[d]
        t_entry = int(sl["t_indices"][mi]) + 1
        if t_entry >= len(dates_w2b):
            continue
        entry_dt = str(dates_w2b[t_entry])
        for aname in ("D_20cm_Oversold_Rebound", "B_PrevMom_Wronged", "AB_Top50PM_x_PrevMom", "A_Top50PM_Wronged", "A2_Top50PM_20cm", "E_Broker_Fintech_Flag", "C_PolicyLLM_Named_Leader"):
            cands, _ = sel_cache[(d, True)][aname]
            picked = [int(j) for j in cands if np.isfinite(sl["fwd_20d"][mi, j])][:2]
            for rank_i, j in enumerate(picked, start=1):
                c6 = str(codes_w2b[j])
                sw2_id = int(min(max(0, sl["sw_l2"][mi, j]), len(sw2_names)))
                ex_20 = int(sl["exit_idx_20d"][mi, j])
                ex_dyn = int(sl["exit_idx_dyn"][mi, j])
                o_c3 = csi300_open_by_idx.get(t_entry, np.nan)
                c_c3_20 = csi300_close_by_idx.get(ex_20, np.nan)
                b20 = (c_c3_20 / o_c3 - 1.0) * 100.0 if (np.isfinite(o_c3) and np.isfinite(c_c3_20)) else np.nan
                ledger_rows.append({
                    "signal_date": d,
                    "entry_date": entry_dt,
                    "archetype": aname,
                    "slot_rank": rank_i,
                    "ticker": str(tickers_w2b[j]),
                    "name": names_map.get(c6, c6),
                    "sw2": str(sw2_arr[sw2_id]),
                    "t0_ret_pct": round(float(sl["ret_1d"][mi, j]) * 100.0, 2),
                    "t1_gap_pct": round(float(sl["t1_gap"][mi, j]) * 100.0, 2),
                    "dd60_pct": round(float(sl["dd_from_hi60"][mi, j]) * 100.0, 1),
                    "mr40_past250_pct": round(float(sl["max_ret40_past_250"][mi, j]) * 100.0, 1) if np.isfinite(sl["max_ret40_past_250"][mi, j]) else None,
                    "pm_top50_hold_cnt": int(aux["pm_hold"][j]),
                    "pm_top50_max4q": int(aux["pm_max4q"][j]),
                    "pm_nav_wt_pct": round(float(aux["pm_nav_wt"][j]), 2),
                    "top_holding_funds": aux["pm_funds"][j],
                    "net_5d_pct": round((float(sl["fwd_5d"][mi, j]) - COST_RT) * 100.0, 2) if np.isfinite(sl["fwd_5d"][mi, j]) else None,
                    "net_10d_pct": round((float(sl["fwd_10d"][mi, j]) - COST_RT) * 100.0, 2) if np.isfinite(sl["fwd_10d"][mi, j]) else None,
                    "net_20d_pct": round((float(sl["fwd_20d"][mi, j]) - COST_RT) * 100.0, 2) if np.isfinite(sl["fwd_20d"][mi, j]) else None,
                    "net_dyn_pct": round((float(sl["fwd_dyn"][mi, j]) - COST_RT) * 100.0, 2) if np.isfinite(sl["fwd_dyn"][mi, j]) else None,
                    "exit_date_20d": str(dates_w2b[ex_20]) if ex_20 >= 0 else None,
                    "exit_date_dyn": str(dates_w2b[ex_dyn]) if ex_dyn >= 0 else None,
                    "csi300_20d_pct": round(b20, 2) if np.isfinite(b20) else None,
                })
    df_ledger = pd.DataFrame(ledger_rows)
    df_ledger.to_csv(OUT_DIR / "major_policy_bottoms_trades_ledger.csv", index=False, encoding="utf-8-sig")

    # 7. Monday 2026-11-30 Live Watchlist (from 2026-11-27 close + 2026-Q3 prev_year_top50_pit!)
    tf27 = pd.read_parquet(MON_DIR / "today_20261127_features.parquet")
    tf27["c6"] = tf27["c6"].astype(str).str.zfill(6)
    # Compute exact mr40_past_250 & dd60 up to 2026-11-27 using W2B_MMAP up to 2026-11-26 + ret_t0 on 11-27
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    T_w2b = ac_mm.shape[0]
    mr40_26 = np.full(len(codes_w2b), np.nan, dtype=np.float32)
    dd60_27 = np.full(len(codes_w2b), np.nan, dtype=np.float32)
    amt20_med = np.full(len(codes_w2b), np.nan, dtype=np.float32)
    c6_to_j = {str(c): j for j, c in enumerate(codes_w2b)}
    ret27_by_j = np.zeros(len(codes_w2b), dtype=np.float32)
    for _, r in tf27.iterrows():
        j = c6_to_j.get(r["c6"])
        if j is not None and pd.notna(r["ret_t0"]):
            ret27_by_j[j] = float(r["ret_t0"])

    for c0 in range(0, len(codes_w2b), 1000):
        c1 = min(len(codes_w2b), c0 + 1000)
        ac_sub = pd.DataFrame(np.where(ht_mm[T_w2b - 270 :, c0:c1], ac_mm[T_w2b - 270 :, c0:c1], np.nan)).ffill().to_numpy(dtype=np.float32)
        r40_s = ac_sub[40:] / ac_sub[:-40] - 1.0
        mr40_26[c0:c1] = np.nanmax(r40_s[:-15], axis=0)
        px27 = ac_sub[-1] * (1.0 + ret27_by_j[c0:c1])
        hi60_27 = np.maximum(np.nanmax(ac_sub[-59:], axis=0), px27)
        dd60_27[c0:c1] = px27 / np.maximum(hi60_27, 1e-6) - 1.0
        amt_sub = np.where(ht_mm[T_w2b - 25 :, c0:c1], amt_mm[T_w2b - 25 :, c0:c1], np.nan)
        amt20_med[c0:c1] = np.nanmedian(amt_sub[-20:], axis=0)

    aux27 = query_pit_stock_aux("2026-11-27", codes_w2b, pm_q_list, fh_map, fn_map, ep_map, kpl_fintech_first)
    tf27["mr40_past_250"] = [float(mr40_26[c6_to_j[c]]) if c in c6_to_j else 0.0 for c in tf27["c6"]]
    tf27["dd60_t0"] = [float(dd60_27[c6_to_j[c]]) if c in c6_to_j else float(r_20) for c, r_20 in zip(tf27["c6"], tf27["ret_20d_pre"].fillna(0.0))]
    tf27["pm_hold"] = [int(aux27["pm_hold"][c6_to_j[c]]) if c in c6_to_j else 0 for c in tf27["c6"]]
    tf27["pm_max4q"] = [int(aux27["pm_max4q"][c6_to_j[c]]) if c in c6_to_j else 0 for c in tf27["c6"]]
    tf27["pm_nav_wt"] = [round(float(aux27["pm_nav_wt"][c6_to_j[c]]), 2) if c in c6_to_j else 0.0 for c in tf27["c6"]]
    tf27["pm_funds"] = [aux27["pm_funds"][c6_to_j[c]] if c in c6_to_j else "" for c in tf27["c6"]]
    tf27["is_kpl_ft"] = [bool(aux27["is_kpl_ft"][c6_to_j[c]]) if c in c6_to_j else False for c in tf27["c6"]]

    # Filter buyable non-ST non-BJ liquid candidates on 2026-11-27
    base27 = tf27[
        (tf27["is_bj"] == 0)
        & (tf27["is_st"] == 0)
        & (tf27["is_zt_t0"] == 0)
        & (tf27["float_mv_yi"] >= 25.0)
        & (tf27["amt20_pre_yi"] >= 1.0)
        & (tf27["list_days_t0"] >= 60)
    ].copy()

    # Build Monday 2026-11-30 Top 5 per Archetype
    mon_rows = []
    def _add_mon(arch: str, sub: pd.DataFrame, score_s: pd.Series, top_n: int = 8):
        if sub.empty:
            return
        sub = sub.assign(_sc=score_s).sort_values("_sc", ascending=False).head(top_n)
        for rk, (_, r) in enumerate(sub.iterrows(), start=1):
            mon_rows.append({
                "archetype": arch,
                "rank": rk,
                "c6": r["c6"],
                "name": r["name"],
                "sw1": r["sw1"],
                "sw2": r["sw2"],
                "is_20cm": int(r["is_20cm"]),
                "close_1127": round(float(r["close"]), 2),
                "ret_1127_pct": round(float(r["ret_t0"]) * 100.0, 2),
                "dd60_pct": round(float(r["dd60_t0"]) * 100.0, 1),
                "mr40_past250_pct": round(float(r["mr40_past_250"]) * 100.0, 1),
                "vol_spike_t0": round(float(r["vol_spike_t0"]), 2),
                "float_mv_yi": round(float(r["float_mv_yi"]), 1),
                "pm_hold_26Q3": int(r["pm_hold"]),
                "pm_max4q": int(r["pm_max4q"]),
                "pm_nav_wt_pct": float(r["pm_nav_wt"]),
                "pm_funds": r["pm_funds"],
                "fund_cnt_all": int(r["fund_cnt"]) if pd.notna(r["fund_cnt"]) else 0,
                "rev_yoy_pct": round(float(r["rev_yoy"]), 1) if pd.notna(r["rev_yoy"]) else None,
                "preann_type": r["preann_type"],
            })

    # A: Top50PM Wronged
    s_A = base27[(base27["pm_max4q"] >= 2) & (base27["dd60_t0"] <= -0.12) & (base27["ret_t0"] >= 0.02)]
    _add_mon("A_Top50PM_Wronged", s_A, 0.45 * np.log1p(s_A["pm_max4q"]) + 0.25 * np.log1p(s_A["pm_nav_wt"]) + 0.50 * (-s_A["dd60_t0"]) + 0.40 * s_A["ret_t0"])

    # AB: Top50PM x PrevMom Wronged
    s_AB = base27[(base27["pm_max4q"] >= 1) & (base27["mr40_past_250"] >= 0.25) & (base27["dd60_t0"] <= -0.15) & (base27["ret_t0"] >= 0.025)]
    _add_mon("AB_Top50PM_x_PrevMom", s_AB, 0.35 * np.log1p(s_AB["pm_max4q"]) + 0.35 * np.minimum(s_AB["mr40_past_250"], 1.5) + 0.45 * (-s_AB["dd60_t0"]) + 0.40 * s_AB["ret_t0"])

    # B: PrevMom Wronged
    s_B = base27[(base27["mr40_past_250"] >= 0.35) & (base27["dd60_t0"] <= -0.18) & (base27["ret_t0"] >= 0.03) & (base27["vol_spike_t0"] >= 1.15)]
    _add_mon("B_PrevMom_Wronged", s_B, 0.45 * np.minimum(s_B["mr40_past_250"], 1.5) + 0.45 * (-s_B["dd60_t0"]) + 0.40 * s_B["ret_t0"] + 0.15 * np.minimum(s_B["vol_spike_t0"], 3.5))

    # C: PolicyLLM Named Leader (2026-11-27 active: broker/fintech + semi/ai + soe_div + new_energy)
    pr27 = pit.iloc[-1]
    nm_27 = np.zeros(len(base27), dtype=bool)
    if pr27.get("llm_ns_broker_fintech_5d", 0) > 0:
        nm_27 |= base27["sw2"].isin(["证券Ⅱ", "多元金融"]) | base27["is_kpl_ft"]
    if pr27.get("llm_ns_semi_ai_tech_5d", 0) > 0:
        nm_27 |= base27["sw1"].isin(["电子", "计算机", "通信"])
    if pr27.get("llm_ns_new_energy_bio_5d", 0) > 0:
        nm_27 |= base27["sw2"].isin(["电池", "光伏设备", "电网设备", "风电设备", "自动化设备", "化学制药", "生物制品", "医疗器械", "汽车零部件"])
    if not np.any(nm_27):
        nm_27 = base27["sw1"].isin(["电子", "计算机", "通信"]) | base27["sw2"].isin(["证券Ⅱ", "多元金融"])
    s_C = base27[nm_27 & (base27["ret_t0"] >= 0.03) & (base27["vol_spike_t0"] >= 1.10)]
    _add_mon("C_PolicyLLM_Named_Leader", s_C, 0.50 * s_C["ret_t0"] + 0.15 * np.minimum(s_C["vol_spike_t0"], 3.5) + 0.15 * np.log1p(s_C["amt20_pre_yi"]))

    # D: 20cm Oversold Rebound
    s_D = base27[(base27["is_20cm"] == 1) & (base27["dd60_t0"] <= -0.20) & (base27["ret_t0"] >= 0.05) & (base27["vol_spike_t0"] >= 1.20)]
    _add_mon("D_20cm_Oversold_Rebound", s_D, 0.45 * (-s_D["dd60_t0"]) + 0.50 * s_D["ret_t0"] + 0.15 * np.minimum(s_D["vol_spike_t0"], 3.5))

    # E: Broker / Fintech Flag
    s_E = base27[(base27["sw2"].isin(["证券Ⅱ", "多元金融"]) | (base27["sw2"].isin(["软件开发", "IT服务Ⅱ", "计算机设备", "互联网电商"]) & base27["is_kpl_ft"])) & (base27["ret_t0"] >= 0.02)]
    _add_mon("E_Broker_Fintech_Flag", s_E, 0.60 * s_E["ret_t0"] + 0.15 * np.minimum(s_E["vol_spike_t0"], 3.5) + 0.10 * s_E["is_20cm"])

    # F: LightChip + Positive Preann
    s_F = base27[((base27["list_days_t0"] <= 750) | ((base27["fund_cnt"] > 0) & (base27["fund_cnt"] <= 25))) & ((base27["pos_preann_90d"] == 1) | (base27["rev_yoy"] >= 15.0) | (base27["np_yoy"] >= 20.0)) & (base27["ret_t0"] >= 0.03)]
    _add_mon("F_LightChip_SubNew_Preann", s_F, 0.40 * s_F["ret_t0"] + 0.15 * np.minimum(s_F["vol_spike_t0"], 3.0) + 0.15 * (-s_F["dd60_t0"]) + 0.10 * np.clip(s_F["np_yoy"].fillna(0) / 100.0, 0, 2))

    df_mon = pd.DataFrame(mon_rows)
    df_mon.to_csv(OUT_DIR / "monday_20261130_watchlist.csv", index=False, encoding="utf-8-sig")

    # Save audit metadata json
    audit_meta = {
        "stock_trunc_proof": stock_trunc_proof,
        "regimes_episodes": {k: v for k, v in regimes_eps.items()},
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_DIR / "w1b_step2_audit_meta.json", "w", encoding="utf-8") as f:
        json.dump(audit_meta, f, ensure_ascii=False, indent=2)

    print(f"\n[W1B-Step2 DONE] PK rows={len(df_pk)} | Ledger rows={len(df_ledger)} | Mon20261130 rows={len(df_mon)} | RSS={rss_mb()} MB | {time.time()-t0:.1f}s", flush=True)
    # Print concise top PK summary for SweetGap + 1-slot/2-slot across key regimes
    sub_show = df_pk[(df_pk["gap_mode"] == "SweetGap") & (df_pk["horizon"].isin(["10d", "20d", "DynTrail"])) & (df_pk["slots"].isin([1, 2]))]
    for rnm in ("TR1_Research_Exact_100WR", "TR3_ResTri_Min5d_HardOrV3", "TR6_Broad_Golden_Union", "TR5_V3_Surge_Jump15", "TR7_Canonical_Major"):
        sr = sub_show[(sub_show["trigger_regime"] == rnm) & (sub_show["slots"] == 1) & (sub_show["horizon"] == "20d")].sort_values(["full_10y_wr_pct", "full_10y_comp_pct"], ascending=False)
        print(f"\n=== PK 1-Slot 20d SweetGap on {rnm} ===")
        print(sr[["archetype", "n_trades_10y", "full_10y_wr_pct", "full_10y_comp_pct", "full_10y_excess_pct", "full_10y_pl_ratio", "full_10y_mdd_pct", "ex_top2_10y_pct", "guard_16_20_wr_pct", "is_21_24_wr_pct", "oos_25_26_wr_pct", "yr_2024_pct", "yr_2025_pct", "yr_2026_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()

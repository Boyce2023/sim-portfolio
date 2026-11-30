#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w2b_factors_part3.py
Strictly PIT factor engine for W2B Domains 6 & 7 (125 factors total):
  - Domain 6 (60 factors, D6_HK_US_CrossMarket_Scissors, 10y_full):
    HK bellwether baskets (Tech/Semi/EV/Pharma/Fin/Broad, strictly hk_date < T + same-day 09:30 open gap,
    masked NaN if stale >7 days post 2026-09-08) & US bellwether baskets (AI-Semi/Cloud-SW/DC-Power/
    Energy/Materials/Pharma/Fin/Defense/ADR/EV, strictly us_date < T closed 04:00-05:00 CST before A-share)
    mapped causally to A-share SW1/SW2 industries for cross-market scissors & wrongkill recovery.
  - Domain 7 (65 factors, D7_PolicyTrigger_Gate_Combos):
    Golden Policy Triggers (`GT7`, `GT10`, `PolicyCluster F6_01`, `F7_20`, `S1_EOD_ge60`, `V3>=60`)
    combined with progressive & individual mine-removal shields: exclude `-U`, weak rev+deduct-NP,
    consecutive one-word/limit-up monsters, regulatory/unlock/reduction/goodwill mines, T0 >3x blow-off,
    and over-gap chasing.
Supports `--mode slice`, `--mode cache_selected`, and `--cutoff 2024-12-31`.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2b_common import (
    DATA_DIR,
    RESEARCH_DIR,
    TMP_SLICE_DIR,
    W1B_DIR,
    W1_DIR,
    W2B_DIR,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    map_pub_dt_to_idx,
    rolling_max,
    rolling_mean,
    rolling_median,
    rolling_sum,
    sqlite_ro,
    stream_pit_parquet,
    within_sw_rank_pct,
)

# Fixed static cross-market baskets (all tickers verified in hk_daily / us_price_db)
HK_BASKETS: dict[str, list[str]] = {
    "HK_TECH": ["00700.HK", "09988.HK", "03690.HK", "01810.HK", "09618.HK", "09888.HK", "09999.HK", "01024.HK"],
    "HK_SEMI": ["00981.HK", "01347.HK"],
    "HK_EV": ["01211.HK", "02015.HK", "09866.HK", "09868.HK"],
    "HK_PHARMA": ["02269.HK", "06160.HK", "01801.HK"],
    "HK_FIN": ["00388.HK", "02318.HK", "03968.HK", "01398.HK", "00939.HK"],
}
HK_BASKETS["HK_BROAD"] = sorted({t for lst in HK_BASKETS.values() for t in lst})

US_BASKETS: dict[str, list[str]] = {
    "US_AI_SEMI": ["NVDA", "AVGO", "TSM", "ASML", "AMD", "MU", "AMAT", "KLAC", "LRCX", "MRVL", "ANET", "COHR", "LITE", "FN", "SMCI"],
    "US_CLOUD_SW": ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "ORCL", "CRM", "PLTR", "CRWD", "PANW"],
    "US_DC_POWER": ["VRT", "ETN", "PWR", "GE", "CEG", "VST"],
    "US_ENERGY": ["XOM", "CVX", "COP", "SLB", "OXY", "EOG"],
    "US_MAT": ["FCX", "NEM", "AA", "ALB", "SQM"],
    "US_PHARMA": ["LLY", "NVO", "AMGN", "GILD", "REGN", "TMO", "DHR", "ISRG", "ABBV"],
    "US_FIN": ["JPM", "GS", "MS", "BLK", "SCHW", "BAC"],
    "US_IND_DEF": ["LMT", "RTX", "NOC", "BA", "CAT", "DE"],
    "US_ADR": ["BABA", "PDD", "JD", "BIDU", "NIO", "LI", "XPEV", "BILI", "TME"],
    "US_EV": ["TSLA", "ALB", "SQM"],
}
US_BASKETS["US_BROAD"] = sorted({t for k, lst in US_BASKETS.items() if k != "US_ADR" for t in lst})


def _build_ext_baskets(
    parquet_path: Path,
    baskets: dict[str, list[str]],
    dates_ev: np.ndarray,
    cutoff: str,
    include_open_gap: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Strictly PIT external market basket loader:
      - Reads only tickers in `baskets` and rows with `date <= cutoff`.
      - Computes 1d, 3d, 5d, 20d, 60d adj_close returns & 60d drawdown on external calendar.
      - Maps external trading day `d_ext` onto A-share `dates_ev` via `side='right'`, so every
        external close strictly satisfies `ext_date < T_A_share` (zero lookahead & exact truncation!).
      - Same-day open gap (`hk_open_T / prev_adj_close - 1`, 09:30 CST < 15:00 CST) optionally
        mapped via `side='left'` only where `ext_date == T_A_share`.
      - Enforces >7 calendar-day staleness guard (e.g., HK data ending 2026-09-08 becomes NaN post-Sept).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    all_tickers = sorted({t for lst in baskets.values() for t in lst})
    tset = set(all_tickers)
    cols = ["date", "ticker", "adj_close"] + (["open", "close"] if include_open_gap else [])
    pf = pq.ParquetFile(parquet_path)
    chunks = []
    for batch in pf.iter_batches(batch_size=300_000, columns=cols):
        bdf = batch.to_pandas()
        bdf = bdf[bdf["ticker"].isin(tset)]
        if not len(bdf):
            continue
        bdf["ds"] = bdf["date"].astype(str).str.slice(0, 10)
        bdf = bdf[bdf["ds"] <= cutoff]
        if len(bdf):
            chunks.append(bdf)
    del pf
    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=cols + ["ds"])
    del chunks
    pa.default_memory_pool().release_unused()
    df = df.sort_values(["ticker", "ds"]).drop_duplicates(["ticker", "ds"], keep="last").reset_index(drop=True)

    ext_dates = np.sort(df["ds"].unique()).astype("<U10")
    K_ext = len(ext_dates)
    M_t = len(all_tickers)
    d2i = {str(d): i for i, d in enumerate(ext_dates)}
    t2j = {t: j for j, t in enumerate(all_tickers)}

    px = np.full((K_ext, M_t), np.nan, dtype=np.float64)
    ri = df["ds"].map(d2i).to_numpy(np.int32)
    rj = df["ticker"].map(t2j).to_numpy(np.int32)
    px[ri, rj] = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(np.float64)

    open_gap = None
    if include_open_gap:
        op_adj = np.full((K_ext, M_t), np.nan, dtype=np.float64)
        op_v = pd.to_numeric(df["open"], errors="coerce").to_numpy(np.float64)
        cl_v = pd.to_numeric(df["close"], errors="coerce").to_numpy(np.float64)
        ac_v = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(np.float64)
        ratio = np.where((cl_v > 0) & np.isfinite(op_v) & np.isfinite(ac_v), op_v * (ac_v / cl_v), np.nan)
        op_adj[ri, rj] = ratio
        px_prev = np.vstack([np.full((1, M_t), np.nan), px[:-1]])
        # Fill forward prev valid close up to 5 external days
        px_prev_ff = pd.DataFrame(px_prev).ffill(limit=5).to_numpy(np.float64)
        open_gap = np.where((px_prev_ff > 0) & np.isfinite(op_adj), op_adj / px_prev_ff - 1.0, np.nan)
        open_gap = np.clip(open_gap, -0.4, 0.4)
    del df

    px_ff = pd.DataFrame(px).ffill(limit=5).to_numpy(np.float64)
    def _lag(arr: np.ndarray, k: int) -> np.ndarray:
        o = np.full_like(arr, np.nan)
        if k < arr.shape[0]:
            o[k:] = arr[:-k]
        return o

    ret_k = {}
    for w in (1, 3, 5, 20, 60):
        lg = _lag(px_ff, w)
        ret_k[w] = np.where((lg > 0) & np.isfinite(px), px_ff / lg - 1.0, np.nan)
    hi60 = pd.DataFrame(px_ff).rolling(60, min_periods=15).max().to_numpy(np.float64)
    dd60_ext = np.where((hi60 > 0) & np.isfinite(px_ff), px_ff / hi60 - 1.0, np.nan)

    # Align A-share date T -> index of latest external session strictly `< T`
    T_ev = len(dates_ev)
    ext_idx_lt = np.searchsorted(ext_dates, dates_ev, side="left") - 1
    ev_ts = pd.to_datetime(dates_ev).to_numpy("datetime64[D]").astype(np.int64)
    ext_ts = pd.to_datetime(ext_dates).to_numpy("datetime64[D]").astype(np.int64) if K_ext > 0 else np.array([], dtype=np.int64)
    valid_lt = np.zeros(T_ev, dtype=bool)
    if K_ext > 0:
        safe_idx = np.clip(ext_idx_lt, 0, K_ext - 1)
        age_days = ev_ts - ext_ts[safe_idx]
        valid_lt = (ext_idx_lt >= 0) & (age_days <= 7)

    # Same-day exact match for 09:30 open gap
    if include_open_gap and K_ext > 0:
        pos_eq = np.searchsorted(ext_dates, dates_ev, side="left")
        in_rng = pos_eq < K_ext
        safe_eq = np.clip(pos_eq, 0, K_ext - 1)
        exact_eq = in_rng & (ext_dates[safe_eq] == dates_ev)
    else:
        safe_eq = np.zeros(T_ev, dtype=np.int32)
        exact_eq = np.zeros(T_ev, dtype=bool)

    out: dict[str, dict[str, np.ndarray]] = {}
    for bname, tlist in baskets.items():
        cols_j = np.array([t2j[t] for t in tlist if t in t2j], dtype=np.int32)
        bd = {}
        for w in (1, 3, 5, 20, 60):
            sub_m = ret_k[w][:, cols_j]
            b_series = np.nanmean(sub_m, axis=1)
            mapped = np.where(valid_lt, b_series[np.clip(ext_idx_lt, 0, max(K_ext - 1, 0))], np.nan).astype(np.float32)
            bd[f"r{w}"] = mapped
        sub_dd = dd60_ext[:, cols_j]
        dd_s = np.nanmean(sub_dd, axis=1)
        bd["dd60"] = np.where(valid_lt, dd_s[np.clip(ext_idx_lt, 0, max(K_ext - 1, 0))], np.nan).astype(np.float32)
        if include_open_gap and open_gap is not None:
            og_s = np.nanmean(open_gap[:, cols_j], axis=1)
            bd["open_gap"] = np.where(exact_eq, og_s[safe_eq], 0.0).astype(np.float32)
            bd["open_gap"] = np.where(valid_lt, bd["open_gap"], np.nan).astype(np.float32)
        out[bname] = bd
    return out


def _map_baskets_to_stocks(
    sw1_e: np.ndarray,
    sw2_e: np.ndarray,
    vocab: dict,
    hk_d: dict[str, dict[str, np.ndarray]],
    us_d: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Map each A-share stock's causal SW1/SW2 onto primary US and HK benchmark baskets."""
    T_ev, N = sw1_e.shape
    sw1_n, sw2_n = vocab["sw1"], vocab["sw2"]
    sw1_to_id = {nm: i for i, nm in enumerate(sw1_n)}
    sw2_to_id = {nm: i for i, nm in enumerate(sw2_n)}

    us_names = list(US_BASKETS.keys())
    hk_names = list(HK_BASKETS.keys())
    us_to_k = {b: i for i, b in enumerate(us_names)}
    hk_to_k = {b: i for i, b in enumerate(hk_names)}

    # Default US basket per SW1, overridden per SW2
    sw1_us = {
        "电子": "US_AI_SEMI", "通信": "US_AI_SEMI", "计算机": "US_CLOUD_SW", "传媒": "US_CLOUD_SW",
        "电力设备": "US_DC_POWER", "机械设备": "US_IND_DEF", "国防军工": "US_IND_DEF",
        "汽车": "US_EV", "医药生物": "US_PHARMA", "石油石化": "US_ENERGY", "煤炭": "US_ENERGY",
        "有色金属": "US_MAT", "基础化工": "US_MAT", "银行": "US_FIN", "非银金融": "US_FIN",
        "食品饮料": "US_ADR", "商贸零售": "US_ADR", "社会服务": "US_ADR", "家用电器": "US_BROAD",
    }
    sw2_us = {
        "消费电子": "US_CLOUD_SW", "游戏Ⅱ": "US_CLOUD_SW", "广告营销": "US_CLOUD_SW",
        "计算机设备": "US_AI_SEMI", "能源金属": "US_EV", "电池": "US_EV",
        "通用设备": "US_DC_POWER", "专用设备": "US_AI_SEMI",
    }
    sw1_hk = {
        "计算机": "HK_TECH", "通信": "HK_TECH", "传媒": "HK_TECH", "商贸零售": "HK_TECH",
        "电子": "HK_SEMI", "汽车": "HK_EV", "电力设备": "HK_EV",
        "医药生物": "HK_PHARMA", "非银金融": "HK_FIN", "银行": "HK_FIN",
    }
    sw2_hk = {
        "消费电子": "HK_TECH", "光学光电子": "HK_TECH",
    }

    us_idx_sw1 = np.array([us_to_k[sw1_us.get(nm, "US_BROAD")] for nm in sw1_n], dtype=np.int16)
    us_idx_sw2 = np.array([us_to_k[sw2_us[nm]] if nm in sw2_us else -1 for nm in sw2_n], dtype=np.int16)
    hk_idx_sw1 = np.array([hk_to_k[sw1_hk.get(nm, "HK_BROAD")] for nm in sw1_n], dtype=np.int16)
    hk_idx_sw2 = np.array([hk_to_k[sw2_hk[nm]] if nm in sw2_hk else -1 for nm in sw2_n], dtype=np.int16)

    s1_c = np.clip(sw1_e, 0, len(sw1_n) - 1)
    s2_c = np.clip(sw2_e, 0, len(sw2_n) - 1)
    rows_t = np.arange(T_ev, dtype=np.int16)[:, None]
    u_pick = np.where(us_idx_sw2[s2_c] >= 0, us_idx_sw2[s2_c], us_idx_sw1[s1_c]).astype(np.int16)
    h_pick = np.where(hk_idx_sw2[s2_c] >= 0, hk_idx_sw2[s2_c], hk_idx_sw1[s1_c]).astype(np.int16)
    del s1_c, s2_c

    def get_us(met: str) -> np.ndarray:
        tbl = np.column_stack([us_d[bn][met] for bn in us_names]).astype(np.float32)
        return tbl[rows_t, u_pick]

    def get_hk(met: str) -> np.ndarray:
        tbl = np.column_stack([hk_d[bn][met] for bn in hk_names]).astype(np.float32)
        return tbl[rows_t, h_pick]

    return get_us, get_hk


def _compute_causal_sw2_ew_ret(ret_e: np.ndarray, sw2_e: np.ndarray, trad_e: np.ndarray, n_sw2: int) -> np.ndarray:
    """Strictly causal daily equal-weight SW2 return cumulative horizon."""
    T_ev, N = ret_e.shape
    sw2_ret = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    rows_t = np.arange(T_ev)[:, None]
    for t in range(T_ev):
        ok = trad_e[t] & np.isfinite(ret_e[t]) & (sw2_e[t] >= 0) & (sw2_e[t] < n_sw2)
        if not ok.any():
            continue
        g = sw2_e[t, ok].astype(np.int32)
        v = ret_e[t, ok].astype(np.float64)
        sums = np.bincount(g, weights=v, minlength=n_sw2)
        cnts = np.bincount(g, minlength=n_sw2)
        valid = cnts >= 1
        sw2_ret[t, valid] = (sums[valid] / cnts[valid]).astype(np.float32)
    sw2_c = np.clip(sw2_e, 0, n_sw2 - 1)
    return sw2_ret[rows_t, sw2_c]


def _scan_pit_u_names_and_mines(ctx: dict, ds: DiskArrayStore) -> None:
    """
    Build strictly PIT `-U` star flag from `SECURITY_NAME_ABBR` + `DEDUCT_BASIC_EPS`,
    and strictly PIT CNINFO unlock/reduction/regulatory mine counts (2021+) straight into `ds`.
    """
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]

    def _u_extra(df_in: pd.DataFrame) -> pd.DataFrame:
        df_in = df_in.copy()
        df_in["u_flag"] = df_in["SECURITY_NAME_ABBR"].astype(str).str.contains(r"-U|-UW|-WD|-W", regex=True, na=False).astype(np.float32)
        return df_in

    fn1 = stream_pit_parquet(
        ctx, DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE",
        ["u_flag", "DEDUCT_BASIC_EPS", "WEIGHTAVG_ROE"], max_stale=240,
        extra_fn=_u_extra, raw_cols=["SECURITY_NAME_ABBR", "DEDUCT_BASIC_EPS", "WEIGHTAVG_ROE"],
    )
    for _k in ("u_flag", "DEDUCT_BASIC_EPS", "WEIGHTAVG_ROE"):
        ds.put(f"fn_{_k}", fn1.pop(_k))
    del fn1; gc.collect()

    fn2 = stream_pit_parquet(
        ctx, DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE",
        ["YSTZ", "SJLTZ"], max_stale=240,
    )
    for _k in ("YSTZ", "SJLTZ"):
        ds.put(f"fn_{_k}", fn2.pop(_k))
    del fn2; gc.collect()

    rx_unlock = re.compile(r"(限售|解禁|上市流通)")
    rx_tox = re.compile(r"(减持|问询|关注函|监管|警示|立案|处罚|违规|冻结|违约|风险提示)")
    ntc_unlock = np.zeros((T_ev, N), dtype=np.float32)
    ntc_tox = np.zeros((T_ev, N), dtype=np.float32)

    conn_n = sqlite_ro(DATA_DIR / "cninfo_notices_5y_pit.db")
    cur_n = conn_n.execute(
        "SELECT sec_code, ann_type, pub_datetime_cst, title FROM notices WHERE substr(pub_datetime_cst,1,10) <= ?",
        (cutoff,),
    )
    nb = cur_n.fetchmany(40000)
    while nb:
        pdts = np.array([r[2] or "" for r in nb], dtype=object)
        eod = map_pub_dt_to_idx(pdts, dates_ev, "15:00:00")
        for i, (c6, atype, _pdt, title) in enumerate(nb):
            ei = int(eod[i])
            if ei >= T_ev:
                continue
            cj = c6_j.get(str(c6).zfill(6))
            if cj is None:
                continue
            ti = str(title or "")
            at = str(atype or "")
            if rx_unlock.search(ti):
                ntc_unlock[ei, cj] += 1.0
            if rx_tox.search(ti) or "减持" in at:
                ntc_tox[ei, cj] += 1.0
        nb = cur_n.fetchmany(40000)
    conn_n.close()

    i21_ev = int(np.searchsorted(dates_ev, "2021-01-25"))
    unlock_60 = rolling_sum(ntc_unlock, 60, min_p=1)
    unlock_60[:i21_ev] = np.nan
    ds.put("unlock_60", unlock_60)
    del ntc_unlock, unlock_60; gc.collect()

    rtx = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet")
    rtx = rtx[rtx["pub_datetime_cst"].astype(str).str.slice(0, 10) <= cutoff].copy()
    rtx_eod = map_pub_dt_to_idx(rtx["pub_datetime_cst"].to_numpy(object), dates_ev, "15:00:00")
    reg_tox = np.zeros((T_ev, N), dtype=np.float32)
    for i, c6 in enumerate(rtx["sec_code"].astype(str)):
        ei = int(rtx_eod[i])
        cj = c6_j.get(c6.zfill(6))
        if ei < T_ev and cj is not None:
            reg_tox[ei, cj] += 1.0
    del rtx, rtx_eod

    tox_180 = rolling_sum(reg_tox, 180, min_p=1) + rolling_sum(ntc_tox, 30, min_p=1)
    tox_180[:i21_ev] = np.nan
    ds.put("tox_180", tox_180)
    del ntc_tox, reg_tox, tox_180
    gc.collect()


def generate_domain6_7(ctx: dict, collector: FactorCollector) -> None:
    """Build Domain 6 (60 cross-market), Domain 7 (65 gates), D4B (15 broker), D4C (15 ind_reports+concept_biz)."""
    t0 = time.time()
    cutoff = ctx["cutoff"]
    dates_all, dates_ev = ctx["dates_all"], ctx["dates_ev"]
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]

    ds = DiskArrayStore(base_dir=W2B_DIR, max_ram_items=2)
    try:
        fl = compute_trad_and_flags(ctx)
        trad_e = fl["trad_e"]
        ds.put("is_st_e", fl["is_st_e"])
        is_20_e = fl["is_20_e"].astype(np.float32)
        is_kcb = fl["is_kcb"]
        ac_ff = fl["ac_ff"]
        ht = fl["ht_all"]
        is_zt_all = fl["is_zt_all"]
        is_yz_e = fl["is_yz_e"]
        del fl
        gc.collect()

        ac_e = ac_ff[i16:]
        ds.put("prev_c_e", lag_mat(ac_ff, 1)[i16:])
        hi60 = rolling_max(ac_ff, 60, min_p=15)[i16:]
        dd60_e = (ac_e / np.maximum(hi60, 1e-6) - 1.0).astype(np.float32)
        ds.put("dd60_e", dd60_e)
        ds.put("rk_dd60", cs_rank_pct(-dd60_e, trad_e))
        del hi60, dd60_e
        hi120 = rolling_max(ac_ff, 120, min_p=30)[i16:]
        dd120_e = (ac_e / np.maximum(hi120, 1e-6) - 1.0).astype(np.float32)
        ds.put("rk_dd120", cs_rank_pct(-dd120_e, trad_e))
        del hi120, dd120_e

        lag40 = lag_mat(ac_ff, 40)
        r40_tmp = np.where(lag40 > 0, ac_ff / np.maximum(lag40, 1e-6) - 1.0, np.nan).astype(np.float32)
        del lag40
        ds.put("rk_mr40", cs_rank_pct(rolling_max(lag_mat(r40_tmp, 15), 235, min_p=30)[i16:], trad_e))
        del r40_tmp

        lag60 = lag_mat(ac_ff, 60)[i16:]
        ds.put("r60_e", np.where(lag60 > 0, ac_e / np.maximum(lag60, 1e-6) - 1.0, np.nan).astype(np.float32))
        del lag60, ac_ff, ac_e

        ds.put("zt_10d", rolling_sum(is_zt_all.astype(np.float32), 10, min_p=1)[i16:])
        ds.put("yz_5d", rolling_sum(is_yz_e.astype(np.float32), 5, min_p=1))
        ds.put("yz_20d", rolling_sum(is_yz_e.astype(np.float32), 20, min_p=1))
        del is_zt_all, is_yz_e

        amt = load_raw_slice(ctx, "amount")
        amt_e = amt[i16:]
        amt_tr = np.where(ht & (amt > 0), amt, np.nan).astype(np.float32)
        del amt, ht
        amt_med20_pre = lag_mat(rolling_median(amt_tr, 20, min_p=10), 1)[i16:]
        del amt_tr
        amt_spk_e = (amt_e / np.maximum(amt_med20_pre, 1e5)).astype(np.float32)
        ds.put("rk_spk", cs_rank_pct(amt_spk_e, trad_e))
        ds.put("amt_spk_e", amt_spk_e)
        del amt_e, amt_med20_pre, amt_spk_e

        r1_e = load_raw_slice(ctx, "ret_1d", eval_only=True)
        ds.put("rk_r1", cs_rank_pct(r1_e, trad_e))
        ds.put("r5_e", load_raw_slice(ctx, "ret_5d", eval_only=True))
        ds.put("r20_e", load_raw_slice(ctx, "ret_20d", eval_only=True))
        ao_e = load_raw_slice(ctx, "adj_open", eval_only=True)
        ah_e = load_raw_slice(ctx, "adj_high", eval_only=True)
        prev_c_e = ds["prev_c_e"]
        ds.put("gap_t0", (ao_e / np.maximum(prev_c_e, 1e-6) - 1.0).astype(np.float32))
        ds.put("upper_sh", ((ah_e - np.maximum(ao_e, prev_c_e * (1.0 + np.nan_to_num(r1_e, nan=0.0)))) / np.maximum(prev_c_e, 1e-6)).astype(np.float32))
        del ao_e, ah_e, prev_c_e; ds.pop("prev_c_e", None)

        ds.put("tmv_e", load_raw_slice(ctx, "total_mv_yi", eval_only=True))
        sw1_e, sw2_e, _, vocab = build_sw123_pit(ctx)
        ds.put("rk_in_sw2", within_sw_rank_pct(r1_e, sw2_e, trad_e, vocab["unk2"], min_peers=3))
        del r1_e
        ds._lru.clear(); gc.collect()

        # Stream fundamentals, 3-stmt in <=4-col chunks, preannounce, holdings, and -U/notices straight into ds
        _scan_pit_u_names_and_mines(ctx, ds)
        ds.put("rk_roe", cs_rank_pct(ds["fn_WEIGHTAVG_ROE"], trad_e))
        ds.pop("fn_WEIGHTAVG_ROE", None)

        st_d1 = stream_pit_parquet(ctx, DATA_DIR / "a_three_statements_pit_2015_2026.parquet", "code", "NOTICE_DATE", ["GOODWILL", "TOTAL_PARENT_EQUITY", "TOTAL_ASSETS", "TOTAL_LIABILITIES"], max_stale=240)
        gw_ratio = np.nan_to_num(st_d1["GOODWILL"] / np.maximum(st_d1["TOTAL_PARENT_EQUITY"], 1.0), nan=0.0)
        lev_ratio = np.nan_to_num(st_d1["TOTAL_LIABILITIES"] / np.maximum(st_d1["TOTAL_ASSETS"], 1.0), nan=0.5)
        ds.put("clean_no_gw_lev", (~ds["is_st_e"]) & (gw_ratio <= 0.25) & (lev_ratio <= 0.85))
        del st_d1, gw_ratio, lev_ratio; ds.pop("is_st_e", None); gc.collect()

        st_d2a = stream_pit_parquet(ctx, DATA_DIR / "a_three_statements_pit_2015_2026.parquet", "code", "NOTICE_DATE", ["rd_to_rev", "contract_liab_yoy"], max_stale=240)
        ds.put("rk_rd", cs_rank_pct(st_d2a["rd_to_rev"], trad_e))
        ds.put("rk_cl", cs_rank_pct(st_d2a["contract_liab_yoy"], trad_e))
        del st_d2a; gc.collect()

        st_d2b = stream_pit_parquet(ctx, DATA_DIR / "a_three_statements_pit_2015_2026.parquet", "code", "NOTICE_DATE", ["DEDUCT_PARENT_NETPROFIT", "PARENT_NETPROFIT", "rev_yoy"], max_stale=240)
        for _k in ("DEDUCT_PARENT_NETPROFIT", "PARENT_NETPROFIT", "rev_yoy"):
            ds.put(f"st_{_k}", st_d2b.pop(_k))
        del st_d2b; gc.collect()

        def _pa_extra(df_in: pd.DataFrame) -> pd.DataFrame:
            df_in = df_in.copy()
            df_in["pa_sign"] = np.where(df_in["PREDICT_TYPE"].isin(["预增", "略增", "扭亏", "续盈"]), 1.0, np.where(df_in["PREDICT_TYPE"].isin(["预减", "首亏", "续亏", "略减"]), -1.0, 0.0))
            return df_in
        pa_d = stream_pit_parquet(ctx, DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", ["pa_sign"], max_stale=90, extra_fn=_pa_extra, raw_cols=["PREDICT_TYPE"])
        ds.put("pa_sign", pa_d.pop("pa_sign")); del pa_d; gc.collect()

        fh_d = stream_pit_parquet(ctx, DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "code", "pit_avail_date", ["fund_cnt"], max_stale=220)
        ds.put("rk_fund", cs_rank_pct(np.log1p(np.nan_to_num(fh_d["fund_cnt"], nan=0.0)), trad_e))
        del fh_d; gc.collect()

        ds.put("prev_ldr", (np.float32(0.35) * ds["rk_mr40"] + np.float32(0.30) * ds["rk_dd120"] + np.float32(0.20) * ds["rk_fund"] + np.float32(0.15) * np.nan_to_num(ds["rk_roe"], nan=0.5)).astype(np.float32))
        ds._lru.clear()

        rev_y = np.where(np.isfinite(ds["st_rev_yoy"]), ds["st_rev_yoy"], ds["fn_YSTZ"])
        ds.pop("st_rev_yoy", None); ds.pop("fn_YSTZ", None)
        np_y = ds["fn_SJLTZ"]; ds.pop("fn_SJLTZ", None)
        ded_np = np.where(np.isfinite(ds["st_DEDUCT_PARENT_NETPROFIT"]), ds["st_DEDUCT_PARENT_NETPROFIT"], ds["st_PARENT_NETPROFIT"])
        ds.pop("st_DEDUCT_PARENT_NETPROFIT", None)

        ds.put("clean_no_u", ~((ds["fn_u_flag"] > 0.5) | (is_kcb[None, :] & np.isfinite(ds["fn_DEDUCT_BASIC_EPS"]) & (ds["fn_DEDUCT_BASIC_EPS"] < 0.0) & (np.nan_to_num(ds["st_PARENT_NETPROFIT"], nan=0.0) < 0.0))))
        ds.pop("fn_u_flag", None); ds.pop("fn_DEDUCT_BASIC_EPS", None); ds.pop("st_PARENT_NETPROFIT", None)

        weak_rev = np.isfinite(rev_y) & (rev_y < 0.0)
        weak_ded = (np.isfinite(ded_np) & (ded_np <= 0.0)) | (np.isfinite(np_y) & (np_y < 0.0))
        pa_s = np.nan_to_num(ds["pa_sign"], nan=0.0); ds.pop("pa_sign", None)
        ds.put("clean_no_weak_rd", (~(weak_rev & weak_ded)) & (pa_s >= 0.0))
        ds.put("strict_rev10_ded5", (np.nan_to_num(rev_y, nan=0.0) >= 10.0) & (np.nan_to_num(np_y, nan=0.0) >= 5.0) & (np.nan_to_num(ded_np, nan=0.0) > 0.0) & (pa_s >= 0.0))
        ds.put("strict_pos_rev_ded", (np.nan_to_num(rev_y, nan=0.0) >= 0.0) & (np.nan_to_num(ded_np, nan=0.0) > 0.0))
        del rev_y, np_y, ded_np, weak_rev, weak_ded, pa_s

        ds.put("clean_no_monster", (ds["yz_5d"] < 2.0) & (ds["yz_20d"] < 3.0) & (ds["zt_10d"] < 4.0))
        ds.pop("yz_5d", None); ds.pop("yz_20d", None); ds.pop("zt_10d", None)
        ds.put("clean_no_regtox", ds["tox_180"] == 0.0); ds.pop("tox_180", None)
        ds.put("clean_no_unlock", ds["unlock_60"] == 0.0); ds.pop("unlock_60", None)

        amt_spk_e = ds["amt_spk_e"]; ds.pop("amt_spk_e", None)
        ds.put("clean_no_blow3x", np.isfinite(amt_spk_e) & (amt_spk_e < 3.0))
        ds.put("clean_no_blow25", np.isfinite(amt_spk_e) & (amt_spk_e < 2.5) & (ds["upper_sh"] < 0.04))
        ds.pop("upper_sh", None)
        ds.put("clean_sweet_vol", np.isfinite(amt_spk_e) & (amt_spk_e >= 1.10) & (amt_spk_e < 3.0))
        ds.put("clean_amt_ge1", np.isfinite(amt_spk_e) & (amt_spk_e >= 1.0))
        del amt_spk_e

        ds.put("clean_no_overgap", np.isfinite(ds["gap_t0"]) & (ds["gap_t0"] < 0.035)); ds.pop("gap_t0", None)
        ds.put("clean_oversold_exmicro", (ds["dd60_e"] <= -0.05) & (ds["tmv_e"] >= 25.0)); ds.pop("tmv_e", None)
        ds._lru.clear(); gc.collect()
        check_mem("w2b_part3_after_base")

        ds.put("sw2_ew_r5", _compute_causal_sw2_ew_ret(ds["r5_e"], sw2_e, trad_e, len(vocab["sw2"])))
        ds.put("sw2_ew_r20", _compute_causal_sw2_ew_ret(ds["r20_e"], sw2_e, trad_e, len(vocab["sw2"])))
        ds.put("sw2_ew_r60", _compute_causal_sw2_ew_ret(ds["r60_e"], sw2_e, trad_e, len(vocab["sw2"])))
        ds._lru.clear()

        # =========================================================================
        # DOMAIN 6: HK Tech & US Cross-Market Mapping & Scissors (60 factors, 10y_full)
        # =========================================================================
        hk_d = _build_ext_baskets(DATA_DIR / "cn_hk_price_db/hk_daily.parquet", HK_BASKETS, dates_ev, cutoff, include_open_gap=True)
        us_d = _build_ext_baskets(DATA_DIR / "us_price_db/all_daily.parquet", US_BASKETS, dates_ev, cutoff, include_open_gap=False)
        get_us, get_hk = _map_baskets_to_stocks(sw1_e, sw2_e, vocab, hk_d, us_d)

        def _m(arr: np.ndarray) -> np.ndarray:
            return np.where(trad_e, arr, np.nan).astype(np.float32)
        add6 = lambda nm, mat, desc, gr="continuous": collector.add(nm, "D6_HK_US_CrossMarket_Scissors", _m(mat), desc, gr, "10y_full")

        add6("d6_us_map_ret_1d", get_us("r1"), "Mapped US sector 1d return (us_date < T)")
        add6("d6_us_map_ret_3d", get_us("r3"), "Mapped US sector 3d return")

        us_r5 = get_us("r5")
        add6("d6_us_map_ret_5d", us_r5, "Mapped US sector 5d return")
        add6("d6_scis_us_minus_sw2_5d", us_r5 - ds["sw2_ew_r5"], "US sector 5d minus A-share SW2 5d scissors")
        add6("d6_scis_us_minus_stk_5d", us_r5 - ds["r5_e"], "US sector 5d minus stock 5d scissors")
        ds.put("us_r5", us_r5); del us_r5

        us_r20 = get_us("r20")
        add6("d6_us_map_ret_20d", us_r20, "Mapped US sector 20d return")
        add6("d6_scis_us_minus_sw2_20d", us_r20 - ds["sw2_ew_r20"], "US sector 20d minus A-share SW2 20d scissors")
        sc_us_stk20 = us_r20 - ds["r20_e"]
        add6("d6_scis_us_minus_stk_20d", sc_us_stk20, "US sector 20d minus stock 20d scissors")
        add6("d6_scis_us_stk_20d_x_spk", cs_rank_pct(sc_us_stk20, trad_e) * ds["rk_spk"], "US-stock 20d scissors x T0 vol spike")
        del sc_us_stk20
        ds.put("rk_us20", cs_rank_pct(us_r20, trad_e))
        ds.put("us_r20", us_r20); del us_r20

        us_r60 = get_us("r60")
        add6("d6_us_map_ret_60d", us_r60, "Mapped US sector 60d return")
        sc_us_sw60 = us_r60 - ds["sw2_ew_r60"]
        add6("d6_scis_us_minus_sw2_60d", sc_us_sw60, "US sector 60d minus A-share SW2 60d scissors")
        rk_sc_us_sw60 = cs_rank_pct(sc_us_sw60, trad_e)
        del sc_us_sw60
        add6("d6_scis_us_sw2_60d_x_prevldr", rk_sc_us_sw60 * ds["prev_ldr"], "US-SW2 60d scissors x prev_leader")
        add6("d6_ext_scissors_x_in_sw2", rk_sc_us_sw60 * ds["rk_in_sw2"], "US-SW2 60d scissors x intra-SW2 leader")
        ds.put("rk_sc_us_sw60", rk_sc_us_sw60); del rk_sc_us_sw60

        sc_us_stk60 = us_r60 - ds["r60_e"]
        add6("d6_scis_us_minus_stk_60d", sc_us_stk60, "US sector 60d minus stock 60d scissors")
        add6("d6_scis_us_stk_60d_x_roe", cs_rank_pct(sc_us_stk60, trad_e) * ds["rk_roe"], "US-stock 60d scissors x ROE quality")
        del sc_us_stk60

        add6("d6_us_map_accel_5v60", ds["us_r5"] - us_r60 / np.float32(12.0), "US mapped sector 5d vs 60d acceleration")
        ds.pop("us_r5", None)
        add6("d6_us_ai_sync_x_prevldr", cs_rank_pct(np.float32(0.5) * ds["us_r20"] + np.float32(0.5) * us_r60, trad_e) * ds["prev_ldr"], "US synced 20d+60d boom x prev_leader")
        ds.put("rk_us60", cs_rank_pct(us_r60, trad_e))
        del us_r60

        us_dd60 = get_us("dd60")
        add6("d6_us_map_resilience_dd60", np.float32(1.0) + us_dd60, "Mapped US sector 60d resilience (1 + dd60)")
        add6("d6_ext_dd60_vs_a_dd60_gap", us_dd60 - ds["dd60_e"], "External sector near-highs minus A-share stock dd60")
        add6("d6_ext_resilient_x_wrongkill120", cs_rank_pct(us_dd60, trad_e) * ds["rk_dd60"] * ds["rk_fund"], "US resilient near-highs x A-share deep dd60 x fund")
        del us_dd60

        add6("d6_hk_map_ret_1d", get_hk("r1"), "Mapped HK sector 1d return (hk_date < T)")
        hk_r3 = get_hk("r3")
        add6("d6_hk_map_ret_3d", hk_r3, "Mapped HK sector 3d return")
        ds.put("hk_r3", hk_r3); del hk_r3

        hk_r5 = get_hk("r5")
        add6("d6_hk_map_ret_5d", hk_r5, "Mapped HK sector 5d return")
        add6("d6_scis_hk_minus_sw2_5d", hk_r5 - ds["sw2_ew_r5"], "HK sector 5d minus A-share SW2 5d scissors")
        del hk_r5

        hk_r20 = get_hk("r20")
        add6("d6_hk_map_ret_20d", hk_r20, "Mapped HK sector 20d return")
        add6("d6_scis_hk_minus_sw2_20d", hk_r20 - ds["sw2_ew_r20"], "HK sector 20d minus A-share SW2 20d scissors")
        add6("d6_scis_hk_minus_stk_20d", hk_r20 - ds["r20_e"], "HK sector 20d minus stock 20d scissors")
        hk_acc = ds["hk_r3"] - hk_r20 / np.float32(6.0)
        ds.pop("hk_r3", None)
        add6("d6_hk_map_accel_3v20", hk_acc, "HK mapped sector 3d vs 20d inflection")
        add6("d6_hk_tech_turn_x_dd60", cs_rank_pct(hk_acc, trad_e) * ds["rk_dd60"] * (np.float32(0.4) + np.float32(0.6) * is_20_e), "HK Tech short-term turnaround x 20cm dd60")
        del hk_acc

        us_hk_g20 = ds["us_r20"] - hk_r20
        ds.pop("us_r20", None)
        add6("d6_us_minus_hk_gap20", us_hk_g20, "US 20d minus HK 20d offshore China liquidity discount")
        add6("d6_us_minus_hk_gap20_x_growth", cs_rank_pct(us_hk_g20, trad_e) * (np.float32(0.4) + np.float32(0.6) * is_20_e) * ds["prev_ldr"], "US-HK 20d gap x 20cm prev_leader")
        del us_hk_g20
        ds.put("rk_hk20", cs_rank_pct(hk_r20, trad_e))
        del hk_r20

        hk_r60 = get_hk("r60")
        add6("d6_hk_map_ret_60d", hk_r60, "Mapped HK sector 60d return")
        add6("d6_scis_hk_minus_sw2_60d", hk_r60 - ds["sw2_ew_r60"], "HK sector 60d minus A-share SW2 60d scissors")
        ds.put("rk_hk60", cs_rank_pct(hk_r60, trad_e))
        del hk_r60

        hk_og = get_hk("open_gap")
        add6("d6_hk_map_open_gap_T", hk_og, "Mapped HK same-day 09:30 open gap")
        add6("d6_hk_open_gap_x_20cm", hk_og * (np.float32(0.4) + np.float32(0.6) * is_20_e) * ds["rk_spk"], "HK same-day 09:30 gap x 20cm vol spike")
        del hk_og

        add6("d6_us_boom60_x_stk_dd60", ds["rk_us60"] * ds["rk_dd60"], "US 60d boom x A-share stock dd60 wrongkill")
        add6("d6_us_boom20_x_stk_dd60", ds["rk_us20"] * ds["rk_dd60"], "US 20d boom x A-share stock dd60 wrongkill")
        add6("d6_us_boom60_x_prevldr", ds["rk_us60"] * ds["prev_ldr"], "US 60d boom x A-share prev_leader")
        add6("d6_us_boom60_x_roe_dd60", ds["rk_us60"] * ds["rk_roe"] * ds["rk_dd60"], "US 60d boom x ROE x dd60")
        add6("d6_us_boom20_x_fund_dd60", ds["rk_us20"] * ds["rk_fund"] * ds["rk_dd60"], "US 20d boom x mutual fund x dd60")
        add6("d6_hk_boom20_x_stk_dd60", ds["rk_hk20"] * ds["rk_dd60"], "HK 20d boom x A-share stock dd60")
        add6("d6_hk_boom60_x_prevldr", ds["rk_hk60"] * ds["prev_ldr"], "HK 60d boom x A-share prev_leader")
        add6("d6_ext_dual_boom60_x_wrongkill", (np.float32(0.6) * ds["rk_us60"] + np.float32(0.4) * ds["rk_hk60"]) * ds["rk_dd60"] * (np.float32(0.5) + np.float32(0.5) * ds["rk_roe"]), "Dual US+HK 60d boom x A-share wrongkill quality")
        add6("d6_ext_boom_x_cl_yoy", ds["rk_us60"] * np.nan_to_num(ds["rk_cl"], nan=0.5), "US 60d boom x A-share contract liabilities YoY")
        add6("d6_ext_boom_x_rd", ds["rk_us60"] * np.nan_to_num(ds["rk_rd"], nan=0.5), "US 60d boom x A-share R&D intensity")
        add6("d6_ext_boom_x_20cm_spk", ds["rk_us60"] * (np.float32(0.4) + np.float32(0.6) * is_20_e) * ds["rk_spk"], "US 60d boom x 20cm T0 vol spike")
        add6("d6_d6_cross_market_composite", np.float32(0.35) * ds["rk_us60"] * ds["rk_dd60"] + np.float32(0.35) * ds["rk_sc_us_sw60"] * ds["prev_ldr"] + np.float32(0.30) * ds["rk_hk20"] * ds["rk_roe"], "Domain 6 composite cross-market scissors & wrongkill")

        sw1_n, sw2_n = vocab["sw1"], vocab["sw2"]
        def _m_sw1(s: set[str]) -> np.ndarray:
            return np.array([nm in s for nm in sw1_n], dtype=bool)[np.clip(sw1_e, 0, len(sw1_n) - 1)]
        def _m_sw2(s: set[str]) -> np.ndarray:
            return np.array([nm in s for nm in sw2_n], dtype=bool)[np.clip(sw2_e, 0, len(sw2_n) - 1)]

        pb_c = pd.read_parquet(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet", columns=["date", "csi300_cc_ret"])
        pb_c = pb_c[pb_c["date"] <= cutoff].copy()
        pb_ev_c = pd.DataFrame({"date": dates_ev}).merge(pb_c, on="date", how="left")
        c3_r3 = pb_ev_c["csi300_cc_ret"].rolling(3, min_periods=1).sum().fillna(0.0).to_numpy(np.float32)
        del pb_c, pb_ev_c

        add6("d6_hk_tech_3d_lead_x_20cm", hk_d["HK_TECH"]["r3"][:, None] * (np.float32(0.4) + np.float32(0.6) * is_20_e) * ds["rk_dd60"], "HK Tech 3d lead x 20cm oversold")
        add6("d6_hk_tech_5d_x_tmt_prevldr", (np.float32(0.5) + hk_d["HK_TECH"]["r5"][:, None] * np.float32(5.0)) * np.where(_m_sw1({"电子", "通信", "计算机", "传媒"}), np.float32(1.0), np.float32(0.2)) * ds["prev_ldr"], "HK Tech 5d strength x TMT prev_leader")
        add6("d6_hk_broad_vs_csi300_3d_x_20cm", (hk_d["HK_BROAD"]["r3"] - c3_r3)[:, None] * (np.float32(0.3) + np.float32(0.7) * is_20_e) * ds["rk_mr40"], "HK Broad vs CSI300 3d lead x 20cm mr40")
        is_semi = _m_sw2({"半导体", "元件", "通信设备", "电子化学品Ⅱ", "计算机设备"})
        add6("d6_us_semi_20d_x_a_semi_dd", (np.float32(0.5) + us_d["US_AI_SEMI"]["r20"][:, None] * np.float32(3.0)) * np.where(is_semi, np.float32(1.0), np.float32(0.2)) * ds["rk_dd60"], "US AI/Semi 20d x A-share Semi dd60")
        add6("d6_us_semi_60d_x_a_semi_ldr", (np.float32(0.5) + us_d["US_AI_SEMI"]["r60"][:, None] * np.float32(2.0)) * np.where(is_semi, np.float32(1.0), np.float32(0.2)) * ds["prev_ldr"], "US AI/Semi 60d x A-share Semi prev_leader")
        del is_semi
        add6("d6_us_dcpow_60d_x_a_grid_dd", (np.float32(0.5) + us_d["US_DC_POWER"]["r60"][:, None] * np.float32(2.0)) * np.where(_m_sw2({"电网设备", "其他电源设备Ⅱ", "通用设备", "电机Ⅱ"}), np.float32(1.0), np.float32(0.2)) * ds["rk_dd60"], "US DC-Power 60d x A-share Grid/Power dd60")
        add6("d6_us_cloud_20d_x_a_sw_dd", (np.float32(0.5) + us_d["US_CLOUD_SW"]["r20"][:, None] * np.float32(3.0)) * np.where(_m_sw2({"软件开发", "IT服务Ⅱ", "游戏Ⅱ", "广告营销"}), np.float32(1.0), np.float32(0.2)) * ds["rk_dd60"], "US Cloud/SW 20d x A-share Software dd60")
        add6("d6_us_adr_5d_lead_x_20cm", (np.float32(0.5) + us_d["US_ADR"]["r5"][:, None] * np.float32(5.0)) * (np.float32(0.4) + np.float32(0.6) * is_20_e) * ds["rk_mr40"], "US China ADR 5d lead x 20cm mr40")
        add6("d6_us_adr_3d_x_prevldr", (np.float32(0.5) + us_d["US_ADR"]["r3"][:, None] * np.float32(5.0)) * ds["prev_ldr"], "US China ADR 3d early bounce x prev_leader")
        add6("d6_us_pharma_60d_x_a_pharma_dd", (np.float32(0.5) + us_d["US_PHARMA"]["r60"][:, None] * np.float32(2.0)) * np.where(_m_sw1({"医药生物"}), np.float32(1.0), np.float32(0.2)) * ds["rk_dd60"], "US Pharma 60d x A-share Pharma dd60")
        add6("d6_hk_fin_5d_x_a_brkfin", (np.float32(0.5) + hk_d["HK_FIN"]["r5"][:, None] * np.float32(5.0)) * np.where(_m_sw2({"证券Ⅱ", "多元金融", "保险Ⅱ"}), np.float32(1.0), np.float32(0.2)) * ds["rk_spk"], "HK Financials 5d x A-share Brk/Fin spike")
        add6("d6_hk_ev_20d_x_a_ev_dd", (np.float32(0.5) + hk_d["HK_EV"]["r20"][:, None] * np.float32(3.0)) * np.where(_m_sw2({"乘用车", "汽车零部件", "电池"}), np.float32(1.0), np.float32(0.2)) * ds["rk_dd60"], "HK EV 20d x A-share Auto/EV dd60")
        add6("d6_us_mat_60d_x_a_mat_dd", (np.float32(0.5) + us_d["US_MAT"]["r60"][:, None] * np.float32(2.0)) * np.where(_m_sw1({"有色金属", "基础化工"}), np.float32(1.0), np.float32(0.2)) * ds["rk_dd60"], "US Materials 60d x A-share Metals/Chem dd60")

        del hk_d, us_d, get_us, get_hk, c3_r3, sw1_e
        for _pk in ("rk_us20", "rk_us60", "rk_hk20", "rk_hk60", "rk_sc_us_sw60", "sw2_ew_r5", "sw2_ew_r20", "sw2_ew_r60", "r5_e", "r20_e", "r60_e", "dd60_e", "rk_rd", "rk_dd120", "rk_r1"):
            ds.pop(_pk, None)
        ds._lru.clear(); gc.collect()
        check_mem("w2b_part3_after_d6")
        print(f"[Part3 D6] Done 60 cross-market factors in {time.time()-t0:.1f}s | total={len(collector.registry)}", flush=True)

        # =========================================================================
        # DOMAIN 7: Policy Triggers x Progressive Mine-Removal Gate Combos (65 factors)
        # =========================================================================
        t1 = time.time()
        import pyarrow as pa
        import pyarrow.parquet as pq
        need_p7 = {
            "date", "v3_score_live", "v3_score_eod", "v3_eod_max_5d", "v3_live_max_5d",
            "w1b_v3_max10_eod_or_live", "me_t_rescue_weight_5d", "pos_cluster_causal_10d",
            "llm_is_state_min_rescue_10d", "llm_rescue_wt_10d", "bench_dd_60d",
            "w1b_pct_ma20_min5d", "dt_cnt_5d_max", "mkt_amt_ratio20", "mkt_amt_jump_1d",
            "etf_max_spike", "up_ratio", "csi300_cc_ret", "chinext_cc_ret", "star50_cc_ret",
            "me_t_is_rescue_5d", "four_gate_cnt", "csi300_ret20d",
        }
        pb_c = [c for c in pq.ParquetFile(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet").schema_arrow.names if c in need_p7]
        pb = pd.read_parquet(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet", columns=pb_c)
        w1b_c = [c for c in pq.ParquetFile(W1B_DIR / "w1b_daily_pit_panel_2016_2026.parquet").schema_arrow.names if c in need_p7 and c not in pb.columns]
        pan = pd.DataFrame({"date": dates_ev}).merge(pb[pb["date"] <= cutoff], on="date", how="left")
        if w1b_c:
            w1b = pd.read_parquet(W1B_DIR / "w1b_daily_pit_panel_2016_2026.parquet", columns=["date"] + w1b_c)
            pan = pan.merge(w1b[w1b["date"] <= cutoff], on="date", how="left")
            del w1b
        del pb
        pa.default_memory_pool().release_unused()

        def col1d(name: str, default: float = 0.0) -> np.ndarray:
            return pan[name].fillna(default).to_numpy(np.float32)[:, None] if name in pan.columns else np.full((T_ev, 1), default, dtype=np.float32)

        v3_l = col1d("v3_score_live")
        v3_e = col1d("v3_score_eod")
        v3_max8 = pd.Series(np.maximum(v3_l[:, 0], v3_e[:, 0])).rolling(8, min_periods=1).max().to_numpy(np.float32)[:, None]
        v3_m5 = np.maximum(col1d("v3_eod_max_5d"), col1d("v3_live_max_5d"))
        v3_m10 = col1d("w1b_v3_max10_eod_or_live")
        me_rw5 = col1d("me_t_rescue_weight_5d")
        cl10 = col1d("pos_cluster_causal_10d")
        sm10 = col1d("llm_is_state_min_rescue_10d")
        rwt10 = col1d("llm_rescue_wt_10d")
        dd60_m = col1d("bench_dd_60d")
        dd60_m10 = pd.Series(dd60_m[:, 0]).rolling(10, min_periods=1).min().to_numpy(np.float32)[:, None]
        pma20_m5 = col1d("w1b_pct_ma20_min5d", 0.5)
        dt_p5 = col1d("dt_cnt_5d_max")
        r20_m = col1d("mkt_amt_ratio20", 1.0)
        j1d_m = col1d("mkt_amt_jump_1d", 1.0)
        etf_s = col1d("etf_max_spike", 1.0)
        up_r = col1d("up_ratio", 0.5)
        c3_cc = col1d("csi300_cc_ret")
        chx_cc = col1d("chinext_cc_ret")
        star_cc = col1d("star50_cc_ret")

        trig_gt7 = ((v3_max8 >= 60.0) & (me_rw5 >= 20.0) & ((r20_m >= 1.15) | (j1d_m >= 1.25)) & (up_r >= 0.80)).astype(np.float32)
        trig_gt10 = ((v3_max8 >= 60.0) & (dd60_m10 <= -0.04) & ((r20_m >= 1.15) | (j1d_m >= 1.35) | (etf_s >= 2.0)) & (up_r >= 0.83) & ((c3_cc >= 0.025) | (chx_cc >= 0.035) | (star_cc >= 0.035))).astype(np.float32)
        trig_cluster = ((dd60_m <= -0.08) & (r20_m >= 1.20) & (cl10 >= 2.0)).astype(np.float32)
        trig_f7_20 = ((((v3_m10 >= 60.0) & (sm10 >= 1.0)) | (rwt10 >= 28.0) | ((v3_m5 >= 75.0) & (cl10 >= 1.0))) & ((dd60_m <= -0.08) | (pma20_m5 <= 0.16) | (dt_p5 >= 50.0)) & ((r20_m >= 1.20) | (j1d_m >= 1.30)) & (up_r >= 0.70)).astype(np.float32)
        trig_eod60 = (v3_e >= 60.0).astype(np.float32)
        trig_tri = ((dd60_m <= -0.08) & (r20_m >= 1.20) & (cl10 >= 2.0) & (col1d("me_t_is_rescue_5d") >= 1.0)).astype(np.float32)
        trig_4g3 = (col1d("four_gate_cnt") >= 3.0).astype(np.float32)

        i21_ev = int(np.searchsorted(dates_ev, "2021-01-25"))

        g = ds["clean_no_u"].copy(); ds.put("g1", g)
        g = g & ds["clean_no_weak_rd"]; ds.put("g2", g)
        g = g & ds["clean_no_monster"]; ds.put("g3", g)
        g = g & ds["clean_no_gw_lev"]; ds.put("g4", g)
        g = g & ds["clean_no_blow3x"]; ds.put("g5", g)
        g = g & ds["clean_no_overgap"] & ds["clean_oversold_exmicro"]; ds.put("g6", g)
        ds.put("g7_strict", g & ds["strict_pos_rev_ded"] & ds["clean_amt_ge1"])
        ds.put("g8_21p", g & ds["clean_no_regtox"] & ds["clean_no_unlock"])
        del g
        ds._lru.clear()

        ds.put("base_ldr_v2", (np.float32(0.30) * ds["rk_mr40"] + np.float32(0.25) * ds["rk_dd60"] + np.float32(0.20) * ds["rk_fund"] + np.float32(0.15) * np.nan_to_num(ds["rk_roe"], nan=0.5) + np.float32(0.10) * ds["rk_spk"]).astype(np.float32))
        ds.put("base_ldr_v3", (np.float32(0.28) * ds["rk_mr40"] + np.float32(0.25) * ds["rk_dd60"] + np.float32(0.17) * ds["rk_fund"] + np.float32(0.15) * np.nan_to_num(ds["rk_roe"], nan=0.5) + np.float32(0.15) * np.nan_to_num(ds["rk_cl"], nan=0.5)).astype(np.float32))
        ds._lru.clear()

        def _gate_score(score: np.ndarray, gate: np.ndarray) -> np.ndarray:
            return np.where(gate, score, score - np.float32(2.0)).astype(np.float32)

        add7 = lambda nm, mat, desc, gr="continuous", es="10y_full": collector.add(nm, "D7_PolicyTrigger_Gate_Combos", _m(mat), desc, gr, es)
        def add7_21(nm: str, mat: np.ndarray, desc: str, gr: str = "continuous") -> None:
            r = _m(mat)
            r[:i21_ev] = np.nan
            collector.add(nm, "D7_PolicyTrigger_Gate_Combos", r, desc, gr, "2021_plus_only")

        add7("d7_flag_clean_non_u", ds["clean_no_u"].astype(np.float32), "Gate: exclude -U/-UW/-WD unprofitable STAR", "binary")
        add7("d7_flag_clean_rev_deduct", ds["clean_no_weak_rd"].astype(np.float32), "Gate: exclude weak rev & weak deduct-NP + neg preannounce", "binary")
        add7("d7_flag_strong_rev10_deduct5", ds["strict_rev10_ded5"].astype(np.float32), "Gate: strict rev_yoy>=10 & np_yoy>=5 & deduct_NP>0", "binary")
        add7("d7_flag_clean_non_monster", ds["clean_no_monster"].astype(np.float32), "Gate: exclude consecutive one-word & >=4 ZT monsters", "binary")
        add7("d7_flag_clean_goodwill_lev", ds["clean_no_gw_lev"].astype(np.float32), "Gate: exclude ST, goodwill>25%, lev>85%", "binary")
        add7_21("d7_flag_clean_reg_tox_180d", ds["clean_no_regtox"].astype(np.float32), "Gate: zero regulatory toxic/reduction/inquiry notices (2021+)", "binary")
        add7_21("d7_flag_clean_no_unlock_60d", ds["clean_no_unlock"].astype(np.float32), "Gate: zero restricted unlock notices 60d (2021+)", "binary")
        add7("d7_flag_clean_no_blowoff_3x", ds["clean_no_blow3x"].astype(np.float32), "Gate: exclude T0 blow-off volume >=3x", "binary")
        add7("d7_flag_clean_no_blowoff_25x", ds["clean_no_blow25"].astype(np.float32), "Gate: exclude T0 >=2.5x or long upper shadow dist", "binary")
        add7("d7_flag_clean_sweet_vol_t0", ds["clean_sweet_vol"].astype(np.float32), "Gate: T0 sweet-spot volume 1.1x..3.0x", "binary")
        add7("d7_flag_clean_no_overgap", ds["clean_no_overgap"].astype(np.float32), "Gate: exclude T0 gap >= 3.5%", "binary")
        add7("d7_flag_clean_oversold_exmicro", ds["clean_oversold_exmicro"].astype(np.float32), "Gate: oversold dd60<=-5% & TMV>=25yi", "binary")

        add7("d7_single_no_u_x_ldr", _gate_score(ds["prev_ldr"], ds["clean_no_u"]), "Base leader minus -U")
        add7("d7_single_no_weak_rd_x_ldr", _gate_score(ds["prev_ldr"], ds["clean_no_weak_rd"]), "Base leader minus weak rev+deduct")
        add7("d7_single_strong_rev10_x_ldr", _gate_score(ds["prev_ldr"], ds["strict_rev10_ded5"]), "Base leader + strict rev>=10 & ded>=5")
        add7("d7_single_no_monster_x_ldr", _gate_score(ds["prev_ldr"], ds["clean_no_monster"]), "Base leader minus one-word monsters")
        add7("d7_single_no_gw_lev_x_ldr", _gate_score(ds["prev_ldr"], ds["clean_no_gw_lev"]), "Base leader minus goodwill/lev mines")
        add7_21("d7_single_no_reg_tox_x_ldr", _gate_score(ds["prev_ldr"], ds["clean_no_regtox"]), "Base leader minus reg_tox/reduction/inquiry (2021+)")
        add7_21("d7_single_no_unlock_x_ldr", _gate_score(ds["prev_ldr"], ds["clean_no_unlock"]), "Base leader minus 60d unlock notices (2021+)")
        add7("d7_single_no_blowoff3x_x_ldr", _gate_score(ds["prev_ldr"], ds["clean_no_blow3x"]), "Base leader minus T0 >3x blow-off")
        add7("d7_single_no_overgap_x_ldr", _gate_score(ds["prev_ldr"], ds["clean_no_overgap"]), "Base leader minus T0 over-gap >=3.5%")
        add7("d7_single_oversold_exmicro_x_ldr", _gate_score(ds["prev_ldr"], ds["clean_oversold_exmicro"]), "Base leader + dd60<=-5% & TMV>=25yi")

        add7("d7_prog_s0_unfiltered_ldr", ds["prev_ldr"], "Progressive Step 0: unfiltered prev_leader")
        add7("d7_prog_s1_no_u", _gate_score(ds["prev_ldr"], ds["g1"]), "Progressive Step 1: Step0 + no -U")
        add7("d7_prog_s2_no_u_rev_ded", _gate_score(ds["prev_ldr"], ds["g2"]), "Progressive Step 2: Step1 + no weak rev/deduct")
        add7("d7_prog_s3_plus_no_monster", _gate_score(ds["prev_ldr"], ds["g3"]), "Progressive Step 3: Step2 + no one-word monsters")
        add7("d7_prog_s4_plus_no_gw_lev", _gate_score(ds["prev_ldr"], ds["g4"]), "Progressive Step 4: Step3 + no goodwill/lev/ST")
        add7("d7_prog_s5_plus_no_blowoff3x", _gate_score(ds["prev_ldr"], ds["g5"]), "Progressive Step 5: Step4 + no T0 >3x blowoff")
        add7("d7_prog_s6_plus_gap_oversold", _gate_score(ds["prev_ldr"], ds["g6"]), "Progressive Step 6: Step5 + gap<3.5% & dd60<=-5% & >=25yi")
        add7("d7_prog_s7_all_gates_strict_10y", _gate_score(ds["prev_ldr"], ds["g7_strict"]), "Progressive Step 7: strict positive rev & deduct_NP & amt>=1x")
        add7("d7_prog_s7b_all_gates_20cm_boost", _gate_score(ds["prev_ldr"] * (np.float32(0.7) + np.float32(0.3) * is_20_e), ds["g6"]), "Progressive Step 6 x 20cm boost")
        add7("d7_prog_s7c_all_gates_cl_rd_roe", _gate_score(ds["base_ldr_v3"], ds["g6"]), "Progressive Step 6 with backlog + ROE")
        add7("d7_prog_s7d_all_gates_v2_spk", _gate_score(ds["base_ldr_v2"], ds["g6"]), "Progressive Step 6 with moderate T0 spike")
        add7("d7_prog_s7e_strict_20cm", _gate_score(ds["base_ldr_v2"] * (np.float32(0.65) + np.float32(0.35) * is_20_e), ds["g7_strict"]), "Strict Step 7 x 20cm elastic prev_leader")
        add7("d7_prog_s7f_strict_sweetvol", _gate_score(ds["prev_ldr"], ds["g6"] & ds["clean_sweet_vol"]), "Progressive Step 6 + sweet T0 vol 1.1x..3.0x")
        add7("d7_prog_s7g_strict_rev10_ded5", _gate_score(ds["prev_ldr"], ds["g6"] & ds["strict_rev10_ded5"]), "Progressive Step 6 + rev>=10 & deduct>=5")
        add7_21("d7_prog_s8_plus_21p_reg_unlock", _gate_score(ds["prev_ldr"], ds["g8_21p"]), "Progressive Step 8: Step6 + zero reg_tox & zero unlock (2021+)")
        ds._lru.clear()

        ds.put("s_clean_6", _gate_score(ds["prev_ldr"], ds["g6"]))
        ds.put("s_clean_7", _gate_score(ds["base_ldr_v2"], ds["g7_strict"]))
        ds.put("s_clean_20", _gate_score(ds["prev_ldr"] * (np.float32(0.65) + np.float32(0.35) * is_20_e), ds["g6"]))
        ds.put("s_clean_sw2", _gate_score(np.float32(0.5) * ds["prev_ldr"] + np.float32(0.5) * ds["rk_in_sw2"], ds["g6"]))
        ds.put("s_clean_cl", _gate_score(ds["base_ldr_v3"], ds["g6"]))
        ds.put("s_clean_8", _gate_score(ds["prev_ldr"], ds["g8_21p"]))
        ds._lru.clear()

        def _trig_boost(tr: np.ndarray, sc: np.ndarray) -> np.ndarray:
            return np.where(tr > 0.5, np.float32(1.5) + np.clip(sc, -2.0, 1.0), np.clip(sc, -2.0, 1.0)).astype(np.float32)

        add7("d7_gt7_x_clean6_ldr", _trig_boost(trig_gt7, ds["s_clean_6"]), "GT7 trigger x Step6 clean prev_leader")
        add7("d7_gt7_x_clean7_strict", _trig_boost(trig_gt7, ds["s_clean_7"]), "GT7 trigger x Step7 strict clean leader")
        add7("d7_gt7_x_clean_20cm", _trig_boost(trig_gt7, ds["s_clean_20"]), "GT7 trigger x Step6 clean 20cm leader")
        add7("d7_gt10_x_clean6_ldr", _trig_boost(trig_gt10, ds["s_clean_6"]), "GT10 trigger x Step6 clean prev_leader")
        add7("d7_gt10_x_clean7_strict", _trig_boost(trig_gt10, ds["s_clean_7"]), "GT10 trigger x Step7 strict clean leader")
        add7("d7_gt10_x_clean_20cm", _trig_boost(trig_gt10, ds["s_clean_20"]), "GT10 trigger x Step6 clean 20cm leader")
        add7("d7_cluster_f6_x_clean6_ldr", _trig_boost(trig_cluster, ds["s_clean_6"]), "PolicyCluster F6_01 x Step6 clean prev_leader")
        add7("d7_cluster_f6_x_clean7_strict", _trig_boost(trig_cluster, ds["s_clean_7"]), "PolicyCluster F6_01 x Step7 strict clean leader")
        add7("d7_cluster_f6_x_clean_20cm", _trig_boost(trig_cluster, ds["s_clean_20"]), "PolicyCluster F6_01 x Step6 clean 20cm leader")
        add7("d7_f7_20_x_clean6_ldr", _trig_boost(trig_f7_20, ds["s_clean_6"]), "F7_20 HeavyPolicyV3 x Step6 clean prev_leader")
        add7("d7_f7_20_x_clean_20cm", _trig_boost(trig_f7_20, ds["s_clean_20"]), "F7_20 HeavyPolicyV3 x Step6 clean 20cm leader")
        add7("d7_s1_eod60_x_clean6_ldr", _trig_boost(trig_eod60, ds["s_clean_6"]), "S1_EOD_ge60 trigger x Step6 clean prev_leader")
        add7("d7_s1_eod60_x_clean7_strict", _trig_boost(trig_eod60, ds["s_clean_7"]), "S1_EOD_ge60 trigger x Step7 strict clean leader")
        add7("d7_s1_eod60_x_clean_cl", _trig_boost(trig_eod60, ds["s_clean_cl"]), "S1_EOD_ge60 trigger x Step6 clean backlog+ROE")
        add7("d7_tri_x_clean6_ldr", _trig_boost(trig_tri, ds["s_clean_6"]), "Research Triangle (dd60<=-8&amt>=1.2&cl>=2) x Step6 clean")
        add7("d7_tri_x_clean7_strict", _trig_boost(trig_tri, ds["s_clean_7"]), "Research Triangle x Step7 strict clean")
        add7("d7_tri_x_clean_20cm", _trig_boost(trig_tri, ds["s_clean_20"]), "Research Triangle x Step6 clean 20cm")
        add7("d7_4g3_x_clean6_ldr", _trig_boost(trig_4g3, ds["s_clean_6"]), "4-Gate >=3 trigger x Step6 clean prev_leader")
        any_g = np.maximum(np.maximum(trig_gt7, trig_gt10), np.maximum(trig_cluster, trig_f7_20))
        add7("d7_any_golden_x_clean6", _trig_boost(any_g, ds["s_clean_6"]), "Any Golden Trigger x Step6 clean leader")
        add7("d7_any_golden_x_clean7", _trig_boost(any_g, ds["s_clean_7"]), "Any Golden Trigger x Step7 strict clean")
        add7("d7_any_golden_x_clean_20cm", _trig_boost(any_g, ds["s_clean_20"]), "Any Golden Trigger x Step6 clean 20cm")
        add7("d7_any_golden_x_clean_sw2", _trig_boost(any_g, ds["s_clean_sw2"]), "Any Golden Trigger x Step6 clean intra-SW2")
        add7("d7_any_golden_x_clean_cl", _trig_boost(any_g, ds["s_clean_cl"]), "Any Golden Trigger x Step6 clean backlog+ROE")
        add7_21("d7_any_golden_x_clean8_21p", _trig_boost(any_g, ds["s_clean_8"]), "Any Golden Trigger x Step8 (zero reg_tox+unlock, 2021+)")
        add7("d7_clean6_x_not_hot_mkt", np.where((col1d("csi300_ret20d") < 0.08), np.float32(1.0), np.float32(0.2)) * ds["s_clean_6"], "Step6 clean leader x non-overheated market (CSI300_20d<8%)")
        add7("d7_clean6_x_cl10_intensity", (np.float32(0.5) + np.float32(0.3) * cl10) * ds["s_clean_6"], "Step6 clean leader x causal policy cluster intensity")
        add7("d7_clean6_x_rwt5_intensity", (np.float32(0.5) + np.float32(0.05) * me_rw5) * ds["s_clean_6"], "Step6 clean leader x authority rescue weight 5d")
        add7("d7_clean_golden_master_score", _gate_score(np.float32(0.30) * ds["rk_mr40"] + np.float32(0.25) * ds["rk_dd60"] + np.float32(0.20) * ds["rk_fund"] + np.float32(0.15) * np.nan_to_num(ds["rk_roe"], nan=0.5) + np.float32(0.10) * ds["rk_in_sw2"], ds["g6"] & ds["clean_sweet_vol"]) * (np.float32(1.0) + np.float32(0.2) * trig_gt7 + np.float32(0.2) * trig_cluster + np.float32(0.2) * trig_gt10), "Domain 7 Master Clean Golden Trigger Composite")

        del pan, any_g
        for _pk in (
            "g1", "g2", "g3", "g4", "g5", "g7_strict", "g8_21p",
            "clean_no_u", "clean_no_weak_rd", "strict_rev10_ded5", "strict_pos_rev_ded", "clean_no_monster",
            "clean_no_gw_lev", "clean_no_regtox", "clean_no_unlock", "clean_no_blow3x", "clean_no_blow25",
            "clean_sweet_vol", "clean_amt_ge1", "clean_no_overgap", "clean_oversold_exmicro",
            "base_ldr_v2", "base_ldr_v3", "s_clean_6", "s_clean_7", "s_clean_20", "s_clean_sw2", "s_clean_cl", "s_clean_8",
            "rk_mr40", "rk_fund", "rk_roe", "rk_cl", "rk_in_sw2",
        ):
            ds.pop(_pk, None)
        ds._lru.clear(); gc.collect()
        check_mem("w2b_part3_after_d7")
        print(f"[Part3 D7] Done 65 trigger+gate factors in {time.time()-t1:.1f}s | total={len(collector.registry)}", flush=True)

        # =========================================================================
        # DOMAIN 4B: Strictly PIT Broker Reports (2021+, 15 factors) - incremental emit < 1.8 GB
        # =========================================================================
        c6_j = ctx["c6_to_j"]
        br_path = DATA_DIR / "a_broker_reports_5y_pit.parquet"
        if br_path.exists():
            t2 = time.time()
            br = pd.read_parquet(br_path, columns=["publish_date", "code", "org_name", "em_rating_name", "is_first_coverage", "eps_pred_y1"])
            pa.default_memory_pool().release_unused()
            br["ds"] = br["publish_date"].astype(str).str.slice(0, 10)
            br = br[br["ds"] <= cutoff].copy()
            br["ei"] = np.searchsorted(dates_ev, br["ds"].to_numpy("<U10"), side="right").astype(np.int32)
            br["cj"] = br["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
            br = br[(br["ei"] < T_ev) & (br["cj"] >= 0)].copy()

            eia = br["ei"].to_numpy(np.int32); cja = br["cj"].to_numpy(np.int32)
            fc_m = br["is_first_coverage"].fillna(False).to_numpy(bool)
            rt = br["em_rating_name"].astype(str).to_numpy()
            ep = pd.to_numeric(br["eps_pred_y1"], errors="coerce").to_numpy(np.float32)
            org_map = {o: idx for idx, o in enumerate(br["org_name"].astype(str).unique())}
            br["oi"] = br["org_name"].astype(str).map(org_map).to_numpy(np.int32)
            by_j: dict[int, list[tuple[int, int]]] = {}
            for r in br.sort_values(["cj", "ei"]).itertuples(index=False):
                by_j.setdefault(int(r.cj), []).append((int(r.ei), int(r.oi)))
            del br; gc.collect()

            def add_br(nm: str, mat: np.ndarray, desc: str) -> None:
                r = _m(mat); r[:i21_ev] = np.nan
                collector.add(nm, "D4B_BrokerReports_Coverage_PIT", r, desc, "continuous", "2021_plus_only")

            br_cnt = np.zeros((T_ev, N), dtype=np.float32)
            np.add.at(br_cnt, (eia, cja), 1.0)
            br_15 = rolling_sum(br_cnt, 15, min_p=1)
            add_br("d4b_br_cov_surge_15v45", (br_15 + np.float32(0.5)) / np.maximum(lag_mat(rolling_sum(br_cnt, 45, min_p=1), 15) / np.float32(3.0) + np.float32(0.5), np.float32(0.5)), "Broker report 15d surge vs prior 45d")
            del br_15
            br_30 = rolling_sum(br_cnt, 30, min_p=1)
            add_br("d4b_br_cov_cnt_30d", np.log1p(br_30), "Broker reports 30d log count (2021+)")
            tot_br30 = np.maximum(np.sum(np.where(trad_e & np.isfinite(br_30), br_30, np.float32(0.0)), axis=1, keepdims=True, dtype=np.float64), 1.0)
            add_br("d4b_br_cs_share_30d", (br_30 * (1.0 / tot_br30).astype(np.float32)).astype(np.float32), "Broker report de-drifted 30d cross-sectional share")
            rk_br30 = cs_rank_pct(br_30, trad_e)
            add_br("d4b_br_cov_x_20cm_spk", rk_br30 * (np.float32(0.4) + np.float32(0.6) * is_20_e) * ds["rk_spk"], "Broker coverage 30d x 20cm T0 vol spike")
            del rk_br30
            br_sg_30 = (br_30 + np.float32(0.5)) / np.maximum(lag_mat(rolling_sum(br_cnt, 90, min_p=1), 30) / np.float32(3.0) + np.float32(0.5), np.float32(0.5))
            del br_30
            add_br("d4b_br_cov_surge_30v90", br_sg_30, "Broker report 30d surge vs prior 90d")
            rk_br_sg = cs_rank_pct(br_sg_30, trad_e); del br_sg_30
            add_br("d4b_br_cov_surge_x_prevldr", rk_br_sg * ds["prev_ldr"], "Broker coverage 30v90 surge x prev_leader")
            ds.put("rk_br_sg", rk_br_sg); del rk_br_sg
            br_60 = rolling_sum(br_cnt, 60, min_p=1)
            del br_cnt
            add_br("d4b_br_cov_cnt_60d", np.log1p(br_60), "Broker reports 60d log count (2021+)")
            ds.put("br_60", br_60); del br_60; gc.collect()

            br_fc = np.zeros((T_ev, N), dtype=np.float32)
            if fc_m.any(): np.add.at(br_fc, (eia[fc_m], cja[fc_m]), 1.0)
            fc_30 = rolling_sum(br_fc, 30, min_p=1)
            add_br("d4b_br_first_cov_30d", fc_30, "Broker first-coverage count 30d")
            add_br("d4b_br_first_cov_x_dd60", (np.float32(0.2) + fc_30) * ds["rk_dd60"], "Broker first-coverage x stock dd60")
            add_br("d4b_br_first_cov_x_clean6", _gate_score(np.float32(0.5) * ds["rk_br_sg"] + np.float32(0.5) * ds["prev_ldr"], ds["g6"]) + np.float32(0.2) * fc_30, "Broker surge+first_cov x Step6 mine-free shield")
            del fc_30; ds.pop("rk_br_sg", None)
            add_br("d4b_br_first_cov_60d", rolling_sum(br_fc, 60, min_p=1), "Broker first-coverage count 60d")
            del br_fc, fc_m; gc.collect()

            br_buy = np.zeros((T_ev, N), dtype=np.float32)
            br_neg = np.zeros((T_ev, N), dtype=np.float32)
            bm = rt == "买入"; nm_m = (rt == "中性") | (rt == "减持") | (rt == "卖出")
            if bm.any(): np.add.at(br_buy, (eia[bm], cja[bm]), 1.0)
            if nm_m.any(): np.add.at(br_neg, (eia[nm_m], cja[nm_m]), 1.0)
            buy_rat = (rolling_sum(br_buy, 60, min_p=1) - rolling_sum(br_neg, 60, min_p=1)) / np.maximum(ds["br_60"] + 1.0, 1.0)
            del br_buy, br_neg, rt, bm, nm_m; ds.pop("br_60", None)
            add_br("d4b_br_rating_buy_ratio_60d", buy_rat, "Broker Buy minus Neutral/Sell ratio 60d")
            del buy_rat; gc.collect()

            br_eps_sum = np.zeros((T_ev, N), dtype=np.float32)
            br_eps_n = np.zeros((T_ev, N), dtype=np.float32)
            ep_ok = np.isfinite(ep) & (np.abs(ep) < 100.0)
            if ep_ok.any():
                np.add.at(br_eps_sum, (eia[ep_ok], cja[ep_ok]), ep[ep_ok])
                np.add.at(br_eps_n, (eia[ep_ok], cja[ep_ok]), 1.0)
            ep60 = rolling_sum(br_eps_sum, 60, min_p=1) / np.maximum(rolling_sum(br_eps_n, 60, min_p=1), 1.0)
            ep_p120 = lag_mat(rolling_sum(br_eps_sum, 120, min_p=1), 60) / np.maximum(lag_mat(rolling_sum(br_eps_n, 120, min_p=1), 60), 1.0)
            del br_eps_sum
            has_e60 = rolling_sum(br_eps_n, 60, min_p=1) >= 1.0
            has_ep120 = lag_mat(rolling_sum(br_eps_n, 120, min_p=1), 60) >= 1.0
            del br_eps_n
            eps_rev = np.where(has_e60 & has_ep120, np.clip((ep60 - ep_p120) / np.maximum(np.abs(ep_p120), 0.1), -2.0, 2.0), 0.0).astype(np.float32)
            del ep60, ep_p120, has_e60, has_ep120, ep, ep_ok
            add_br("d4b_br_eps_y1_rev_60v120", eps_rev, "Broker consensus EPS_y1 revision 60d vs prior 120d")
            add_br("d4b_br_eps_rev_x_dd60", cs_rank_pct(eps_rev, trad_e) * ds["rk_dd60"], "Broker EPS_y1 upward revision x stock dd60")
            del eps_rev; gc.collect()

            br_org = np.zeros((T_ev, N), dtype=np.float32)
            for jj, evs in by_j.items():
                for t in range(evs[0][0], T_ev):
                    s30 = {oi for ee, oi in evs if t - 29 <= ee <= t}
                    if s30: br_org[t, jj] = float(len(s30))
            del by_j, eia, cja
            add_br("d4b_br_distinct_org_30d", br_org, "Distinct brokerages covering stock over 30d")
            del br_org
            ds._lru.clear(); gc.collect()
            check_mem("w2b_part3_after_d4b")
            print(f"[Part3 D4B] Done 15 PIT Broker Report factors in {time.time()-t2:.1f}s | total={len(collector.registry)}", flush=True)

        # =========================================================================
        # DOMAIN 4C: Landed Industry Reports + Concept/Business PIT (2021+, 15 factors)
        # =========================================================================
        ind_path = DATA_DIR / "a_industry_reports_5y_pit.parquet"
        cb_path = DATA_DIR / "a_concept_business_pit.parquet"
        if ind_path.exists() and cb_path.exists():
            t3 = time.time()
            def add_4c(nm: str, mat: np.ndarray, desc: str) -> None:
                r = _m(mat); r[:i21_ev] = np.nan
                collector.add(nm, "D4C_IndustryReports_ConceptBiz_PIT", r, desc, "continuous", "2021_plus_only")

            ir_df = pd.read_parquet(ind_path, columns=["publish_date", "code", "industry_name", "em_rating_name", "is_first_coverage"])
            pa.default_memory_pool().release_unused()
            ir_df["ds"] = ir_df["publish_date"].astype(str).str.slice(0, 10)
            ir_df = ir_df[ir_df["ds"] <= cutoff].copy()
            ir_df["ei"] = np.searchsorted(dates_ev, ir_df["ds"].to_numpy("<U10"), side="right").astype(np.int32)
            ir_df["cj"] = ir_df["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
            ir_df = ir_df[(ir_df["ei"] < T_ev) & (ir_df["cj"] >= 0)].copy()

            eia = ir_df["ei"].to_numpy(np.int32); cja = ir_df["cj"].to_numpy(np.int32)
            fc_ir = ir_df["is_first_coverage"].fillna(False).to_numpy(bool)
            rt_ir = ir_df["em_rating_name"].astype(str).to_numpy()
            K_sw2 = len(vocab["sw2"])
            ki_mapped = ir_df["industry_name"].astype(str).map(vocab["m2"]).fillna(-1).to_numpy(np.int32)
            del ir_df; gc.collect()

            ind_cnt = np.zeros((T_ev, N), dtype=np.float32)
            np.add.at(ind_cnt, (eia, cja), 1.0)
            ind_30 = rolling_sum(ind_cnt, 30, min_p=1)
            add_4c("d4c_ir_ind_stk_cov_30d", np.log1p(ind_30), "Industry-tagged broker reports stock 30d log count (2021+)")
            ind_sg30 = (ind_30 + np.float32(0.5)) / np.maximum(lag_mat(rolling_sum(ind_cnt, 90, min_p=1), 30) / np.float32(3.0) + np.float32(0.5), np.float32(0.5))
            del ind_30
            add_4c("d4c_ir_ind_stk_surge_30v90", ind_sg30, "Industry-tagged broker reports stock 30d surge vs 90d")
            add_4c("d4c_ir_ind_stk_surge_x_prevldr", cs_rank_pct(ind_sg30, trad_e) * ds["prev_ldr"], "Industry-tagged stock 30v90 surge x prev_leader")
            del ind_sg30
            ind_60 = rolling_sum(ind_cnt, 60, min_p=1)
            del ind_cnt

            ind_fc = np.zeros((T_ev, N), dtype=np.float32)
            if fc_ir.any(): np.add.at(ind_fc, (eia[fc_ir], cja[fc_ir]), 1.0)
            add_4c("d4c_ir_ind_first_cov_30d", rolling_sum(ind_fc, 30, min_p=1), "Industry-tagged broker first-coverage count 30d")
            del ind_fc, fc_ir

            ind_buy = np.zeros((T_ev, N), dtype=np.float32)
            ind_neg = np.zeros((T_ev, N), dtype=np.float32)
            bm_ir = (rt_ir == "买入") | (rt_ir == "增持")
            nm_ir = (rt_ir == "中性") | (rt_ir == "减持") | (rt_ir == "卖出") | (rt_ir == "回避")
            if bm_ir.any(): np.add.at(ind_buy, (eia[bm_ir], cja[bm_ir]), 1.0)
            if nm_ir.any(): np.add.at(ind_neg, (eia[nm_ir], cja[nm_ir]), 1.0)
            ind_buy_rat = (rolling_sum(ind_buy, 60, min_p=1) - rolling_sum(ind_neg, 60, min_p=1)) / np.maximum(ind_60 + 1.0, 1.0)
            del ind_buy, ind_neg, ind_60, rt_ir, bm_ir, nm_ir
            add_4c("d4c_ir_ind_buy_minus_neg_60d", ind_buy_rat, "Industry-tagged broker Buy minus Neutral/Sell ratio 60d")
            del ind_buy_rat; gc.collect()

            ki_fallback = sw2_e[eia, cja].astype(np.int32)
            ki_use = np.where((ki_mapped >= 0) & (ki_mapped < K_sw2), ki_mapped, np.where((ki_fallback >= 0) & (ki_fallback < K_sw2), ki_fallback, K_sw2))
            sw2_ir_cnt = np.zeros((T_ev, K_sw2 + 1), dtype=np.float32)
            np.add.at(sw2_ir_cnt, (eia, ki_use), 1.0)
            del eia, cja, ki_mapped, ki_fallback, ki_use

            sw2_ir20 = rolling_sum(sw2_ir_cnt[:, :K_sw2], 20, min_p=1)
            sw2_ir60 = rolling_sum(sw2_ir_cnt[:, :K_sw2], 60, min_p=1)
            del sw2_ir_cnt
            sw2_sh20 = sw2_ir20 / np.maximum(np.sum(sw2_ir20, axis=1, keepdims=True), 1.0)
            sw2_sh60 = sw2_ir60 / np.maximum(np.sum(sw2_ir60, axis=1, keepdims=True), 1.0)
            sw2_sg20_60 = (sw2_sh20 + np.float32(1e-4)) / (np.maximum(lag_mat(sw2_sh60, 20), 0.0) + np.float32(1e-4))
            sw2_sh20_pad = np.pad(sw2_sh20, ((0, 0), (0, 1)), constant_values=np.nan)
            sw2_sg_pad = np.pad(sw2_sg20_60, ((0, 0), (0, 1)), constant_values=np.nan)
            sw2_c = np.where((sw2_e >= 0) & (sw2_e < K_sw2), sw2_e, K_sw2).astype(np.int16)
            rows_t = np.arange(T_ev, dtype=np.int16)[:, None]
            add_4c("d4c_ir_ind_sw2_share_20d", sw2_sh20_pad[rows_t, sw2_c], "SW2 industry-report de-drifted 20d share")
            sw2_sg_m = sw2_sg_pad[rows_t, sw2_c]
            add_4c("d4c_ir_ind_sw2_surge_20v60", sw2_sg_m, "SW2 industry-report 20d/60d share surge")
            add_4c("d4c_ir_ind_sw2_surge_x_dd60", cs_rank_pct(sw2_sg_m, trad_e) * ds["rk_dd60"], "SW2 industry-report 20v60 surge x stock dd60")
            del sw2_ir20, sw2_ir60, sw2_sh20, sw2_sh60, sw2_sg20_60, sw2_sh20_pad, sw2_sg_pad, sw2_c, rows_t, sw2_sg_m
            ds._lru.clear(); gc.collect()

            cb = pd.read_parquet(cb_path, columns=["record_type", "pit_avail_date", "notice_date_imputed", "code", "item_name", "revenue_pct", "gross_margin", "is_emerging_year_add"])
            pa.default_memory_pool().release_unused()
            cb["ds"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
            cb = cb[cb["ds"] <= cutoff].copy()
            cb["ei"] = np.searchsorted(dates_ev, cb["ds"].to_numpy("<U10"), side="right").astype(np.int32)
            cb["cj"] = cb["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
            cb = cb[(cb["ei"] < T_ev) & (cb["cj"] >= 0)].copy()

            kpl_sub = cb[(cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT") & (cb["notice_date_imputed"] == 0)]
            kpl_cnt = np.zeros((T_ev, N), dtype=np.float32)
            kpl_emg = np.zeros((T_ev, N), dtype=np.float32)
            if len(kpl_sub):
                ke, kc = kpl_sub["ei"].to_numpy(np.int32), kpl_sub["cj"].to_numpy(np.int32)
                np.add.at(kpl_cnt, (ke, kc), 1.0)
                em_m = kpl_sub["is_emerging_year_add"].fillna(False).to_numpy(bool)
                if em_m.any(): np.add.at(kpl_emg, (ke[em_m], kc[em_m]), 1.0)
            add_4c("d4c_kpl_concept_add_60d", rolling_sum(kpl_cnt, 60, min_p=1), "KPL first-add concept count 60d (PIT non-imputed)")
            del kpl_cnt
            kpl_emg_60 = rolling_sum(kpl_emg, 60, min_p=1); del kpl_emg
            add_4c("d4c_kpl_emerging_add_60d", kpl_emg_60, "KPL emerging-year new concept count 60d")
            add_4c("d4c_kpl_emerging_x_20cm_spk", (np.float32(0.2) + kpl_emg_60) * is_20_e * ds["rk_spk"], "KPL emerging concept 60d x 20cm T0 vol spike")
            del kpl_emg_60, kpl_sub

            irc_sub = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"]
            irc_cnt = np.zeros((T_ev, N), dtype=np.float32)
            if len(irc_sub):
                np.add.at(irc_cnt, (irc_sub["ei"].to_numpy(np.int32), irc_sub["cj"].to_numpy(np.int32)), 1.0)
            irc_30 = rolling_sum(irc_cnt, 30, min_p=1); del irc_cnt, irc_sub
            add_4c("d4c_ir_concept_first_30d", irc_30, "Broker report first concept mention count 30d")
            add_4c("d4c_ir_concept_x_dd60", (np.float32(0.2) + irc_30) * ds["rk_dd60"], "Broker report first concept mention x stock dd60")
            del irc_30

            mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
            del cb; gc.collect()
            ht_rx = r"(半导体|芯片|集成电路|光模块|光通信|算力|服务器|液冷|人工智能|AI|机器人|商业航天|卫星|军工|储能|新能源|锂电|光伏|风电|传感器|工业软件|数控|PCB|覆铜板|连接器|数据中心|高端装备|精密|碳纤维)"
            mp["rp"] = np.clip(pd.to_numeric(mp["revenue_pct"], errors="coerce").fillna(0.0).to_numpy(np.float32), 0.0, 1.0)
            mp["gm"] = np.clip(pd.to_numeric(mp["gross_margin"], errors="coerce").to_numpy(np.float32), 0.0, 1.0)
            mp["ht_rp"] = np.where(mp["item_name"].astype(str).str.contains(ht_rx, regex=True, na=False), mp["rp"], np.float32(0.0))
            mpg = mp.groupby(["ei", "cj"], as_index=False).agg(ht_share=("ht_rp", "sum"), max_gm=("gm", "max")).sort_values(["cj", "ei"])
            del mp
            mp_ht = np.full((T_ev, N), np.nan, dtype=np.float32)
            mp_ht[mpg["ei"].to_numpy(np.int32), mpg["cj"].to_numpy(np.int32)] = np.clip(mpg["ht_share"].to_numpy(np.float32), 0.0, 1.0)
            for c0 in range(0, N, 500):
                c1 = min(N, c0 + 500)
                mp_ht[:, c0:c1] = pd.DataFrame(mp_ht[:, c0:c1]).ffill(limit=400).to_numpy(np.float32)
            add_4c("d4c_mainop_hardtech_rev_pct", mp_ht, "MAINOP PIT hardtech/AI/chip/grid product revenue share (0-1)")
            mp_gm = np.full((T_ev, N), np.nan, dtype=np.float32)
            mp_gm[mpg["ei"].to_numpy(np.int32), mpg["cj"].to_numpy(np.int32)] = mpg["max_gm"].to_numpy(np.float32)
            del mpg
            for c0 in range(0, N, 500):
                c1 = min(N, c0 + 500)
                mp_gm[:, c0:c1] = pd.DataFrame(mp_gm[:, c0:c1]).ffill(limit=400).to_numpy(np.float32)
            add_4c("d4c_mainop_top_gm_x_ht_rev", cs_rank_pct(mp_gm, trad_e) * (np.float32(0.3) + np.nan_to_num(mp_ht, nan=0.0)) * ds["rk_dd60"], "MAINOP max product GM x hardtech rev share x dd60")
            del mp_ht, mp_gm
            ds._lru.clear(); gc.collect()
            print(f"[Part3 D4C] Done 15 IndustryReport+ConceptBiz factors in {time.time()-t3:.1f}s | total={len(collector.registry)}", flush=True)

        del sw2_e
        check_mem("w2b_part3_done")
    finally:
        ds.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", default="slice", choices=["slice", "cache_selected"])
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--keep-json", default="")
    args = ap.parse_args()

    cutoff = args.cutoff.strip() or None
    ctx = load_grid_context(cutoff=cutoff)

    if args.mode == "slice":
        base = np.load(W2B_DIR / "w2b_eval_base.npz")
        u_dates = [str(d) for d in base["union_dates"]]
        if cutoff is not None:
            u_dates = [d for d in u_dates if d <= cutoff]
        ev_idxs = np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
        out_dir = Path(args.out_dir) if args.out_dir else TMP_SLICE_DIR
    else:
        ev_idxs = None
        out_dir = Path(args.out_dir)

    keep_names = None
    if args.keep_json:
        keep_names = set(json.load(open(args.keep_json, encoding="utf-8")))

    collector = FactorCollector(mode=args.mode, out_dir=out_dir, eval_ev_indices=ev_idxs, keep_names=keep_names)
    generate_domain6_7(ctx, collector)
    if args.mode == "slice" and cutoff is None:
        with open(W2B_DIR / "_part3_manifest.json", "w", encoding="utf-8") as f:
            json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

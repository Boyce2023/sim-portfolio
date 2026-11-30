#!/opt/homebrew/bin/python3.13
"""Follow-up Ablation B1_CapacityGated for astock PM's V5.1:
1. Mainline Capital-Capacity Gate on SW2 / SW3 (and SW1->SW2 control)
2. UNLOCK Big-Leader Market-Cap & Turnover Ceilings (UnlockedIgn vs CoreDragon)
3. Head-to-Head Exit Ablation: EX3_Pure_NoStop vs EX3_Pure_Plus_ClimaxTrim vs EX3_With_Neg12Stop
4. Exact Spotlight Dates + 12 Canonical Leader Hit Audit + 2024-12-31 Zero-Lookahead Check
100% Zero Financials / Valuation / Low-Vol. Peak RSS < 1.5 GB.
"""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import bisect
import gc
import json
import resource
import sqlite3
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
warnings.filterwarnings("ignore")

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper"
OUT_JSON = OUT_DIR / "research_4layer_capacity_gated.json"
XQ_DB = ROOT / "sim-portfolio/data/xueqiu_guba_5y_pit.db"

WARMUP_START = "2021-01-01"
EVAL_START = "2022-01-01"
END_DATE = "2026-11-27"
TRUNC_DATE = "2024-12-31"
RT_COST = 0.003  # 30 bps round-trip friction

VARIANTS = [
    "B1_Cap15_SW2Top1_UnlockedIgn",
    "B1_CapTop20_SW2Top1_UnlockedIgn",
    "B1_Cap15_SW2Top1_CoreDragon",
    "B1_CapTop20_SW2Top2_CoreDragon",
    "B2_CapTop30_SW3Top2_CoreDragon",
    "A1_CapGated_SW1_SW2_CoreDragon",
    "B1_Orig_Uncapped_Control",
]

SPOTLIGHT_DATES = [
    "2023-01-20",
    "2023-02-01",
    "2024-02-19",
    "2024-09-24",
    "2025-02-06",
    "2025-04-14",
    "2025-05-12",
    "2026-04-08",
    "2026-08-03",
    "2026-08-04",
    "2026-11-27",
]

CANONICAL_LEADERS = {
    "300570.SZ": "太辰光",
    "300394.SZ": "天孚通信",
    "300476.SZ": "胜宏科技",
    "688256.SH": "寒武纪",
    "688525.SH": "佰维存储",
    "300502.SZ": "新易盛",
    "300308.SZ": "中际旭创",
    "605117.SH": "德业股份",
    "300418.SZ": "昆仑万维",
    "002837.SZ": "英维克",
    "601869.SH": "长飞光纤",
    "688146.SH": "中船特气",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)


def rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    min_p = max(1, int(w * 0.75))
    for s in range(0, N, 500):
        e = min(N, s + 500)
        sub = arr[:, s:e]
        fin = np.isfinite(sub)
        cs = np.cumsum(np.where(fin, sub, 0.0), axis=0, dtype=np.float64)
        cnt = np.cumsum(fin.astype(np.int32), axis=0)
        pad0_f = np.zeros((1, e - s), dtype=np.float64)
        pad0_i = np.zeros((1, e - s), dtype=np.int32)
        s_diff = cs[w - 1:] - np.vstack([pad0_f, cs[:-w]])
        c_diff = cnt[w - 1:] - np.vstack([pad0_i, cnt[:-w]])
        valid = c_diff >= min_p
        tmp = np.full(s_diff.shape, np.nan, dtype=np.float32)
        tmp[valid] = (s_diff[valid] / c_diff[valid]).astype(np.float32)
        out[w - 1:, s:e] = tmp
        for t in range(min_p - 1, min(w - 1, T)):
            c_t = cnt[t]
            v_t = c_t >= min_p
            row = np.full(e - s, np.nan, dtype=np.float32)
            row[v_t] = (cs[t, v_t] / c_t[v_t]).astype(np.float32)
            out[t, s:e] = row
        del sub, fin, cs, cnt, s_diff, c_diff, tmp
    return out


def rank_pct_1d(vals: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    out = np.full(vals.shape, np.nan, dtype=np.float32)
    ok = valid_mask & np.isfinite(vals)
    n = int(np.sum(ok))
    if n == 0:
        return out
    if n == 1:
        out[ok] = 0.5
        return out
    sub = vals[ok]
    order = np.argsort(sub, kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    sorted_v = sub[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_r / n
        i = j + 1
    out[ok] = ranks
    return out


def load_stock_names() -> dict[str, str]:
    name_map: dict[str, str] = {}
    sn_path = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache/stock_names_map.json"
    if sn_path.exists():
        with open(sn_path) as f:
            raw = json.load(f)
        for k, v in raw.items():
            if v:
                name_map[str(k)[:6]] = str(v).replace(" ", "")
    pm = pq.read_table(
        ROOT / "sim-portfolio/backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet",
        columns=["stock_code", "stock_name"],
    ).to_pandas()
    for r in pm.drop_duplicates("stock_code").itertuples(index=False):
        if r.stock_name:
            name_map[str(r.stock_code)[:6]] = str(r.stock_name)
    for tk, nm in CANONICAL_LEADERS.items():
        name_map[tk[:6]] = nm
    return name_map


def load_raw_bundle() -> dict:
    p_files = [
        ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet",
        ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet",
    ]
    ts_lo = pa.scalar(pd.Timestamp(WARMUP_START))
    ts_hi = pa.scalar(pd.Timestamp(END_DATE))

    date_set, ticker_set = set(), set()
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["date", "ticker"])
            sub = tbl.filter(pc.and_(pc.greater_equal(tbl["date"], ts_lo), pc.less_equal(tbl["date"], ts_hi)))
            if sub.num_rows > 0:
                date_set.update(pc.strftime(sub["date"], "%Y-%m-%d").to_pylist())
                ticker_set.update(sub["ticker"].to_pylist())
            del tbl, sub
            pa.default_memory_pool().release_unused()

    dates = np.array(sorted(date_set), dtype=object)
    tickers = np.array(sorted(ticker_set), dtype=object)
    T, N = len(dates), len(tickers)
    d2i = {d: i for i, d in enumerate(dates)}
    t2j = {t: j for j, t in enumerate(tickers)}

    O = np.full((T, N), np.nan, dtype=np.float32)
    H = np.full((T, N), np.nan, dtype=np.float32)
    L = np.full((T, N), np.nan, dtype=np.float32)
    C = np.full((T, N), np.nan, dtype=np.float32)
    V = np.full((T, N), np.nan, dtype=np.float32)
    A = np.full((T, N), np.nan, dtype=np.float32)

    cols = ["date", "ticker", "open", "high", "low", "close", "volume", "amount", "qfq_factor"]
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            sub = tbl.filter(
                pc.and_(
                    pc.and_(pc.greater_equal(tbl["date"], ts_lo), pc.less_equal(tbl["date"], ts_hi)),
                    pc.and_(pc.greater(tbl["close"], 0.0), pc.greater(tbl["qfq_factor"], 0.0)),
                )
            )
            del tbl
            if sub.num_rows == 0:
                del sub
                pa.default_memory_pool().release_unused()
                continue
            d_strs = pc.strftime(sub["date"], "%Y-%m-%d").to_pylist()
            tks = sub["ticker"].to_pylist()
            di = np.fromiter((d2i[d] for d in d_strs), dtype=np.int32, count=len(d_strs))
            ti = np.fromiter((t2j[t] for t in tks), dtype=np.int32, count=len(tks))
            q = sub["qfq_factor"].to_numpy(zero_copy_only=False).astype(np.float32)
            O[di, ti] = sub["open"].to_numpy(zero_copy_only=False).astype(np.float32) / q
            H[di, ti] = sub["high"].to_numpy(zero_copy_only=False).astype(np.float32) / q
            L[di, ti] = sub["low"].to_numpy(zero_copy_only=False).astype(np.float32) / q
            C[di, ti] = sub["close"].to_numpy(zero_copy_only=False).astype(np.float32) / q
            V[di, ti] = sub["volume"].to_numpy(zero_copy_only=False).astype(np.float32)
            A[di, ti] = sub["amount"].to_numpy(zero_copy_only=False).astype(np.float32)
            del sub, d_strs, tks, di, ti, q
            pa.default_memory_pool().release_unused()
    gc.collect()

    isST = np.zeros((T, N), dtype=bool)
    fmv = np.full((T, N), np.nan, dtype=np.float32)
    has_isst_row = np.zeros(T, dtype=bool)
    pf_isst = pq.ParquetFile(ROOT / "sim-portfolio/data/a_valuation_isst_pit_2015_2026.parquet")
    s_lo, s_hi = pa.scalar(WARMUP_START), pa.scalar(END_DATE)
    for rg in range(pf_isst.num_row_groups):
        tbl = pf_isst.read_row_group(rg, columns=["date", "ticker", "isST", "float_mv_yi"])
        sub = tbl.filter(pc.and_(pc.greater_equal(tbl["date"], s_lo), pc.less_equal(tbl["date"], s_hi)))
        del tbl
        if sub.num_rows == 0:
            del sub
            pa.default_memory_pool().release_unused()
            continue
        d_strs = sub["date"].to_pylist()
        tks = sub["ticker"].to_pylist()
        st_vals = sub["isST"].to_numpy(zero_copy_only=False)
        fmv_vals = sub["float_mv_yi"].to_numpy(zero_copy_only=False).astype(np.float32)
        kdi, kti, ki = [], [], []
        for idx_r, (d, t) in enumerate(zip(d_strs, tks)):
            i_d = d2i.get(d)
            i_t = t2j.get(t)
            if i_d is not None and i_t is not None:
                kdi.append(i_d)
                kti.append(i_t)
                ki.append(idx_r)
        if ki:
            kdi_a = np.array(kdi, dtype=np.int32)
            kti_a = np.array(kti, dtype=np.int32)
            ki_a = np.array(ki, dtype=np.int32)
            isST[kdi_a, kti_a] = st_vals[ki_a].astype(bool)
            fmv[kdi_a, kti_a] = fmv_vals[ki_a]
            has_isst_row[np.unique(kdi_a)] = True
        del sub, d_strs, tks, st_vals, fmv_vals, kdi, kti, ki
        pa.default_memory_pool().release_unused()
    gc.collect()

    for t in range(1, T):
        if not has_isst_row[t]:
            isST[t] = isST[t - 1]
            ratio = np.where(np.isfinite(C[t]) & np.isfinite(C[t - 1]) & (C[t - 1] > 0), C[t] / C[t - 1], 1.0)
            fmv[t] = np.where(np.isfinite(fmv[t - 1]), fmv[t - 1] * ratio, np.nan)

    sw_df = pq.read_table(
        ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/data_patches/sw_2021_pit_clean.parquet"
    ).to_pandas()
    sw_df = sw_df[sw_df["sw1"].notna()].copy()
    sw_df["end_date"] = sw_df["end_date"].fillna("2099-12-31")
    sw_df = sw_df.sort_values(["code", "start_date"])

    s2_cols = [
        "trade_date", "layer", "ind_name", "parent_sw1", "parent_sw2",
        "n_stocks_amt20_ge2y", "ind_amt_yi", "ind_amt_share",
        "ex_top3_ew_ret_5d", "ex_top3_ew_ret_20d",
        "pct_above_ma20", "new_high_20d_pct", "zt_pct_1d",
        "ind_amt_share_surge_5v60", "ind_amt_surge_20v60",
        "inst_lead_minus_retail_lag_3layer", "retail_lag_pct_rank",
        "ind_rep_crowding_escape_alarm",
    ]
    s2_df = pq.read_table(
        ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet",
        columns=s2_cols,
        filters=[("trade_date", ">=", WARMUP_START), ("trade_date", "<=", END_DATE)],
    ).to_pandas()

    pm_df = pq.read_table(
        ROOT / "sim-portfolio/backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet",
        columns=["pool_type", "pit_avail_date", "stock_code", "n_top_pm_hold"],
    ).to_pandas()
    pm_df = pm_df[pm_df["pool_type"] == "prev_year_top50_pit"].drop(columns=["pool_type"]).copy()

    cb_df = pq.read_table(
        ROOT / "sim-portfolio/data/a_concept_business_pit.parquet",
        columns=["record_type", "pit_avail_date", "code"],
    ).to_pandas()
    cb_df = cb_df[cb_df["record_type"].isin(["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"])].copy()

    with open(ROOT / "sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json") as f:
        ik = json.load(f)
    csi300_raw = ik["sh000300"]

    name_map = load_stock_names()
    pa.default_memory_pool().release_unused()
    gc.collect()
    return {
        "dates": dates, "tickers": tickers,
        "O": O, "H": H, "L": L, "C": C, "V": V, "A": A,
        "isST": isST, "float_mv_yi": fmv,
        "sw_df": sw_df, "s2_df": s2_df, "pm_df": pm_df, "cb_df": cb_df,
        "csi300_raw": csi300_raw, "name_map": name_map,
    }


def load_xueqiu_times_for_codes(codes: set[str]) -> dict[str, list[str]]:
    """Query SQLite xueqiu_posts strictly mode=ro for held 6-digit codes only (< 0.2s)."""
    if not codes or not XQ_DB.exists():
        return {}
    con = sqlite3.connect(f"file:{XQ_DB}?mode=ro", uri=True)
    out: dict[str, list[str]] = {}
    for code in sorted(codes):
        rows = con.execute(
            "SELECT created_time_str FROM xueqiu_posts WHERE symbol = ? AND created_time_str IS NOT NULL ORDER BY created_time_str",
            (code,),
        ).fetchall()
        out[code] = [r[0] for r in rows]
    con.close()
    return out


def run_engine(raw: dict, max_date: str | None = None, compute_eval_outcomes: bool = True) -> dict:
    raw_dates = raw["dates"]
    T = int(np.searchsorted(raw_dates, max_date, side="right")) if max_date is not None else len(raw_dates)
    dates = raw_dates[:T]
    tickers = raw["tickers"]
    N = len(tickers)
    cutoff_str = str(dates[-1])

    O = raw["O"][:T]
    H = raw["H"][:T]
    L = raw["L"][:T]
    C = raw["C"][:T]
    V = raw["V"][:T]
    A = raw["A"][:T]
    isST = raw["isST"][:T]
    fmv = raw["float_mv_yi"][:T]

    valid_c = np.isfinite(C) & (C > 0)
    cum_valid_days = np.cumsum(valid_c.astype(np.int32), axis=0)
    ma20 = rolling_mean(C, 20)
    ma20_slope_5d = ma20 / np.vstack([np.full((5, N), np.nan, dtype=np.float32), ma20[:-5]]) - 1.0
    amt20_yi = rolling_mean(A, 20) / np.float32(1e8)
    vol20 = rolling_mean(V, 20)

    is_bse = np.array([tk[0] in ("4", "8", "9") for tk in tickers], dtype=bool)
    board_20cm = np.array([tk[:3] in ("300", "301", "688", "689") for tk in tickers], dtype=bool)
    board_cx = np.array([tk[:3] in ("300", "301") for tk in tickers], dtype=bool)
    lim_arr = np.where(board_20cm, 0.20, 0.10).astype(np.float32)

    liquid_mask = valid_c & (~isST) & (~is_bse[None, :]) & (cum_valid_days >= 120) & (amt20_yi >= 2.0)
    del cum_valid_days

    C_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), C[:-1]])
    ret_1d = C / C_prev - 1.0
    zt_close = valid_c & (~is_bse[None, :]) & np.isfinite(ret_1d) & (ret_1d >= lim_arr[None, :] - 0.005) & (C >= H * 0.998)
    zt_count = np.sum(zt_close, axis=1)

    ew_r1 = np.nanmean(np.where(liquid_mask & np.isfinite(ret_1d), ret_1d, np.nan), axis=1)
    ew_r1 = np.where(np.isfinite(ew_r1), ew_r1, 0.0)
    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_ma10 = pd.Series(ew_idx).rolling(10).mean().to_numpy()
    ew_ma20 = pd.Series(ew_idx).rolling(20).mean().to_numpy()
    ew_max20 = pd.Series(ew_idx).rolling(20).max().to_numpy()
    ew_r5 = ew_idx / np.maximum(np.roll(ew_idx, 5), 1e-9) - 1.0

    cx_r1 = np.nanmean(np.where((liquid_mask & board_cx[None, :]) & np.isfinite(ret_1d), ret_1d, np.nan), axis=1)
    cx_r1 = np.where(np.isfinite(cx_r1), cx_r1, 0.0)
    cx_idx = np.cumprod(1.0 + cx_r1)
    cx_ma10 = pd.Series(cx_idx).rolling(10).mean().to_numpy()
    cx_ma20 = pd.Series(cx_idx).rolling(20).mean().to_numpy()

    up_ratio = np.nanmean(np.where(liquid_mask & np.isfinite(ret_1d), (ret_1d > 0).astype(np.float32), np.nan), axis=1)
    mkt_a = np.nansum(np.where(liquid_mask, A, 0.0), axis=1)
    mkt_a5 = pd.Series(mkt_a).rolling(5).mean().to_numpy()
    mkt_a20 = pd.Series(mkt_a).rolling(20).mean().to_numpy()
    mkt_amt_ratio = mkt_a5 / np.maximum(mkt_a20, 1.0)
    del mkt_a, mkt_a5, mkt_a20

    cx_r1_w = np.zeros(T, dtype=np.float64)
    for t in range(1, T):
        m = liquid_mask[t] & board_cx & np.isfinite(ret_1d[t]) & np.isfinite(fmv[t - 1]) & (fmv[t - 1] > 0)
        if np.any(m):
            w = fmv[t - 1, m].astype(np.float64)
            cx_r1_w[t] = float(np.sum(w * ret_1d[t, m]) / np.sum(w))
    chinext_arr = np.cumprod(1.0 + cx_r1_w)
    del C_prev
    if not compute_eval_outcomes:
        del ret_1d, vol20
    gc.collect()

    idx_2022 = int(np.searchsorted(dates, EVAL_START))
    triggers = []
    cooldown_until = -1
    for t in range(idx_2022, T):
        if t <= cooldown_until:
            continue
        prior_dd = (ew_idx[t - 1] / max(ew_max20[t - 1], 1e-9) - 1.0) <= -0.025
        cross_ma = (ew_idx[t] > ew_ma10[t]) or (ew_idx[t] > ew_ma20[t])
        cond_rebound = (up_ratio[t] >= 0.72) and (ew_r5[t] >= 0.03) and (prior_dd or cross_ma)
        cond_cx_ign = (
            (cx_idx[t] > cx_ma20[t]) and (cx_idx[t - 1] <= cx_ma20[t - 1])
            and (cx_ma10[t] > cx_ma20[t]) and (mkt_amt_ratio[t] >= 1.10) and (zt_count[t] >= 50)
        )
        cond_ew_ign = (
            (ew_idx[t] > ew_ma20[t]) and (ew_idx[t - 1] <= ew_ma20[t - 1])
            and (ew_ma10[t] > ew_ma20[t]) and (mkt_amt_ratio[t] >= 1.10) and (zt_count[t] >= 50)
        )
        if cond_rebound or cond_cx_ign or cond_ew_ign:
            trig_type = "ReboundThrust" if cond_rebound else ("ChiNext_MA20_Ign" if cond_cx_ign else "EW_MA20_Ign")
            triggers.append({
                "t": int(t), "date": str(dates[t]), "type": trig_type,
                "up_ratio": round(float(up_ratio[t]), 4),
                "ew_ret_5d": round(float(ew_r5[t]), 4),
                "zt_count": int(zt_count[t]),
                "mkt_amt_5v20": round(float(mkt_amt_ratio[t]), 4),
            })
            cooldown_until = t + 15

    # Causal PIT Industry Mats
    code_to_j: dict[str, list[int]] = {}
    for j, tk in enumerate(tickers):
        code_to_j.setdefault(tk[:6], []).append(j)
    sw_sub = raw["sw_df"][raw["sw_df"]["start_date"] <= cutoff_str]
    sw1_list = sorted(sw_sub["sw1"].dropna().unique().tolist())
    sw2_list = sorted(sw_sub["sw2"].dropna().unique().tolist())
    sw3_list = sorted(sw_sub["sw3"].dropna().unique().tolist())
    sw1_map = {v: i for i, v in enumerate(sw1_list)}
    sw2_map = {v: i for i, v in enumerate(sw2_list)}
    sw3_map = {v: i for i, v in enumerate(sw3_list)}

    sw1_mat = np.full((T, N), -1, dtype=np.int16)
    sw2_mat = np.full((T, N), -1, dtype=np.int16)
    sw3_mat = np.full((T, N), -1, dtype=np.int16)
    sw2_parent_sw1: dict[int, int] = {}
    sw3_parent_sw1: dict[int, int] = {}

    for r in sw_sub.itertuples(index=False):
        js = code_to_j.get(r.code)
        if not js:
            continue
        s = int(np.searchsorted(dates, r.start_date, side="left"))
        e = int(np.searchsorted(dates, r.end_date, side="right"))
        if e <= 0 or s >= T or s >= e:
            continue
        i1 = sw1_map.get(r.sw1, -1)
        i2 = sw2_map.get(r.sw2, -1) if pd.notna(r.sw2) else -1
        i3 = sw3_map.get(r.sw3, -1) if pd.notna(r.sw3) else -1
        if i2 >= 0 and i1 >= 0:
            sw2_parent_sw1[i2] = i1
        if i3 >= 0 and i1 >= 0:
            sw3_parent_sw1[i3] = i1
        for j in js:
            if i1 >= 0:
                sw1_mat[s:e, j] = i1
            if i2 >= 0:
                sw2_mat[s:e, j] = i2
            if i3 >= 0:
                sw3_mat[s:e, j] = i3

    s2_sub = raw["s2_df"][raw["s2_df"]["trade_date"] <= cutoff_str]
    s2_max_date = str(s2_sub["trade_date"].max()) if len(s2_sub) > 0 else ""

    def build_layer_dict(layer_name: str, ind_list: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        sub = s2_sub[s2_sub["layer"] == layer_name]
        idx_map = {nm: i for i, nm in enumerate(ind_list)}
        K = len(ind_list)
        feat_names = [
            "n_stocks_amt20_ge2y", "ind_amt_yi", "ind_amt_share",
            "ex_top3_ew_ret_5d", "ex_top3_ew_ret_20d",
            "pct_above_ma20", "new_high_20d_pct", "zt_pct_1d",
            "ind_amt_share_surge_5v60", "ind_amt_surge_20v60",
            "inst_lead_minus_retail_lag_3layer", "retail_lag_pct_rank",
            "ind_rep_crowding_escape_alarm",
        ]
        mats = {c: np.full((T, K), np.nan, dtype=np.float32) for c in feat_names}
        has_row = np.zeros(T, dtype=bool)
        if len(sub) > 0:
            di = np.searchsorted(dates, sub["trade_date"].to_numpy())
            ii = np.array([idx_map.get(x, -1) for x in sub["ind_name"].to_numpy()], dtype=np.int32)
            ok = (di < T) & (ii >= 0) & (dates[np.minimum(di, T - 1)] == sub["trade_date"].to_numpy())
            di_ok, ii_ok = di[ok], ii[ok]
            for c in feat_names:
                mats[c][di_ok, ii_ok] = sub[c].to_numpy(dtype=np.float32)[ok]
            has_row[np.unique(di_ok)] = True
        return mats, has_row

    sw2_mats, sw2_has_row = build_layer_dict("SW2", sw2_list)
    sw3_mats, sw3_has_row = build_layer_dict("SW3", sw3_list)
    del s2_sub

    pm_sub = raw["pm_df"][raw["pm_df"]["pit_avail_date"] <= cutoff_str]
    pm_dates = sorted(pm_sub["pit_avail_date"].unique().tolist())
    pm_snap: dict[str, dict[str, int]] = {}
    for d, g in pm_sub.groupby("pit_avail_date"):
        pm_snap[d] = {r.stock_code: int(r.n_top_pm_hold) for r in g.itertuples(index=False)}

    cb_sub = raw["cb_df"][raw["cb_df"]["pit_avail_date"] <= cutoff_str].sort_values(["code", "pit_avail_date"])
    kpl_by_code: dict[str, np.ndarray] = {}
    for code, g in cb_sub.groupby("code", sort=False):
        kpl_by_code[code] = g["pit_avail_date"].to_numpy()

    eval_days_set = {tr["t"] for tr in triggers}
    for d_sp in SPOTLIGHT_DATES:
        if d_sp <= cutoff_str:
            ti = int(np.searchsorted(dates, d_sp, side="left"))
            if ti < T and str(dates[ti]) == d_sp:
                eval_days_set.add(ti)

    def nanmean_col(arr2d: np.ndarray, min_p: int) -> np.ndarray:
        fin = np.isfinite(arr2d)
        cnt = np.sum(fin, axis=0)
        s = np.sum(np.where(fin, arr2d, 0.0), axis=0, dtype=np.float64)
        out = np.full(arr2d.shape[1], np.nan, dtype=np.float32)
        ok = cnt >= min_p
        out[ok] = (s[ok] / cnt[ok]).astype(np.float32)
        return out

    def score_day(t: int) -> dict:
        d0 = str(dates[t])
        d_60_lo = str(dates[max(0, t - 59)])

        c_t = C[t]
        c_prev_t = C[t - 1]
        fmv_t = fmv[t]
        a20_t = amt20_yi[t]

        ow_t = (
            valid_c[t] & np.isfinite(H[t]) & np.isfinite(L[t])
            & (np.abs(H[t] - L[t]) <= 1e-4 * np.maximum(c_t, 1e-6))
            & np.isfinite(c_prev_t) & (c_t >= c_prev_t * (1.0 + lim_arr - 0.002))
        )
        if t + 1 < T:
            o_next_ok_t = np.isfinite(O[t + 1]) & (O[t + 1] > 0)
            ow_next_t = (
                np.isfinite(H[t + 1]) & np.isfinite(L[t + 1]) & np.isfinite(O[t + 1])
                & (np.abs(H[t + 1] - L[t + 1]) <= 1e-4 * np.maximum(c_t, 1e-6))
                & (O[t + 1] >= c_t * (1.0 + lim_arr - 0.002))
            )
        else:
            o_next_ok_t = np.ones(N, dtype=bool)
            ow_next_t = np.zeros(N, dtype=bool)

        ret_5d_t = c_t / C[t - 5] - 1.0
        ret_20d_t = c_t / C[t - 20] - 1.0
        ret_60d_t = c_t / C[max(0, t - 60)] - 1.0

        a5_vec = np.nansum(A[max(0, t - 4):t + 1], axis=0)
        a20_vec = np.nansum(A[max(0, t - 19):t + 1], axis=0)
        a60_vec = np.nansum(A[max(0, t - 59):t + 1], axis=0)
        amt5_m = nanmean_col(A[max(0, t - 4):t + 1], 4)
        amt20_m = nanmean_col(A[max(0, t - 19):t + 1], 15)
        amt_surge_5v20_t = amt5_m / np.maximum(amt20_m, 1.0)

        vol5_m = nanmean_col(V[max(0, t - 4):t + 1], 4)
        vol20_m = nanmean_col(V[max(0, t - 19):t + 1], 15)
        vol_ratio_5v20_t = vol5_m / np.maximum(vol20_m, 1.0)

        ma10_t = nanmean_col(C[max(0, t - 9):t + 1], 7)
        ma10_t5 = nanmean_col(C[max(0, t - 14):max(0, t - 4)], 7)
        ma10_slope_5d_t = ma10_t / ma10_t5 - 1.0

        h20_t = np.nanmax(H[max(0, t - 19):t + 1], axis=0)
        h60_t = np.nanmax(H[max(0, t - 59):t + 1], axis=0)
        h120_t = np.nanmax(H[max(0, t - 119):t + 1], axis=0)
        l120_t = np.nanmin(L[max(0, t - 119):t + 1], axis=0)
        dist_high_60d_t = c_t / np.maximum(h60_t, 1e-6) - 1.0
        pos_120d_t = (c_t - l120_t) / np.maximum(h120_t - l120_t, 1e-6)
        above_ma20_t = c_t > ma20[t]
        near_hi20_t = c_t >= 0.98 * np.maximum(h20_t, 1e-6)

        lo250 = max(0, t - 249)
        hs250 = H[lo250:t + 1]
        ls250 = L[lo250:t + 1]
        cnt250 = np.sum(np.isfinite(hs250) & np.isfinite(ls250), axis=0)
        ok250 = cnt250 >= 120
        max_dd_250d_t = np.full(N, np.nan, dtype=np.float32)
        if np.any(ok250):
            hs_ok = np.where(np.isfinite(hs250[:, ok250]), hs250[:, ok250], -1.0)
            ls_ok = np.where(np.isfinite(ls250[:, ok250]), ls250[:, ok250], np.inf)
            run_pk = np.maximum.accumulate(hs_ok, axis=0)
            dd = np.where(run_pk > 0, 1.0 - ls_ok / np.maximum(run_pk, 1e-6), np.nan)
            max_dd_250d_t[ok250] = np.nanmax(dd, axis=0).astype(np.float32)

        h_20 = H[t - 19:t + 1]
        l_20 = L[t - 19:t + 1]
        c_p20 = C[t - 20:t]
        c_20 = C[t - 19:t + 1]
        amp_20d_t = nanmean_col((h_20 - l_20) / np.maximum(c_p20, 1e-6), 15)
        r1_20 = c_20 / c_p20 - 1.0
        up5pct_days_20d_t = np.sum(np.isfinite(r1_20) & (r1_20 >= 0.05), axis=0).astype(np.float32)

        rs_t = rank_pct_1d(ret_20d_t, valid_c[t])
        ret_20d_prev = C[t - 20] / C[t - 40] - 1.0
        rs_t20 = rank_pct_1d(ret_20d_prev, valid_c[t - 20])
        delta20_rs_t = rs_t - rs_t20

        pm_pos = int(np.searchsorted(pm_dates, d0, side="right")) - 1
        pm_dict = pm_snap[pm_dates[pm_pos]] if pm_pos >= 0 else {}
        pm_hold_arr = np.zeros(N, dtype=np.int32)
        for j, tk in enumerate(tickers):
            c6 = tk[:6]
            if c6 in pm_dict:
                pm_hold_arr[j] = pm_dict[c6]

        liq_t = liquid_mask[t]
        base_elig = (
            liq_t & (~ow_t) & (~ow_next_t) & o_next_ok_t
            & np.isfinite(fmv_t) & np.isfinite(ret_5d_t) & np.isfinite(ret_20d_t)
            & np.isfinite(ma20[t]) & np.isfinite(ma10_slope_5d_t)
            & np.isfinite(pos_120d_t) & np.isfinite(dist_high_60d_t)
            & np.isfinite(max_dd_250d_t) & np.isfinite(vol_ratio_5v20_t)
            & np.isfinite(amt_surge_5v20_t) & np.isfinite(delta20_rs_t) & np.isfinite(amp_20d_t)
        )
        elig_unlocked_t = base_elig
        elig_orig_t = base_elig & (pm_hold_arr < 6)
        if np.sum(elig_unlocked_t) < 10:
            return {"date": d0, "t": t, "picks": {}}

        # --- Original Capped Control Score (exact replica of B1_SkipSW1_SW2Top1) ---
        log_fmv = np.log(np.maximum(fmv_t, 1.0))
        s_fmv = np.where(
            (fmv_t >= 20.0) & (fmv_t <= 400.0),
            np.maximum(0.0, 1.0 - 0.55 * np.abs(log_fmv - np.log(65.0)) / np.log(6.0)),
            np.where(fmv_t > 400.0, -0.35, -0.20),
        ).astype(np.float32)
        s_amt = np.where(
            a20_t <= 12.0,
            1.0 - 0.15 * np.maximum(0.0, a20_t - 2.5) / 9.5,
            np.maximum(0.0, 0.85 - (a20_t - 12.0) / 35.0),
        ).astype(np.float32)
        p_chip = 0.55 * s_fmv + 0.45 * s_amt
        p_wash = np.where(
            (max_dd_250d_t >= 0.20) & (max_dd_250d_t <= 0.55),
            1.0 - 0.35 * np.abs(max_dd_250d_t - 0.35) / 0.20,
            np.where(
                max_dd_250d_t < 0.20,
                np.maximum(0.1, 0.2 + 0.5 * (max_dd_250d_t - 0.08) / 0.12),
                np.maximum(0.15, 0.7 - (max_dd_250d_t - 0.55) / 0.30),
            ),
        ).astype(np.float32)
        r_vr_o = rank_pct_1d(vol_ratio_5v20_t, elig_orig_t)
        r_as_o = rank_pct_1d(amt_surge_5v20_t, elig_orig_t)
        r_rsl_o = rank_pct_1d(rs_t, elig_orig_t)
        r_drs_o = rank_pct_1d(delta20_rs_t, elig_orig_t)
        r_amp_o = rank_pct_1d(amp_20d_t, elig_orig_t)
        r_u5_o = rank_pct_1d(up5pct_days_20d_t, elig_orig_t)
        kpl_bonus = np.zeros(N, dtype=np.float32)
        for j in np.where(elig_unlocked_t)[0]:
            k_arr = kpl_by_code.get(tickers[j][:6])
            if k_arr is not None:
                if np.searchsorted(k_arr, d0, side="right") > np.searchsorted(k_arr, d_60_lo, side="left"):
                    kpl_bonus[j] = 0.06
        p_ign_o = (r_vr_o + r_as_o + 0.5 * (r_rsl_o + r_drs_o) + r_amp_o + r_u5_o) / 5.0 + kpl_bonus
        s_pos_o = np.where(
            (pos_120d_t >= 0.50) & (pos_120d_t <= 0.85),
            1.0 - 0.25 * np.abs(pos_120d_t - 0.72) / 0.22,
            np.where(
                pos_120d_t < 0.50,
                np.maximum(0.1, 0.2 + 0.65 * (pos_120d_t - 0.20) / 0.30),
                np.where(pos_120d_t <= 0.92, 0.55, -0.50),
            ),
        ).astype(np.float32)
        s_dh60_o = np.where(
            (dist_high_60d_t >= -0.15) & (dist_high_60d_t <= -0.02),
            1.0 - 0.25 * np.abs(dist_high_60d_t + 0.07) / 0.08,
            np.where(dist_high_60d_t > -0.02, 0.55, np.maximum(0.1, 0.8 + (dist_high_60d_t + 0.15) * 3.0)),
        ).astype(np.float32)
        s_tr = 0.5 * above_ma20_t.astype(np.float32) + 0.5 * (ma10_slope_5d_t > 0).astype(np.float32)
        p_pos_o = 0.45 * s_pos_o + 0.30 * s_dh60_o + 0.25 * s_tr
        p_pos_o = np.where(pos_120d_t > 0.92, p_pos_o - 0.25, p_pos_o)
        p_pos_o = np.where(~above_ma20_t, p_pos_o - 0.20, p_pos_o)
        score_orig_control = 0.25 * p_chip + 0.20 * p_wash + 0.30 * p_ign_o + 0.25 * p_pos_o

        # --- Unlocked Selectors (computed inside target bucket mask!) ---
        def score_unlocked_ign(bucket_mask: np.ndarray) -> np.ndarray:
            m = elig_unlocked_t & bucket_mask
            sc = np.full(N, np.nan, dtype=np.float32)
            if not np.any(m):
                return sc
            a_sc = 0.5 * rank_pct_1d(ret_20d_t, m) + 0.5 * rank_pct_1d(ret_5d_t, m)
            b_sc = 0.5 * rank_pct_1d(vol_ratio_5v20_t, m) + 0.5 * rank_pct_1d(amt_surge_5v20_t, m)
            c_sc = 0.5 * rank_pct_1d(amp_20d_t, m) + 0.5 * rank_pct_1d(up5pct_days_20d_t, m)
            pos_sweet = np.where(
                (pos_120d_t >= 0.45) & (pos_120d_t <= 0.95),
                1.0,
                np.where(
                    pos_120d_t < 0.45,
                    np.maximum(0.1, pos_120d_t / 0.45),
                    np.where(pos_120d_t <= 0.98, 0.35, -0.60),
                ),
            ).astype(np.float32)
            d_sc = 0.30 * above_ma20_t.astype(np.float32) + 0.30 * (ma10_slope_5d_t > 0).astype(np.float32) + 0.40 * pos_sweet
            crowd_pen = np.where(pm_hold_arr > 15, -0.08 * np.minimum(1.0, (pm_hold_arr - 15.0) / 15.0), 0.0).astype(np.float32)
            val = 0.25 * (a_sc + b_sc + c_sc + d_sc) + crowd_pen
            sc[m] = val[m]
            return sc

        def score_core_dragon(bucket_mask: np.ndarray) -> np.ndarray:
            m = elig_unlocked_t & bucket_mask
            sc = np.full(N, np.nan, dtype=np.float32)
            if not np.any(m):
                return sc
            r_rs20 = rank_pct_1d(ret_20d_t, m)
            r_amt20 = rank_pct_1d(a20_t, m)
            r_vr = rank_pct_1d(vol_ratio_5v20_t, m)
            r_el = 0.5 * rank_pct_1d(amp_20d_t, m) + 0.5 * board_20cm.astype(np.float32)
            r_tr = 0.5 * above_ma20_t.astype(np.float32) + 0.5 * (ma10_slope_5d_t > 0).astype(np.float32)
            val = 0.30 * r_rs20 + 0.25 * r_amt20 + 0.20 * r_vr + 0.15 * r_el + 0.10 * r_tr
            sc[m] = val[m]
            return sc

        # --- SW2 / SW3 Scores + Capacity Metrics ---
        def get_layer_scores_and_cap(ind_mat_t: np.ndarray, ind_list: list[str],
                                     mats: dict[str, np.ndarray], has_row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            K = len(ind_list)
            amp_ind = np.full(K, np.nan, dtype=np.float32)
            has_elig_un = np.zeros(K, dtype=bool)
            for k in range(K):
                m_liq_k = liq_t & (ind_mat_t == k)
                if np.any(m_liq_k):
                    amp_ind[k] = float(np.nanmean(amp_20d_t[m_liq_k]))
                if np.any(elig_unlocked_t & (ind_mat_t == k)):
                    has_elig_un[k] = True

            if has_row[t]:
                n_liq_k = mats["n_stocks_amt20_ge2y"][t]
                ind_amt_yi_k = mats["ind_amt_yi"][t]
                ind_amt_sh_k = mats["ind_amt_share"][t]
                r5_k = mats["ex_top3_ew_ret_5d"][t]
                r20_k = mats["ex_top3_ew_ret_20d"][t]
                ma20_k = mats["pct_above_ma20"][t]
                nh20_k = mats["new_high_20d_pct"][t]
                zt_k = mats["zt_pct_1d"][t]
                as5v60_k = mats["ind_amt_share_surge_5v60"][t]
                a20v60_k = mats["ind_amt_surge_20v60"][t]
                imr_k = mats["inst_lead_minus_retail_lag_3layer"][t]
                esc_k = mats["ind_rep_crowding_escape_alarm"][t]
            else:
                t_prev = max(0, t - 1)
                while t_prev > 0 and not has_row[t_prev]:
                    t_prev -= 1
                imr_k = mats["inst_lead_minus_retail_lag_3layer"][t_prev]
                esc_k = mats["ind_rep_crowding_escape_alarm"][t_prev]
                n_liq_k = np.zeros(K, dtype=np.float32)
                ind_amt_yi_k = np.zeros(K, dtype=np.float32)
                ind_amt_sh_k = np.zeros(K, dtype=np.float32)
                r5_k = np.full(K, np.nan, dtype=np.float32)
                r20_k = np.full(K, np.nan, dtype=np.float32)
                ma20_k = np.full(K, np.nan, dtype=np.float32)
                nh20_k = np.full(K, np.nan, dtype=np.float32)
                zt_k = np.full(K, np.nan, dtype=np.float32)
                as5v60_k = np.full(K, np.nan, dtype=np.float32)
                a20v60_k = np.full(K, np.nan, dtype=np.float32)
                mkt_a1_t = float(np.nansum(A[t, valid_c[t]]))
                mkt_a5_t = float(np.sum(a5_vec[liq_t]))
                mkt_a60_t = float(np.sum(a60_vec[liq_t]))
                for k in range(K):
                    js_k = np.where(liq_t & (ind_mat_t == k))[0]
                    n_k = len(js_k)
                    n_liq_k[k] = float(n_k)
                    a1_k = float(np.nansum(A[t, valid_c[t] & (ind_mat_t == k)]))
                    ind_amt_yi_k[k] = a1_k / 1e8
                    ind_amt_sh_k[k] = a1_k / max(mkt_a1_t, 1.0)
                    if n_k == 0:
                        continue
                    fmv_k = fmv_t[js_k]
                    if n_k > 4:
                        ord_mv = np.argsort(np.where(np.isfinite(fmv_k), fmv_k, -1.0))
                        ex3 = js_k[ord_mv[:-3]]
                    else:
                        ex3 = js_k
                    r5_k[k] = float(np.nanmean(ret_5d_t[ex3]))
                    r20_k[k] = float(np.nanmean(ret_20d_t[ex3]))
                    ma20_k[k] = float(np.mean(above_ma20_t[js_k]))
                    nh20_k[k] = float(np.mean(near_hi20_t[js_k]))
                    zt_k[k] = float(np.mean(zt_close[t, js_k]))
                    s_a5 = float(np.sum(a5_vec[js_k]))
                    s_a20 = float(np.sum(a20_vec[js_k]))
                    s_a60 = float(np.sum(a60_vec[js_k]))
                    sh5 = s_a5 / max(mkt_a5_t, 1.0)
                    sh60 = s_a60 / max(mkt_a60_t, 1.0)
                    as5v60_k[k] = sh5 / max(sh60, 1e-9)
                    a20v60_k[k] = (s_a20 / 20.0) / max(s_a60 / 60.0, 1.0)

            valid_k = (n_liq_k >= 3) & has_elig_un & np.isfinite(r5_k) & np.isfinite(r20_k)
            rk_r5 = rank_pct_1d(r5_k, valid_k)
            rk_r20 = rank_pct_1d(r20_k, valid_k)
            rk_br = 0.5 * rank_pct_1d(ma20_k, valid_k) + 0.5 * rank_pct_1d(nh20_k, valid_k)
            rk_amt = 0.5 * rank_pct_1d(as5v60_k, valid_k) + 0.5 * rank_pct_1d(a20v60_k, valid_k)
            rk_el = 0.5 * rank_pct_1d(zt_k, valid_k) + 0.5 * rank_pct_1d(amp_ind, valid_k)
            imr_safe = np.where(np.isfinite(imr_k), imr_k, 0.0).astype(np.float32)
            rk_inst = rank_pct_1d(imr_safe, valid_k)
            esc_pen = np.where(np.nan_to_num(esc_k, nan=0.0) == 1.0, 0.15, 0.0).astype(np.float32)
            deadwood_pen = np.where(np.nan_to_num(rk_el, nan=0.0) < 0.25, 0.25, 0.0).astype(np.float32)
            score_k = (rk_r5 + rk_r20 + rk_br + rk_amt + rk_el + rk_inst) / 6.0 - esc_pen - deadwood_pen
            return np.where(valid_k, score_k, np.nan), n_liq_k, ind_amt_yi_k, ind_amt_sh_k

        sw2_t, sw3_t, sw1_t = sw2_mat[t], sw3_mat[t], sw1_mat[t]
        score_sw2, sw2_nliq, sw2_amtyi, sw2_amtsh = get_layer_scores_and_cap(sw2_t, sw2_list, sw2_mats, sw2_has_row)
        score_sw3, sw3_nliq, sw3_amtyi, sw3_amtsh = get_layer_scores_and_cap(sw3_t, sw3_list, sw3_mats, sw3_has_row)

        # SW2 Capacity Gates
        sw2_gate15 = np.isfinite(score_sw2) & (sw2_amtsh >= 0.015) & (sw2_nliq >= 8)
        sw2_top20_idx = set(sorted([k for k in range(len(sw2_list)) if np.isfinite(sw2_amtyi[k])], key=lambda k: -float(sw2_amtyi[k]))[:20])
        sw2_gate_top20 = np.array([np.isfinite(score_sw2[k]) and (k in sw2_top20_idx) and (sw2_nliq[k] >= 8) for k in range(len(sw2_list))], dtype=bool)

        # SW3 Capacity Gates
        sw3_top30_idx = set(sorted([k for k in range(len(sw3_list)) if np.isfinite(sw3_amtyi[k])], key=lambda k: -float(sw3_amtyi[k]))[:30])
        sw3_gate_top30 = np.array([np.isfinite(score_sw3[k]) and (k in sw3_top30_idx) and (sw3_nliq[k] >= 5) for k in range(len(sw3_list))], dtype=bool)

        # SW1 Score + Capacity Gate (amt_share >= 0.05)
        K1 = len(sw1_list)
        s1_r5 = np.full(K1, np.nan, dtype=np.float32)
        s1_r20 = np.full(K1, np.nan, dtype=np.float32)
        s1_ma20 = np.full(K1, np.nan, dtype=np.float32)
        s1_nh20 = np.full(K1, np.nan, dtype=np.float32)
        s1_as5v60 = np.full(K1, np.nan, dtype=np.float32)
        s1_amp = np.full(K1, np.nan, dtype=np.float32)
        s1_u5 = np.full(K1, np.nan, dtype=np.float32)
        s1_imr = np.full(K1, np.nan, dtype=np.float32)
        s1_amtsh = np.zeros(K1, dtype=np.float32)
        valid_sw1 = np.zeros(K1, dtype=bool)

        mkt_a1_all = float(np.nansum(A[t, valid_c[t]]))
        mkt_a5_t = float(np.sum(a5_vec[liq_t]))
        mkt_a60_t = float(np.sum(a60_vec[liq_t]))
        t_s2_use = t if sw2_has_row[t] else max(0, t - 1)
        while t_s2_use > 0 and not sw2_has_row[t_s2_use]:
            t_s2_use -= 1
        sw2_imr_use = sw2_mats["inst_lead_minus_retail_lag_3layer"][t_s2_use]

        for k1 in range(K1):
            s1_amtsh[k1] = float(np.nansum(A[t, valid_c[t] & (sw1_t == k1)])) / max(mkt_a1_all, 1.0)
            js_1 = np.where(liq_t & (sw1_t == k1))[0]
            if len(js_1) < 5:
                continue
            if not any(sw2_gate15[k2] and sw2_parent_sw1.get(k2) == k1 for k2 in range(len(sw2_list))):
                continue
            fmv_1 = fmv_t[js_1]
            ord_mv = np.argsort(np.where(np.isfinite(fmv_1), fmv_1, -1.0))
            ex3 = js_1[ord_mv[:-3]] if len(js_1) > 5 else js_1
            s1_r5[k1] = float(np.nanmean(ret_5d_t[ex3]))
            s1_r20[k1] = float(np.nanmean(ret_20d_t[ex3]))
            s1_ma20[k1] = float(np.mean(above_ma20_t[js_1]))
            s1_nh20[k1] = float(np.mean(near_hi20_t[js_1]))
            sh5 = float(np.sum(a5_vec[js_1])) / max(mkt_a5_t, 1.0)
            sh60 = float(np.sum(a60_vec[js_1])) / max(mkt_a60_t, 1.0)
            s1_as5v60[k1] = sh5 / max(sh60, 1e-9)
            s1_amp[k1] = float(np.nanmean(amp_20d_t[js_1]))
            s1_u5[k1] = float(np.nanmean(up5pct_days_20d_t[js_1] / 20.0))
            child_imrs = [float(sw2_imr_use[k2]) for k2 in range(len(sw2_list)) if sw2_parent_sw1.get(k2) == k1 and np.isfinite(sw2_imr_use[k2])]
            s1_imr[k1] = float(np.mean(child_imrs)) if child_imrs else 0.0
            valid_sw1[k1] = True

        rk1_el = 0.5 * rank_pct_1d(s1_amp, valid_sw1) + 0.5 * rank_pct_1d(s1_u5, valid_sw1)
        dead1_pen = np.where(np.nan_to_num(rk1_el, nan=0.0) < 0.25, 0.25, 0.0).astype(np.float32)
        score_sw1 = (
            rank_pct_1d(s1_r5, valid_sw1)
            + rank_pct_1d(s1_r20, valid_sw1)
            + (0.5 * rank_pct_1d(s1_ma20, valid_sw1) + 0.5 * rank_pct_1d(s1_nh20, valid_sw1))
            + rank_pct_1d(s1_as5v60, valid_sw1)
            + rk1_el
            + rank_pct_1d(s1_imr, valid_sw1)
        ) / 6.0 - dead1_pen

        sw2_uncapped_ranked = sorted([k for k in range(len(sw2_list)) if np.isfinite(score_sw2[k]) and np.any(elig_orig_t & (sw2_t == k))], key=lambda k: (-float(score_sw2[k]), sw2_list[k]))
        sw2_cap15_ranked = sorted([k for k in range(len(sw2_list)) if sw2_gate15[k]], key=lambda k: (-float(score_sw2[k]), sw2_list[k]))
        sw2_cap20_ranked = sorted([k for k in range(len(sw2_list)) if sw2_gate_top20[k]], key=lambda k: (-float(score_sw2[k]), sw2_list[k]))
        sw3_cap30_ranked = sorted([k for k in range(len(sw3_list)) if sw3_gate_top30[k]], key=lambda k: (-float(score_sw3[k]), sw3_list[k]))
        sw1_cap05_ranked = sorted([k for k in range(K1) if valid_sw1[k] and np.isfinite(score_sw1[k]) and (s1_amtsh[k] >= 0.05)], key=lambda k: (-float(score_sw1[k]), sw1_list[k]))

        def pick_from_mask(mask_pool: np.ndarray, score_vec: np.ndarray, top_k: int = 3) -> list[dict]:
            cand_js = np.where(mask_pool & np.isfinite(score_vec))[0]
            if len(cand_js) == 0:
                return []
            cand_sorted = sorted(cand_js.tolist(), key=lambda j: (-float(score_vec[j]), str(tickers[j])))[:top_k]
            out_list = []
            for j in cand_sorted:
                tk = str(tickers[j])
                i1, i2, i3 = int(sw1_t[j]), int(sw2_t[j]), int(sw3_t[j])
                out_list.append({
                    "j": int(j),
                    "ticker": tk,
                    "name": raw["name_map"].get(tk[:6], tk[:6]),
                    "score": round(float(score_vec[j]), 5),
                    "sw1": sw1_list[i1] if i1 >= 0 else None,
                    "sw2": sw2_list[i2] if i2 >= 0 else None,
                    "sw3": sw3_list[i3] if i3 >= 0 else None,
                    "float_mv_yi": round(float(fmv_t[j]), 1),
                    "amt20_yi": round(float(a20_t[j]), 2),
                    "ret_20d": round(float(ret_20d_t[j]), 4),
                    "ret_60d": round(float(ret_60d_t[j]), 4) if np.isfinite(ret_60d_t[j]) else None,
                    "n_top_pm_hold": int(pm_hold_arr[j]),
                })
            return out_list

        picks = {}
        # 1. B1_Cap15_SW2Top1_UnlockedIgn
        if sw2_cap15_ranked:
            k2 = sw2_cap15_ranked[0]
            m = sw2_t == k2
            picks["B1_Cap15_SW2Top1_UnlockedIgn"] = {
                "top_sw1": [], "top_sub": [sw2_list[k2]],
                "top3_stocks": pick_from_mask(elig_unlocked_t & m, score_unlocked_ign(m), 3),
            }
        # 2. B1_CapTop20_SW2Top1_UnlockedIgn
        if sw2_cap20_ranked:
            k2 = sw2_cap20_ranked[0]
            m = sw2_t == k2
            picks["B1_CapTop20_SW2Top1_UnlockedIgn"] = {
                "top_sw1": [], "top_sub": [sw2_list[k2]],
                "top3_stocks": pick_from_mask(elig_unlocked_t & m, score_unlocked_ign(m), 3),
            }
        # 3. B1_Cap15_SW2Top1_CoreDragon
        if sw2_cap15_ranked:
            k2 = sw2_cap15_ranked[0]
            m = sw2_t == k2
            picks["B1_Cap15_SW2Top1_CoreDragon"] = {
                "top_sw1": [], "top_sub": [sw2_list[k2]],
                "top3_stocks": pick_from_mask(elig_unlocked_t & m, score_core_dragon(m), 3),
            }
        # 4. B1_CapTop20_SW2Top2_CoreDragon
        if sw2_cap20_ranked:
            k2s = sw2_cap20_ranked[:2]
            m = np.isin(sw2_t, k2s)
            picks["B1_CapTop20_SW2Top2_CoreDragon"] = {
                "top_sw1": [], "top_sub": [sw2_list[k] for k in k2s],
                "top3_stocks": pick_from_mask(elig_unlocked_t & m, score_core_dragon(m), 3),
            }
        # 5. B2_CapTop30_SW3Top2_CoreDragon
        if sw3_cap30_ranked:
            k3s = sw3_cap30_ranked[:2]
            m = np.isin(sw3_t, k3s)
            picks["B2_CapTop30_SW3Top2_CoreDragon"] = {
                "top_sw1": [], "top_sub": [sw3_list[k] for k in k3s],
                "top3_stocks": pick_from_mask(elig_unlocked_t & m, score_core_dragon(m), 3),
            }
        # 6. A1_CapGated_SW1_SW2_CoreDragon
        if sw1_cap05_ranked:
            k1 = sw1_cap05_ranked[0]
            sw2_in_k1 = [k2 for k2 in sw2_cap15_ranked if sw2_parent_sw1.get(k2) == k1]
            if sw2_in_k1:
                k2 = sw2_in_k1[0]
                m = sw2_t == k2
                picks["A1_CapGated_SW1_SW2_CoreDragon"] = {
                    "top_sw1": [sw1_list[k1]], "top_sub": [sw2_list[k2]],
                    "top3_stocks": pick_from_mask(elig_unlocked_t & m, score_core_dragon(m), 3),
                }
        # 7. B1_Orig_Uncapped_Control
        if sw2_uncapped_ranked:
            k2 = sw2_uncapped_ranked[0]
            picks["B1_Orig_Uncapped_Control"] = {
                "top_sw1": [], "top_sub": [sw2_list[k2]],
                "top3_stocks": pick_from_mask(elig_orig_t & (sw2_t == k2), score_orig_control, 3),
            }

        return {
            "date": d0, "t": int(t),
            "sw2_cap15_top5": [{"sw2": sw2_list[k], "score": round(float(score_sw2[k]), 4), "amt_sh": round(float(sw2_amtsh[k]), 4)} for k in sw2_cap15_ranked[:5]],
            "picks": picks,
        }

    day_results = {}
    for t_eval in sorted(eval_days_set):
        day_results[int(t_eval)] = score_day(int(t_eval))

    out = {
        "cutoff_date": cutoff_str,
        "s2_max_date_used": s2_max_date,
        "T": T, "N": N,
        "dates": dates,
        "triggers": triggers,
        "day_results": day_results,
    }

    if not compute_eval_outcomes:
        del amt20_yi, zt_close, liquid_mask, sw1_mat, sw2_mat, sw3_mat, sw2_mats, sw3_mats, ma20, ma20_slope_5d
        gc.collect()
        return out

    # Precompute SW2 retail crowding & escape alarm lookup for ClimaxTrim (causal <= t)
    sw2_retail_rank = sw2_mats["retail_lag_pct_rank"]
    sw2_esc_alarm = sw2_mats["ind_rep_crowding_escape_alarm"]
    # Forward-fill trailing day if sw2_has_row[t] is False (e.g. 2026-11-27)
    for t in range(1, T):
        if not sw2_has_row[t]:
            sw2_retail_rank[t] = sw2_retail_rank[t - 1]
            sw2_esc_alarm[t] = sw2_esc_alarm[t - 1]

    # Collect all candidate held codes across all variants to batch-query Xueqiu SQLite once (< 0.2s)
    held_codes = set()
    for t_ev, dr in day_results.items():
        for vname, vp in dr["picks"].items():
            if vp and vp["top3_stocks"]:
                held_codes.add(vp["top3_stocks"][0]["ticker"][:6])
    xq_times = load_xueqiu_times_for_codes(held_codes)

    def xueqiu_spike_at(code6: str, date_str: str, d5_lo_str: str, d60_lo_str: str) -> bool:
        ts = xq_times.get(code6)
        if not ts:
            return False
        hi_s = f"{date_str} 15:00:00"
        lo5_s = f"{d5_lo_str} 00:00:00"
        lo60_s = f"{d60_lo_str} 00:00:00"
        i_hi = bisect.bisect_right(ts, hi_s)
        i_lo5 = bisect.bisect_left(ts, lo5_s)
        i_lo60 = bisect.bisect_left(ts, lo60_s)
        cnt5 = max(0, i_hi - i_lo5)
        cnt60 = max(0, i_hi - i_lo60)
        if cnt60 < 12 or cnt5 < 8:
            return False
        return (cnt5 / 5.0) / (cnt60 / 60.0) >= 2.5

    csi300_arr = np.full(T, np.nan, dtype=np.float64)
    c_raw = raw["csi300_raw"]
    last_v = np.nan
    for i, d in enumerate(dates):
        v = c_raw.get(str(d))
        if v is not None:
            last_v = float(v)
        csi300_arr[i] = last_v

    def simulate_single_trade(t0: int, j: int, exit_mode: str) -> dict | None:
        """exit_mode in {'EX3_Pure_NoStop', 'EX3_Pure_Plus_ClimaxTrim', 'EX3_With_Neg12Stop'}."""
        if t0 + 1 >= T:
            return None
        entry_px = float(O[t0 + 1, j])
        if not np.isfinite(entry_px) or entry_px <= 0:
            return None

        t_end = min(T - 1, t0 + 120)
        run_max_c = float(C[t0 + 1, j]) if np.isfinite(C[t0 + 1, j]) else entry_px
        trimmed = False
        trim_ret = None
        trim_reason = None
        exit_px = None
        exit_t = t_end
        exit_reason = "MAX_120D_OR_END"
        code6 = str(tickers[j])[:6]

        for t in range(t0 + 1, t_end + 1):
            ct = float(C[t, j])
            if not np.isfinite(ct):
                continue
            if ct > run_max_c:
                run_max_c = ct
            gain_now = ct / entry_px - 1.0
            max_gain = run_max_c / entry_px - 1.0

            fail_hit = (exit_mode == "EX3_With_Neg12Stop") and (max_gain < 0.15) and (gain_now <= -0.12)
            ex3_hit = np.isfinite(ma20[t, j]) and np.isfinite(ma20_slope_5d[t, j]) and (ct < ma20[t, j]) and (ma20_slope_5d[t, j] < 0)

            if fail_hit or ex3_hit:
                if t + 1 < T and np.isfinite(O[t + 1, j]) and O[t + 1, j] > 0:
                    exit_px = float(O[t + 1, j])
                    exit_t = t + 1
                else:
                    exit_px = ct
                    exit_t = t
                exit_reason = "FAIL_CUT_12PCT" if fail_hit else "EX3_MA20_SLOPENEG"
                break

            if (exit_mode == "EX3_Pure_Plus_ClimaxTrim") and (not trimmed) and (gain_now >= 0.40) and (t + 1 < T):
                i2 = int(sw2_mat[t, j])
                ret_crowding = (i2 >= 0) and np.isfinite(sw2_retail_rank[t, i2]) and (sw2_retail_rank[t, i2] >= 0.85)
                esc_crowding = (i2 >= 0) and (sw2_esc_alarm[t, i2] == 1.0)
                blowoff = (
                    np.isfinite(ret_1d[t, j]) and (ret_1d[t, j] <= -0.04)
                    and np.isfinite(O[t, j]) and (ct < float(O[t, j]))
                    and np.isfinite(vol20[t, j]) and (vol20[t, j] > 0) and (float(V[t, j]) >= 1.8 * float(vol20[t, j]))
                )
                xq_spike = xueqiu_spike_at(code6, str(dates[t]), str(dates[max(0, t - 4)]), str(dates[max(0, t - 59)]))
                if ret_crowding or esc_crowding or blowoff or xq_spike:
                    t_px = float(O[t + 1, j]) if (np.isfinite(O[t + 1, j]) and O[t + 1, j] > 0) else ct
                    trim_ret = (t_px / entry_px) * (1.0 - RT_COST) - 1.0
                    trimmed = True
                    reasons = []
                    if ret_crowding:
                        reasons.append("RETAIL85")
                    if esc_crowding:
                        reasons.append("REP_ESC")
                    if blowoff:
                        reasons.append("BLOWOFF")
                    if xq_spike:
                        reasons.append("XQ2.5X")
                    trim_reason = "+".join(reasons)

        if exit_px is None:
            exit_px = float(C[t_end, j]) if np.isfinite(C[t_end, j]) else run_max_c
            exit_t = t_end

        rem_ret = float((exit_px / entry_px) * (1.0 - RT_COST) - 1.0)
        net_ret = float(0.5 * trim_ret + 0.5 * rem_ret) if trimmed else rem_ret
        return {
            "entry_t": int(t0 + 1), "entry_date": str(dates[t0 + 1]),
            "exit_t": int(exit_t), "exit_date": str(dates[exit_t]),
            "hold_days": int(exit_t - (t0 + 1)),
            "exit_reason": exit_reason,
            "trimmed": trimmed,
            "trim_reason": trim_reason,
            "net_ret": net_ret,
        }

    def run_sequential_1slot(vname: str, exit_mode: str) -> dict:
        nav = np.ones(T, dtype=np.float64)
        trig_map = {tr["t"]: tr for tr in triggers}
        trades = []
        pos = None

        for t in range(idx_2022, T):
            if t > idx_2022:
                nav[t] = nav[t - 1]
            if pos is not None:
                j = pos["j"]
                if pos.get("pending_exit"):
                    ex_px = float(O[t, j]) if (np.isfinite(O[t, j]) and O[t, j] > 0) else pos["last_valid_c"]
                    c_prev = pos["last_valid_c"]
                    pos_val_exit = pos["pos_val"] * (ex_px / c_prev) * (1.0 - RT_COST)
                    nav[t] = pos["cash_val"] + pos_val_exit
                    net_r = nav[t] / pos["entry_nav"] - 1.0
                    trades.append({
                        "signal_date": pos["signal_date"],
                        "entry_date": str(dates[pos["entry_t"]]),
                        "exit_date": str(dates[t]),
                        "ticker": pos["ticker"], "name": pos["name"],
                        "sw1": pos["sw1"], "sw2": pos["sw2"],
                        "hold_days": int(t - pos["entry_t"]),
                        "net_ret": round(float(net_r), 4),
                        "exit_reason": pos["exit_reason"],
                        "trimmed": pos["trimmed"],
                        "trim_reason": pos["trim_reason"],
                        "year": str(dates[pos["entry_t"]])[:4],
                        "era": "2022_2024_Train" if str(dates[pos["entry_t"]]) < "2025-01-01" else "2025_2026_OOS",
                    })
                    pos = None
                else:
                    if pos.get("pending_trim"):
                        ex_px = float(O[t, j]) if (np.isfinite(O[t, j]) and O[t, j] > 0) else pos["last_valid_c"]
                        c_prev = pos["last_valid_c"]
                        half_val = pos["pos_val"] * 0.5
                        pos["cash_val"] += half_val * (ex_px / c_prev) * (1.0 - RT_COST)
                        c_t = float(C[t, j]) if np.isfinite(C[t, j]) else ex_px
                        pos["pos_val"] = half_val * (c_t / c_prev)
                        pos["last_valid_c"] = c_t
                        pos["pending_trim"] = False
                        pos["trimmed"] = True
                        nav[t] = pos["cash_val"] + pos["pos_val"]
                    elif t == pos["entry_t"]:
                        c_t = float(C[t, j]) if np.isfinite(C[t, j]) else pos["entry_px"]
                        pos["pos_val"] = pos["pos_val"] * (c_t / pos["entry_px"])
                        pos["last_valid_c"] = c_t
                        nav[t] = pos["cash_val"] + pos["pos_val"]
                    else:
                        c_prev = pos["last_valid_c"]
                        c_t = float(C[t, j]) if np.isfinite(C[t, j]) else c_prev
                        pos["pos_val"] = pos["pos_val"] * (c_t / c_prev)
                        pos["last_valid_c"] = c_t
                        nav[t] = pos["cash_val"] + pos["pos_val"]

                    ct = float(C[t, j])
                    if np.isfinite(ct):
                        if ct > pos["run_max_c"]:
                            pos["run_max_c"] = ct
                        gain_now = ct / pos["entry_px"] - 1.0
                        max_gain = pos["run_max_c"] / pos["entry_px"] - 1.0
                        fail_hit = (exit_mode == "EX3_With_Neg12Stop") and (max_gain < 0.15) and (gain_now <= -0.12)
                        ex3_hit = np.isfinite(ma20[t, j]) and np.isfinite(ma20_slope_5d[t, j]) and (ct < ma20[t, j]) and (ma20_slope_5d[t, j] < 0)
                        max_hold = (t - pos["entry_t"]) >= 120
                        if fail_hit or ex3_hit or max_hold:
                            pos["pending_exit"] = True
                            pos["exit_reason"] = "FAIL_CUT_12PCT" if fail_hit else ("EX3_MA20_SLOPENEG" if ex3_hit else "MAX_120D")
                        elif (exit_mode == "EX3_Pure_Plus_ClimaxTrim") and (not pos["trimmed"]) and (gain_now >= 0.40):
                            i2 = int(sw2_mat[t, j])
                            ret_crowding = (i2 >= 0) and np.isfinite(sw2_retail_rank[t, i2]) and (sw2_retail_rank[t, i2] >= 0.85)
                            esc_crowding = (i2 >= 0) and (sw2_esc_alarm[t, i2] == 1.0)
                            blowoff = (
                                np.isfinite(ret_1d[t, j]) and (ret_1d[t, j] <= -0.04)
                                and np.isfinite(O[t, j]) and (ct < float(O[t, j]))
                                and np.isfinite(vol20[t, j]) and (vol20[t, j] > 0) and (float(V[t, j]) >= 1.8 * float(vol20[t, j]))
                            )
                            xq_spike = xueqiu_spike_at(pos["code6"], str(dates[t]), str(dates[max(0, t - 4)]), str(dates[max(0, t - 59)]))
                            if ret_crowding or esc_crowding or blowoff or xq_spike:
                                pos["pending_trim"] = True
                                reasons = []
                                if ret_crowding:
                                    reasons.append("RETAIL85")
                                if esc_crowding:
                                    reasons.append("REP_ESC")
                                if blowoff:
                                    reasons.append("BLOWOFF")
                                if xq_spike:
                                    reasons.append("XQ2.5X")
                                pos["trim_reason"] = "+".join(reasons)

            if pos is None and t in trig_map and t < T - 1:
                dr = day_results[t]["picks"].get(vname)
                if dr and dr["top3_stocks"]:
                    p1 = dr["top3_stocks"][0]
                    j = p1["j"]
                    epx = float(O[t + 1, j])
                    if np.isfinite(epx) and epx > 0:
                        pos = {
                            "j": j, "code6": p1["ticker"][:6],
                            "ticker": p1["ticker"], "name": p1["name"],
                            "sw1": p1["sw1"], "sw2": p1["sw2"],
                            "signal_date": str(dates[t]),
                            "entry_t": t + 1, "entry_px": epx,
                            "last_valid_c": epx,
                            "entry_nav": nav[t],
                            "cash_val": 0.0, "pos_val": nav[t],
                            "run_max_c": float(C[t + 1, j]) if np.isfinite(C[t + 1, j]) else epx,
                            "pending_exit": False, "exit_reason": "",
                            "pending_trim": False, "trimmed": False, "trim_reason": None,
                        }

        open_trade = None
        if pos is not None and pos["entry_t"] < T:
            open_trade = {
                "signal_date": pos["signal_date"],
                "entry_date": str(dates[pos["entry_t"]]),
                "as_of_date": str(dates[T - 1]),
                "ticker": pos["ticker"], "name": pos["name"],
                "unr_ret": round(float(nav[T - 1] / pos["entry_nav"] - 1.0), 4),
                "hold_days": int((T - 1) - pos["entry_t"]),
            }

        nav_eval = nav[idx_2022:]
        dates_eval = dates[idx_2022:]
        csi_eval = csi300_arr[idx_2022:] / csi300_arr[idx_2022]
        cx_eval = chinext_arr[idx_2022:] / chinext_arr[idx_2022]

        def slice_stats(mask: np.ndarray, tr_sub: list[dict]) -> dict:
            if not np.any(mask):
                return {}
            ys = np.where(mask)[0]
            b_nav = nav_eval[ys[0] - 1] if ys[0] > 0 else 1.0
            b_csi = csi_eval[ys[0] - 1] if ys[0] > 0 else 1.0
            b_cx = cx_eval[ys[0] - 1] if ys[0] > 0 else 1.0
            sub_nav = nav_eval[ys] / b_nav
            sub_csi = csi_eval[ys] / b_csi
            sub_cx = cx_eval[ys] / b_cx
            ny = len(ys) / 252.0
            tot_r = float(sub_nav[-1] - 1.0)
            cg = float(sub_nav[-1] ** (1.0 / max(ny, 0.1)) - 1.0)
            rk = np.maximum.accumulate(sub_nav)
            mdd = float(np.min(sub_nav / rk - 1.0))
            cal = float(cg / abs(mdd)) if abs(mdd) > 1e-6 else None
            csi_cg = float(sub_csi[-1] ** (1.0 / max(ny, 0.1)) - 1.0)
            cx_cg = float(sub_cx[-1] ** (1.0 / max(ny, 0.1)) - 1.0)
            tr_r = np.array([x["net_ret"] for x in tr_sub], dtype=np.float64)
            wins, losses = tr_r[tr_r > 0], tr_r[tr_r <= 0]
            wr = float(np.mean(tr_r > 0)) if len(tr_r) else 0.0
            payoff = float(np.mean(wins) / abs(np.mean(losses))) if (len(wins) and len(losses) and abs(np.mean(losses)) > 1e-9) else None
            return {
                "total_return": round(tot_r, 4),
                "cagr": round(cg, 4),
                "max_dd": round(mdd, 4),
                "calmar": round(cal, 2) if cal is not None else None,
                "excess_cagr_vs_csi300": round(cg - csi_cg, 4),
                "excess_cagr_vs_chinext": round(cg - cx_cg, 4),
                "n_trades": int(len(tr_r)),
                "win_rate": round(wr, 4),
                "payoff_ratio": round(payoff, 2) if payoff is not None else None,
            }

        full_st = slice_stats(np.ones(len(nav_eval), dtype=bool), trades)
        train_mask = np.array([str(d) < "2025-01-01" for d in dates_eval])
        oos_mask = ~train_mask
        train_st = slice_stats(train_mask, [x for x in trades if x["era"] == "2022_2024_Train"])
        oos_st = slice_stats(oos_mask, [x for x in trades if x["era"] == "2025_2026_OOS"])

        yearly = {}
        for yr in ["2022", "2023", "2024", "2025", "2026"]:
            ym = np.array([str(d).startswith(yr) for d in dates_eval])
            if np.any(ym):
                ys = np.where(ym)[0]
                b_n = nav_eval[ys[0] - 1] if ys[0] > 0 else 1.0
                b_c = csi_eval[ys[0] - 1] if ys[0] > 0 else 1.0
                b_x = cx_eval[ys[0] - 1] if ys[0] > 0 else 1.0
                yr_r = float(nav_eval[ys[-1]] / b_n - 1.0)
                yr_c = float(csi_eval[ys[-1]] / b_c - 1.0)
                yr_x = float(cx_eval[ys[-1]] / b_x - 1.0)
                yearly[yr] = {
                    "ret": round(yr_r, 4),
                    "ex_csi300": round(yr_r - yr_c, 4),
                    "ex_chinext": round(yr_r - yr_x, 4),
                }

        return {
            **full_st,
            "train_2022_2024": train_st,
            "oos_2025_2026": oos_st,
            "yearly": yearly,
            "n_trimmed": int(sum(1 for x in trades if x["trimmed"])),
            "open_trade": open_trade,
            "trades_all": trades,
        }

    exits_list = ["EX3_Pure_NoStop", "EX3_Pure_Plus_ClimaxTrim", "EX3_With_Neg12Stop"]
    seq_by_exit = {}
    for ex_m in exits_list:
        seq_by_exit[ex_m] = {v: run_sequential_1slot(v, ex_m) for v in VARIANTS}

    # --- Spotlight Dates & Canonical Leader Hit Audit ---
    trig_by_t = {tr["t"]: tr for tr in triggers}
    spotlight = {}
    for d_sp in SPOTLIGHT_DATES:
        ti = int(np.searchsorted(dates, d_sp, side="left"))
        if ti >= T or str(dates[ti]) != d_sp:
            continue
        dr_t = day_results[ti]
        var_view = {}
        for vname in VARIANTS:
            vp = dr_t["picks"].get(vname)
            if not vp or not vp["top3_stocks"]:
                var_view[vname] = None
                continue
            cands = []
            for s in vp["top3_stocks"]:
                sim_p = simulate_single_trade(ti, s["j"], "EX3_Pure_NoStop") if ti < T - 1 else None
                cands.append({
                    "ticker": s["ticker"], "name": s["name"],
                    "sw1": s["sw1"], "sw2": s["sw2"], "sw3": s["sw3"],
                    "float_mv_yi": s["float_mv_yi"], "amt20_yi": s["amt20_yi"],
                    "ret_20d": s["ret_20d"], "ret_60d": s["ret_60d"],
                    "ex3_pure_ret": round(sim_p["net_ret"], 4) if sim_p else None,
                    "n_top_pm_hold": s["n_top_pm_hold"],
                })
            var_view[vname] = {
                "top_sw1": vp["top_sw1"], "top_sub": vp["top_sub"],
                "pick_1": cands[0], "top3": cands,
                "canonical_hit_top1": cands[0]["ticker"] in CANONICAL_LEADERS,
                "canonical_hit_top3": any(c["ticker"] in CANONICAL_LEADERS for c in cands),
            }
        spotlight[d_sp] = {
            "date": d_sp,
            "is_causal_trigger": ti in trig_by_t,
            "sw2_cap15_top5": dr_t["sw2_cap15_top5"],
            "variants": var_view,
        }

    # Canonical Leader Hit Audit across ALL causal triggers AND spotlight dates
    leader_hits = {}
    for vname in VARIANTS:
        trig_t1, trig_t3, trig_names = 0, 0, []
        for tr in triggers:
            vp = day_results[tr["t"]]["picks"].get(vname)
            if not vp or not vp["top3_stocks"]:
                continue
            tks = [s["ticker"] for s in vp["top3_stocks"]]
            if tks[0] in CANONICAL_LEADERS:
                trig_t1 += 1
                trig_names.append(f"{tr['date']}:#1 {vp['top3_stocks'][0]['name']}({tks[0]})")
            if any(tk in CANONICAL_LEADERS for tk in tks):
                trig_t3 += 1
        sp_t1, sp_t3, sp_names = 0, 0, []
        for d_sp, ent in spotlight.items():
            vv = ent["variants"].get(vname)
            if not vv:
                continue
            if vv["canonical_hit_top1"]:
                sp_t1 += 1
                sp_names.append(f"{d_sp}:#1 {vv['pick_1']['name']}({vv['pick_1']['ticker']})")
            if vv["canonical_hit_top3"]:
                sp_t3 += 1
        leader_hits[vname] = {
            "causal_triggers_top1_hits": trig_t1,
            "causal_triggers_top3_hits": trig_t3,
            "causal_triggers_hit_list": trig_names,
            "spotlight_top1_hits": sp_t1,
            "spotlight_top3_hits": sp_t3,
            "spotlight_hit_list": sp_names,
        }

    del amt20_yi, zt_close, liquid_mask, sw1_mat, sw2_mat, sw3_mat, sw2_mats, sw3_mats, ma20, ma20_slope_5d, ret_1d, vol20
    gc.collect()

    out["seq_by_exit"] = seq_by_exit
    out["spotlight"] = spotlight
    out["canonical_leader_hits"] = leader_hits
    return out


def verify_zero_lookahead_20241231(raw: dict, full_out: dict) -> dict:
    trunc_out = run_engine(raw, max_date=TRUNC_DATE, compute_eval_outcomes=False)
    full_trigs_24 = [tr for tr in full_out["triggers"] if tr["date"] <= TRUNC_DATE]
    trunc_trigs_24 = trunc_out["triggers"]
    trigger_match = [tr["date"] for tr in full_trigs_24] == [tr["date"] for tr in trunc_trigs_24]

    mismatches = []
    n_checked = 0
    check_ts = {tr["t"] for tr in trunc_trigs_24}
    for d_sp in SPOTLIGHT_DATES:
        if d_sp <= TRUNC_DATE:
            ti = int(np.searchsorted(trunc_out["dates"], d_sp, side="left"))
            if ti < trunc_out["T"] and str(trunc_out["dates"][ti]) == d_sp:
                check_ts.add(ti)

    for t in sorted(check_ts):
        dr_full = full_out["day_results"][t]["picks"]
        dr_trunc = trunc_out["day_results"][t]["picks"]
        for vname in VARIANTS:
            p_f = (dr_full.get(vname) or {}).get("top3_stocks", [])
            p_t = (dr_trunc.get(vname) or {}).get("top3_stocks", [])
            tk_f = [(s["ticker"], s["score"]) for s in p_f]
            tk_t = [(s["ticker"], s["score"]) for s in p_t]
            n_checked += 1
            if tk_f != tk_t:
                mismatches.append({"date": str(trunc_out["dates"][t]), "variant": vname, "full": tk_f, "trunc": tk_t})

    return {
        "truncation_cutoff": TRUNC_DATE,
        "n_triggers_2022_2024": len(trunc_trigs_24),
        "trigger_dates_exact_match": trigger_match,
        "n_variant_day_buckets_checked": n_checked,
        "n_mismatches": len(mismatches),
        "mismatches_sample": mismatches[:10],
        "pass": bool(trigger_match and len(mismatches) == 0),
    }


def main():
    t0 = time.time()
    raw = load_raw_bundle()
    rss_load = rss_mb()

    full_out = run_engine(raw, max_date=None, compute_eval_outcomes=True)
    rss_full = rss_mb()

    zla = verify_zero_lookahead_20241231(raw, full_out)
    rss_peak = rss_mb()
    elapsed = round(time.time() - t0, 2)

    seq = full_out["seq_by_exit"]
    ex_pure = seq["EX3_Pure_NoStop"]
    ex_trim = seq["EX3_Pure_Plus_ClimaxTrim"]
    ex_stop = seq["EX3_With_Neg12Stop"]

    ablation_delta = {}
    for v in VARIANTS:
        p, tr, st = ex_pure[v], ex_trim[v], ex_stop[v]
        ablation_delta[v] = {
            "pure_cagr": p["cagr"], "trim_cagr": tr["cagr"], "neg12_cagr": st["cagr"],
            "cagr_delta_pure_minus_neg12": round(p["cagr"] - st["cagr"], 4),
            "cagr_delta_trim_minus_neg12": round(tr["cagr"] - st["cagr"], 4),
            "pure_wr": p["win_rate"], "neg12_wr": st["win_rate"],
            "pure_maxdd": p["max_dd"], "trim_maxdd": tr["max_dd"], "neg12_maxdd": st["max_dd"],
            "pure_payoff": p["payoff_ratio"], "neg12_payoff": st["payoff_ratio"],
        }

    result = {
        "meta": {
            "purpose": "Follow-up Ablation B1_CapacityGated for V5.1: Capacity Gates + Unlocked Leaders + EX3 Zero-Stop Exit Ablation.",
            "data_window": f"{WARMUP_START} (warmup) -> {EVAL_START}..{full_out['cutoff_date']} (eval)",
            "s2_sw2_sw3_max_date": full_out["s2_max_date_used"],
            "runtime_sec": elapsed,
            "rss_after_load_mb": rss_load,
            "rss_after_full_mb": rss_full,
            "peak_rss_mb": rss_peak,
            "peak_rss_under_1536mb": bool(rss_peak < 1536.0),
            "zero_financials_compliance": True,
        },
        "zero_lookahead_20241231_audit": zla,
        "exit_ablation_delta_summary": ablation_delta,
        "sequential_1slot_by_exit": seq,
        "canonical_leader_hits": full_out["canonical_leader_hits"],
        "spotlight_dates": full_out["spotlight"],
        "causal_triggers_2022_2026": full_out["triggers"],
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"DONE in {elapsed}s | peak RSS: {rss_peak} MB (<1536MB: {rss_peak < 1536.0}) | ZLA PASS={zla['pass']} (mismatches={zla['n_mismatches']})")
    for ex_m in ["EX3_Pure_NoStop", "EX3_Pure_Plus_ClimaxTrim", "EX3_With_Neg12Stop"]:
        print(f"\n=== {ex_m} (30 bps RT) ===")
        ranked = sorted(VARIANTS, key=lambda v: seq[ex_m][v]["cagr"], reverse=True)
        for v in ranked:
            s = seq[ex_m][v]
            tr_c = s["train_2022_2024"].get("cagr", 0) * 100
            oo_c = s["oos_2025_2026"].get("cagr", 0) * 100
            print(f"  {v:32s} | CAGR={s['cagr']*100:6.2f}% (Tr={tr_c:6.2f}%, OOS={oo_c:6.2f}%) | MaxDD={s['max_dd']*100:6.2f}% | Cal={str(s['calmar']):>5s} | WR={s['win_rate']*100:5.1f}% | Pay={str(s['payoff_ratio']):>4s} | N={s['n_trades']}")

    print("\n=== Canonical 12-Leader Hits ===")
    for v in VARIANTS:
        lh = full_out["canonical_leader_hits"][v]
        print(f"  {v:32s} | Triggers Top1={lh['causal_triggers_top1_hits']}, Top3={lh['causal_triggers_top3_hits']} | Spotlight Top1={lh['spotlight_top1_hits']}, Top3={lh['spotlight_top3_hits']}")

    print("\n=== Spotlight Dates (Best Unlocked vs Control) ===")
    for d_sp, ent in full_out["spotlight"].items():
        print(f"  [{d_sp}] (trig={ent['is_causal_trigger']})")
        for v in ["B1_Cap15_SW2Top1_CoreDragon", "B1_CapTop20_SW2Top2_CoreDragon", "B1_Cap15_SW2Top1_UnlockedIgn", "B1_Orig_Uncapped_Control"]:
            vv = ent["variants"].get(v)
            if not vv:
                print(f"    {v:32s}: NONE")
                continue
            p1 = vv["pick_1"]
            t3 = ", ".join(f"{c['name']}({c['ticker'][:6]},mv={c['float_mv_yi']}y,r20={c['ret_20d']*100:.1f}%,ex3={c['ex3_pure_ret']*100 if c['ex3_pure_ret'] is not None else 'LIVE'}%)" for c in vv["top3"])
            print(f"    {v:32s}: sub={vv['top_sub']} | #1={p1['name']} | Top3=[{t3}]")


if __name__ == "__main__":
    main()

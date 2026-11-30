#!/opt/homebrew/bin/python3.13
"""Pure Non-Financial True Leader DNA Anatomy for V5.1-S2 and V5.1-S3."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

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
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
warnings.filterwarnings("ignore")

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper"
OUT_JSON = OUT_DIR / "research_nofin_leader_dna.json"

SPOTLIGHT_TICKERS = {
    "002518.SZ": "科士达",
    "605117.SH": "德业股份",
    "688525.SH": "佰维存储",
    "300418.SZ": "昆仑万维",
    "300394.SZ": "天孚通信",
    "300502.SZ": "新易盛",
    "300476.SZ": "胜宏科技",
    "688256.SH": "寒武纪",
    "002837.SZ": "英维克",
    "601869.SH": "长飞光纤",
    "688146.SH": "中船特气",
}

DEFENSIVE_SW1 = {"银行", "钢铁", "煤炭", "交通运输"}

US_BUCKETS = [
    ("B1_TECH_SEMI", ["SOXX", "SMH", "XLK", "IGV", "SKYY", "CIBR", "HACK", "EWT", "EWY"], ["电子", "计算机", "通信", "传媒"]),
    ("B2_PHARMA_MED", ["XBI", "IBB", "XLV", "ARKG"], ["医药生物", "美容护理"]),
    ("B3_NEW_ENERGY_GRID", ["TAN", "ICLN", "QCLN", "LIT", "XLU", "NLR", "URA"], ["电力设备", "公用事业", "环保"]),
    ("B4_METALS_OIL_CHEM", ["GLD", "GDX", "SLV", "SIL", "COPX", "CPER", "PICK", "REMX", "XLE", "XOP", "OIH", "XLB", "DBC"], ["有色金属", "石油石化", "基础化工", "煤炭", "钢铁"]),
    ("B5_IND_DEFENSE_HOUSING", ["XLI", "ITA", "PPA", "ROBO", "IYT", "XHB", "ITB", "JETS"], ["机械设备", "国防军工", "汽车", "交通运输", "建筑材料", "建筑装饰"]),
    ("B6_CONSUMER_AGRI", ["XLY", "XLP", "XRT", "DBA", "KWEB", "FXI"], ["食品饮料", "家用电器", "商贸零售", "社会服务", "纺织服饰", "轻工制造", "农林牧渔"]),
    ("B7_FIN_VALUE_REIT", ["XLF", "KBE", "KRE", "VNQ", "IYR", "IWD", "USMV", "QUAL", "VLUE", "TLT", "HYG"], ["银行", "非银金融", "房地产", "综合"]),
]
SW1_TO_BKT = {s: code for code, _, sw1s in US_BUCKETS for s in sw1s}


def rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)


def rolling_mean(arr, w):
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for s in range(0, N, 600):
        e = min(N, s + 600)
        sub = arr[:, s:e]
        fin = np.isfinite(sub)
        cs = np.cumsum(np.where(fin, sub, 0.0), axis=0, dtype=np.float64)
        cnt = np.cumsum(fin.astype(np.int32), axis=0)
        s_diff = cs[w - 1:] - np.vstack([np.zeros((1, e - s)), cs[:-w]])
        c_diff = cnt[w - 1:] - np.vstack([np.zeros((1, e - s), dtype=np.int32), cnt[:-w]])
        valid = c_diff == w
        tmp = np.full(s_diff.shape, np.nan, dtype=np.float32)
        tmp[valid] = (s_diff[valid] / w).astype(np.float32)
        out[w - 1:, s:e] = tmp
    return out


def rolling_sum(arr, w):
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for s in range(0, N, 600):
        e = min(N, s + 600)
        sub = arr[:, s:e]
        fin = np.isfinite(sub)
        cs = np.cumsum(np.where(fin, sub, 0.0), axis=0, dtype=np.float64)
        cnt = np.cumsum(fin.astype(np.int32), axis=0)
        s_diff = cs[w - 1:] - np.vstack([np.zeros((1, e - s)), cs[:-w]])
        c_diff = cnt[w - 1:] - np.vstack([np.zeros((1, e - s), dtype=np.int32), cnt[:-w]])
        valid = c_diff == w
        tmp = np.full(s_diff.shape, np.nan, dtype=np.float32)
        tmp[valid] = s_diff[valid].astype(np.float32)
        out[w - 1:, s:e] = tmp
    return out


def rolling_extrema(arr, w, mode="max"):
    out = np.empty(arr.shape, dtype=np.float32)
    mp = max(1, w // 2)
    N = arr.shape[1]
    for s in range(0, N, 600):
        e = min(N, s + 600)
        s_df = pd.DataFrame(arr[:, s:e])
        if mode == "max":
            out[:, s:e] = s_df.rolling(w, min_periods=mp).max().to_numpy(dtype=np.float32)
        else:
            out[:, s:e] = s_df.rolling(w, min_periods=mp).min().to_numpy(dtype=np.float32)
    return out


def chunked_rank_pct(arr):
    out = np.empty(arr.shape, dtype=np.float32)
    T = arr.shape[0]
    for s in range(0, T, 300):
        e = min(T, s + 300)
        out[s:e] = pd.DataFrame(arr[s:e]).rank(axis=1, pct=True).to_numpy(dtype=np.float32)
    return out


def fast_auroc_and_d(x_pos, x_neg):
    xp = np.asarray(x_pos, dtype=np.float64)
    xn = np.asarray(x_neg, dtype=np.float64)
    xp = xp[np.isfinite(xp)]
    xn = xn[np.isfinite(xn)]
    if len(xp) < 10 or len(xn) < 10:
        return {"auroc": None, "cohens_d": None, "med_pos": None, "med_neg": None, "med_lift": None, "n_pos": int(len(xp)), "n_neg": int(len(xn))}
    comb = np.concatenate([xp, xn])
    ranks = pd.Series(comb).rank(method="average").to_numpy()
    r_pos = ranks[:len(xp)].sum()
    u = r_pos - len(xp) * (len(xp) + 1) / 2.0
    auc = u / (len(xp) * len(xn))
    pooled_sd = np.sqrt(((len(xp) - 1) * np.var(xp, ddof=1) + (len(xn) - 1) * np.var(xn, ddof=1)) / max(1, len(xp) + len(xn) - 2))
    d = (np.mean(xp) - np.mean(xn)) / pooled_sd if pooled_sd > 1e-12 else 0.0
    med_p = float(np.median(xp))
    med_n = float(np.median(xn))
    return {
        "auroc": round(float(auc), 4),
        "cohens_d": round(float(d), 4),
        "med_pos": round(med_p, 4),
        "med_neg": round(med_n, 4),
        "med_lift": round(med_p - med_n, 4),
        "n_pos": int(len(xp)),
        "n_neg": int(len(xn)),
    }


def load_price_matrices():
    import pyarrow.compute as pc
    p_files = [
        ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet",
        ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet",
    ]
    ts_lo = pa.scalar(pd.Timestamp("2020-11-01"))
    ts_hi = pa.scalar(pd.Timestamp("2026-11-27"))

    date_set = set()
    ticker_set = set()
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["date", "ticker"])
            mask = pc.and_(pc.greater_equal(tbl["date"], ts_lo), pc.less_equal(tbl["date"], ts_hi))
            sub = tbl.filter(mask)
            if sub.num_rows > 0:
                date_set.update(pc.strftime(sub["date"], "%Y-%m-%d").to_pylist())
                ticker_set.update(sub["ticker"].to_pylist())
            del tbl, sub, mask
            pa.default_memory_pool().release_unused()

    dates = np.array(sorted(date_set), dtype=object)
    tickers = np.array(sorted(ticker_set), dtype=object)
    T, N = len(dates), len(tickers)
    date_to_i = {d: i for i, d in enumerate(dates)}
    tk_to_j = {t: j for j, t in enumerate(tickers)}

    mats = {m: np.full((T, N), np.nan, dtype=np.float32) for m in ("O", "H", "L", "C", "V", "A", "TURN")}
    cols = ["date", "ticker", "open", "high", "low", "close", "volume", "amount", "turn", "qfq_factor"]
    for fp in p_files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            mask = pc.and_(
                pc.and_(pc.greater_equal(tbl["date"], ts_lo), pc.less_equal(tbl["date"], ts_hi)),
                pc.and_(pc.greater(tbl["close"], 0.0), pc.greater(tbl["qfq_factor"], 0.0)),
            )
            sub = tbl.filter(mask)
            del tbl, mask
            if sub.num_rows == 0:
                del sub
                pa.default_memory_pool().release_unused()
                continue
            d_strs = pc.strftime(sub["date"], "%Y-%m-%d").to_pylist()
            tks = sub["ticker"].to_pylist()
            di = np.fromiter((date_to_i[d] for d in d_strs), dtype=np.int32, count=len(d_strs))
            ti = np.fromiter((tk_to_j[t] for t in tks), dtype=np.int32, count=len(tks))
            qfq = sub["qfq_factor"].to_numpy(zero_copy_only=False).astype(np.float32)
            for col, mname in [("open", "O"), ("high", "H"), ("low", "L"), ("close", "C")]:
                arr = sub[col].to_numpy(zero_copy_only=False).astype(np.float32) / qfq
                mats[mname][di, ti] = arr
            for col, mname in [("volume", "V"), ("amount", "A"), ("turn", "TURN")]:
                arr = sub[col].to_numpy(zero_copy_only=False).astype(np.float32)
                mats[mname][di, ti] = arr
            del sub, d_strs, tks, di, ti, qfq
            pa.default_memory_pool().release_unused()
    gc.collect()

    # Load ONLY allowed non-financial cols from a_valuation_isst_pit_2015_2026.parquet
    m_st = np.zeros((T, N), dtype=bool)
    m_fmv = np.full((T, N), np.nan, dtype=np.float32)
    pf_isst = pq.ParquetFile(ROOT / "sim-portfolio/data/a_valuation_isst_pit_2015_2026.parquet")
    s_lo, s_hi = pa.scalar("2020-11-01"), pa.scalar("2026-11-27")
    for rg in range(pf_isst.num_row_groups):
        tbl = pf_isst.read_row_group(rg, columns=["date", "ticker", "isST", "float_mv_yi"])
        mask = pc.and_(pc.greater_equal(tbl["date"], s_lo), pc.less_equal(tbl["date"], s_hi))
        sub = tbl.filter(mask)
        del tbl, mask
        if sub.num_rows == 0:
            del sub
            pa.default_memory_pool().release_unused()
            continue
        d_strs = sub["date"].to_pylist()
        tks = sub["ticker"].to_pylist()
        st_vals = sub["isST"].to_numpy(zero_copy_only=False)
        fmv_vals = sub["float_mv_yi"].to_numpy(zero_copy_only=False).astype(np.float32)
        keep_di, keep_ti, keep_idx = [], [], []
        for idx_r, (d, t) in enumerate(zip(d_strs, tks)):
            i_d = date_to_i.get(d)
            i_t = tk_to_j.get(t)
            if i_d is not None and i_t is not None:
                keep_di.append(i_d)
                keep_ti.append(i_t)
                keep_idx.append(idx_r)
        if keep_idx:
            kdi = np.array(keep_di, dtype=np.int32)
            kti = np.array(keep_ti, dtype=np.int32)
            ki = np.array(keep_idx, dtype=np.int32)
            m_st[kdi, kti] = st_vals[ki].astype(bool)
            m_fmv[kdi, kti] = fmv_vals[ki]
        del sub, d_strs, tks, st_vals, fmv_vals, keep_di, keep_ti, keep_idx
        pa.default_memory_pool().release_unused()

    mats["isST"] = m_st
    mats["float_mv_yi"] = m_fmv
    gc.collect()
    return dates, tickers, mats


def compute_tech_matrices(dates, tickers, mats):
    O, H, L, C, V, A, TURN = mats["O"], mats["H"], mats["L"], mats["C"], mats["V"], mats["A"], mats["TURN"]
    T, N = C.shape
    C_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), C[:-1]])
    ret_1d = C / C_prev - 1.0
    del C_prev
    valid_c = np.isfinite(C) & (C > 0)
    cum_valid_days = np.cumsum(valid_c.astype(np.int32), axis=0)

    ma10 = rolling_mean(C, 10)
    ma20 = rolling_mean(C, 20)
    ma30 = rolling_mean(C, 30)
    ma60 = rolling_mean(C, 60)

    amt20 = rolling_mean(A, 20)
    amt20_yi = amt20 / np.float32(1e8)
    del amt20

    vol20 = rolling_mean(V, 20)
    turn5 = rolling_mean(TURN, 5)
    turn60 = rolling_mean(TURN, 60)
    turn_5v60 = turn5 / np.maximum(turn60, 1e-8)
    del turn5, turn60
    gc.collect()

    high60 = rolling_extrema(H, 60, "max")
    dist_high_60d = C / high60 - 1.0

    def lag_ret(k):
        c_lag = np.vstack([np.full((k, N), np.nan, dtype=np.float32), C[:-k]])
        return C / c_lag - 1.0

    ret_5d = lag_ret(5)
    ret_10d = lag_ret(10)
    ret_20d = lag_ret(20)

    ma20_slope_5d = ma20 / np.vstack([np.full((5, N), np.nan, dtype=np.float32), ma20[:-5]]) - 1.0
    ma30_slope_5d = ma30 / np.vstack([np.full((5, N), np.nan, dtype=np.float32), ma30[:-5]]) - 1.0

    one_word_zt = valid_c & np.isfinite(O) & (H <= L * 1.0005) & (O >= L * 0.9995) & (ret_1d > 0.085)
    board_20cm = np.array([t[:3] in ("300", "301", "688", "689") for t in tickers], dtype=bool)

    c_fwd60 = np.vstack([C[60:], np.full((60, N), np.nan, dtype=np.float32)])
    fwd_ret_60d = c_fwd60 / C - 1.0
    del c_fwd60
    fwd_ret_to_end = C[-1][None, :] / C - 1.0
    idx_2022 = int(np.searchsorted(dates, "2022-01-01"))

    # Causal breakout ignition trigger: genuine near-60d-high trend ignition above MA20, MA30 & MA60
    ign_brk60 = (C >= 0.90 * high60) & (C > ma20) & (C > ma30) & (C > ma60) & (ret_5d > 0.02)
    ign_vol_ma = (C > ma20) & (C > ma30) & (C > ma60) & (ret_10d > 0.05) & (V >= 1.2 * vol20) & (C >= 0.85 * high60)
    is_ignition = ign_brk60 | ign_vol_ma
    del ret_5d, ret_10d, ign_brk60, ign_vol_ma, high60

    ow_next = np.vstack([one_word_zt[1:], np.ones((1, N), dtype=bool)])
    o_next = np.vstack([O[1:], np.full((1, N), np.nan, dtype=np.float32)])
    eligible = (
        valid_c
        & (~mats["isST"])
        & (cum_valid_days >= 120)
        & (amt20_yi >= 2.0)
        & (~one_word_zt)
        & (~ow_next)
        & np.isfinite(o_next)
        & (o_next > 0)
    )
    del valid_c, cum_valid_days, one_word_zt, ow_next, o_next
    gc.collect()

    tech = {
        "ret_1d": ret_1d, "ret_20d": ret_20d,
        "dist_high_60d": dist_high_60d,
        "ma10": ma10, "ma20": ma20, "ma30": ma30, "ma60": ma60,
        "vol20": vol20, "amt20_yi": amt20_yi, "turn_5v60": turn_5v60,
        "ma20_slope_5d": ma20_slope_5d, "ma30_slope_5d": ma30_slope_5d,
        "board_20cm": board_20cm,
        "fwd_ret_60d": fwd_ret_60d, "fwd_ret_to_end": fwd_ret_to_end,
        "is_ignition": is_ignition, "eligible": eligible, "idx_2022": idx_2022,
    }
    return tech


def build_pit_industry_mats(dates, tickers):
    T, N = len(dates), len(tickers)
    code_to_j = {}
    for j, tk in enumerate(tickers):
        code_to_j.setdefault(tk[:6], []).append(j)
    sw = pq.read_table(ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/data_patches/sw_2021_pit_clean.parquet").to_pandas()
    sw = sw[sw["sw1"].notna()].copy()
    sw["end_date"] = sw["end_date"].fillna("2099-12-31")
    sw = sw.sort_values(["code", "start_date"])

    sw1_list = sorted(sw["sw1"].unique().tolist())
    sw2_list = sorted(sw["sw2"].dropna().unique().tolist())
    sw3_list = sorted(sw["sw3"].dropna().unique().tolist())
    sw1_map = {v: i for i, v in enumerate(sw1_list)}
    sw2_map = {v: i for i, v in enumerate(sw2_list)}
    sw3_map = {v: i for i, v in enumerate(sw3_list)}

    sw1_mat = np.full((T, N), -1, dtype=np.int16)
    sw2_mat = np.full((T, N), -1, dtype=np.int16)
    sw3_mat = np.full((T, N), -1, dtype=np.int16)

    for r in sw.itertuples(index=False):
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
        for j in js:
            if i1 >= 0:
                sw1_mat[s:e, j] = i1
            if i2 >= 0:
                sw2_mat[s:e, j] = i2
            if i3 >= 0:
                sw3_mat[s:e, j] = i3
    return sw1_list, sw2_list, sw3_list, sw1_mat, sw2_mat, sw3_mat


def select_cohorts(dates, tickers, C_mat, tech, sw1_list, sw1_mat):
    T, N = len(dates), len(tickers)
    idx_2022 = tech["idx_2022"]
    eligible = tech["eligible"]
    is_ign = tech["is_ignition"]

    d_dt = pd.to_datetime(dates)
    q_labels = d_dt.to_period("Q").astype(str)
    uniq_q = sorted([q for q in np.unique(q_labels[idx_2022:])])
    C_safe = np.where(np.isfinite(C_mat) & (C_mat > 0), C_mat, -1.0)

    leaders = []
    for q in uniq_q:
        q_mask_t = (q_labels == q) & (np.arange(T) >= idx_2022) & (np.arange(T) < T - 30)
        ts = np.where(q_mask_t)[0]
        if len(ts) == 0:
            continue
        q_max_r = np.full((len(ts), N), np.nan, dtype=np.float32)
        q_t_pk = np.full((len(ts), N), -1, dtype=np.int32)
        for ti_loc, t in enumerate(ts):
            hi_end = min(T, t + 91)
            sub = C_safe[t + 30:hi_end]
            k_rel = np.argmax(sub, axis=0)
            pk_val = sub[k_rel, np.arange(N)]
            ok = eligible[t] & is_ign[t] & (pk_val > 0)
            q_max_r[ti_loc, ok] = pk_val[ok] / C_mat[t, ok] - 1.0
            q_t_pk[ti_loc, ok] = t + 30 + k_rel[ok]

        best_per_stock = np.where(np.isfinite(q_max_r), q_max_r, -999.0).max(axis=0)
        valid_stocks = np.where(best_per_stock > 0.15)[0]
        cand_rows = []
        for j in valid_stocks:
            b = best_per_stock[j]
            hit_loc = np.where(np.isfinite(q_max_r[:, j]) & (q_max_r[:, j] >= 0.75 * b))[0][0]
            t0 = int(ts[hit_loc])
            tp = int(q_t_pk[hit_loc, j])
            cand_rows.append({
                "quarter": q,
                "t0": t0,
                "t0_date": str(dates[t0]),
                "t_peak": tp,
                "peak_date": str(dates[tp]),
                "j": int(j),
                "ticker": str(tickers[j]),
                "max_ret_30_90d": float(q_max_r[hit_loc, j]),
                "peak_days": int(tp - t0),
            })
        cand_rows.sort(key=lambda x: x["max_ret_30_90d"], reverse=True)
        top10 = cand_rows[:10]
        for rank_i, row in enumerate(top10, 1):
            row["q_rank"] = rank_i
            row["era"] = "2022_2024" if row["t0_date"] < "2025-01-01" else "2025_2026"
            row["cohort"] = "leaders"
            leaders.append(row)
    del C_safe
    gc.collect()

    # Control cohorts on exact Leader T0 dates
    leader_t0s = sorted(set(r["t0"] for r in leaders))
    fwd60 = tech["fwd_ret_60d"]

    slow_controls = []
    slow_defensive = []
    fake_breakouts = []

    def_sw1_ids = {i for i, nm in enumerate(sw1_list) if nm in DEFENSIVE_SW1}
    rng = np.random.default_rng(20261128)

    for t0 in leader_t0s:
        t0_date = str(dates[t0])
        era = "2022_2024" if t0_date < "2025-01-01" else "2025_2026"
        elig_t0 = eligible[t0] & np.isfinite(tech["ret_20d"][t0]) & np.isfinite(tech["dist_high_60d"][t0])
        if t0 + 60 < T:
            r_eval = fwd60[t0]
        else:
            r_eval = tech["fwd_ret_to_end"][t0]
        elig_eval = elig_t0 & np.isfinite(r_eval)
        js_eval = np.where(elig_eval)[0]
        if len(js_eval) < 20:
            continue
        q25 = np.nanpercentile(r_eval[js_eval], 25)
        bottom_js = js_eval[r_eval[js_eval] <= q25]
        if len(bottom_js) > 15:
            bottom_js = rng.choice(bottom_js, size=15, replace=False)
        for j in bottom_js:
            slow_controls.append({"t0": t0, "t0_date": t0_date, "j": int(j), "ticker": str(tickers[j]), "era": era, "fwd_ret_60d": float(r_eval[j]), "cohort": "slow_bottom"})

        # Slow defensive SW1 on same T0 dates
        def_js = [j for j in js_eval if sw1_mat[t0, j] in def_sw1_ids]
        if len(def_js) > 15:
            def_js = rng.choice(def_js, size=15, replace=False).tolist()
        for j in def_js:
            slow_defensive.append({"t0": t0, "t0_date": t0_date, "j": int(j), "ticker": str(tickers[j]), "era": era, "fwd_ret_60d": float(r_eval[j]), "cohort": "slow_defensive"})

        # Fake breakout controls: C/high60 >= 0.95 & ret_20d >= 0.10 & amt20 >= 2.0 BUT r_eval <= 0
        fb_mask = elig_eval & ((1.0 + tech["dist_high_60d"][t0]) >= 0.95) & (tech["ret_20d"][t0] >= 0.10) & (r_eval <= 0.0)
        fb_js = np.where(fb_mask)[0]
        if len(fb_js) > 15:
            fb_js = rng.choice(fb_js, size=15, replace=False)
        for j in fb_js:
            fake_breakouts.append({"t0": t0, "t0_date": t0_date, "j": int(j), "ticker": str(tickers[j]), "era": era, "fwd_ret_60d": float(r_eval[j]), "cohort": "fake_breakout"})

    return leaders, slow_controls, slow_defensive, fake_breakouts


def load_sw2_sw3_mats(dates):
    T = len(dates)
    cols = [
        "trade_date", "layer", "ind_name",
        "ex_top3_ew_ret_5d", "ex_top3_ew_ret_20d", "ex_top3_ew_ret_60d",
        "cs_rank_ex3_ret5", "cs_rank_ex3_ret20", "cs_rank_ex3_ret60",
        "cs_rank_amt_share_5v60", "cs_rank_amt_surge_20v60", "cs_rank_pct_ma20",
        "pct_above_ma20", "ex_top3_pct_above_ma20", "pct_above_ma60",
        "new_high_20d_pct", "new_high_60d_pct", "zt_pct_1d", "desoe_strength_rank",
        "inst_ind_lead_z", "inst_ind_lead_z_3layer", "retail_lag_z",
        "inst_lead_minus_retail_lag_3layer", "inst_lead_pct_rank", "retail_lag_pct_rank",
        "early_inst_golden_flag", "flash_x_ir_resonance", "heat_z_60d", "top3_streak_days",
        "ind_rep_z_20v120", "ind_rep_share_30d_pct250",
        "ind_rep_crowding_p95_flag", "ind_rep_crowding_escape_alarm",
        "ind_amt_share_surge_5v60", "sw2_ew_ret_20d",
    ]
    s2 = pq.read_table(
        ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet",
        columns=cols,
        filters=[("trade_date", ">=", str(dates[0])), ("trade_date", "<=", str(dates[-1]))],
    ).to_pandas()

    feat_cols = [c for c in cols if c not in ("trade_date", "layer", "ind_name")]
    sw2_df = s2[s2["layer"] == "SW2"].copy()
    sw3_df = s2[s2["layer"] == "SW3"][["trade_date", "ind_name", "cs_rank_ex3_ret20", "ex_top3_ew_ret_20d", "pct_above_ma20"]].copy()
    del s2
    gc.collect()

    sw2_names = sorted(sw2_df["ind_name"].unique().tolist())
    sw2_idx = {nm: i for i, nm in enumerate(sw2_names)}
    sw2_mats = {c: np.full((T, len(sw2_names)), np.nan, dtype=np.float32) for c in feat_cols}
    di = np.searchsorted(dates, sw2_df["trade_date"].to_numpy())
    ii = np.array([sw2_idx[x] for x in sw2_df["ind_name"].to_numpy()], dtype=np.int32)
    ok = (di < T) & (dates[np.minimum(di, T - 1)] == sw2_df["trade_date"].to_numpy())
    di, ii = di[ok], ii[ok]
    for c in feat_cols:
        sw2_mats[c][di, ii] = sw2_df[c].to_numpy(dtype=np.float32)[ok]

    sw3_names = sorted(sw3_df["ind_name"].unique().tolist())
    sw3_idx = {nm: i for i, nm in enumerate(sw3_names)}
    sw3_rank20 = np.full((T, len(sw3_names)), np.nan, dtype=np.float32)
    di3 = np.searchsorted(dates, sw3_df["trade_date"].to_numpy())
    ii3 = np.array([sw3_idx[x] for x in sw3_df["ind_name"].to_numpy()], dtype=np.int32)
    ok3 = (di3 < T) & (dates[np.minimum(di3, T - 1)] == sw3_df["trade_date"].to_numpy())
    sw3_rank20[di3[ok3], ii3[ok3]] = sw3_df["cs_rank_ex3_ret20"].to_numpy(dtype=np.float32)[ok3]

    del sw2_df, sw3_df
    gc.collect()
    return sw2_idx, sw2_mats, sw3_idx, sw3_rank20


def load_us_bucket_mats(dates):
    T = len(dates)
    sec_dir = ROOT / "sim-portfolio/data/us_price_db/sectors"
    all_etfs = sorted({e for _, etfs, _ in US_BUCKETS for e in etfs})
    ret_series = {}
    for e in all_etfs:
        df = pd.read_parquet(sec_dir / f"{e}.parquet")
        idx = pd.to_datetime(df.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        s = pd.Series(df["adj_close"].to_numpy(dtype=np.float64), index=idx.strftime("%Y-%m-%d"))
        s = s[~s.index.duplicated(keep="last")].sort_index()
        ret_series[e] = s.pct_change()
    us_ret_df = pd.DataFrame(ret_series).sort_index()
    us_dates = us_ret_df.index.to_numpy()
    bkt_names = [b[0] for b in US_BUCKETS]
    B = len(bkt_names)

    us_bkt_ret1 = np.zeros((len(us_dates), B), dtype=np.float64)
    us_bkt_idx = np.ones((len(us_dates), B), dtype=np.float64)
    for bi, (_, etfs, _) in enumerate(US_BUCKETS):
        r1 = us_ret_df[etfs].mean(axis=1, skipna=True).fillna(0.0).to_numpy()
        us_bkt_ret1[:, bi] = r1
        us_bkt_idx[:, bi] = np.cumprod(1.0 + r1)

    us_idx_df = pd.DataFrame(us_bkt_idx)
    us_r20 = (us_idx_df / us_idx_df.shift(20) - 1.0).to_numpy(dtype=np.float32)
    us_r60 = (us_idx_df / us_idx_df.shift(60) - 1.0).to_numpy(dtype=np.float32)
    us_h120 = us_idx_df.rolling(120, min_periods=60).max().to_numpy(dtype=np.float32)
    us_near120 = (us_bkt_idx / np.maximum(us_h120, 1e-6) >= 0.95).astype(np.float32)

    # Strictly causal mapping: date_us < T_cn
    map_u = np.searchsorted(us_dates, dates, side="left") - 1
    valid_u = map_u >= 0
    cn_bkt_r1 = np.full((T, B), np.nan, dtype=np.float32)
    cn_bkt_r20 = np.full((T, B), np.nan, dtype=np.float32)
    cn_bkt_r60 = np.full((T, B), np.nan, dtype=np.float32)
    cn_bkt_near120 = np.full((T, B), np.nan, dtype=np.float32)
    cn_bkt_r1[valid_u] = us_bkt_ret1[map_u[valid_u]].astype(np.float32)
    cn_bkt_r20[valid_u] = us_r20[map_u[valid_u]]
    cn_bkt_r60[valid_u] = us_r60[map_u[valid_u]]
    cn_bkt_near120[valid_u] = us_near120[map_u[valid_u]]
    return bkt_names, cn_bkt_r1, cn_bkt_r20, cn_bkt_r60, cn_bkt_near120


def load_pm_broker_concept(dates):
    # 1. Top-50 PM Holdings (strictly pit_avail_date <= T)
    pm = pq.read_table(
        ROOT / "sim-portfolio/backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet",
        columns=["pool_type", "pit_avail_date", "stock_code", "n_top_pm_hold", "n_top_pm_new_or_heavy_add", "sum_weight_chg_pp"],
    ).to_pandas()
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm_dates = sorted(pm["pit_avail_date"].unique().tolist())
    pm_snap = {}
    for d, g in pm.groupby("pit_avail_date"):
        pm_snap[d] = {
            r.stock_code: (int(r.n_top_pm_hold), int(r.n_top_pm_new_or_heavy_add), float(r.sum_weight_chg_pp))
            for r in g.itertuples(index=False)
        }

    # 2. Broker coverage count acceleration (ZERO EPS/PE/RATING)
    br = pq.read_table(
        ROOT / "sim-portfolio/data/a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "code", "is_first_coverage", "org_name"],
    ).to_pandas()
    br = br[br["org_name"] != "头豹研究院"].sort_values(["code", "publish_date"])
    br_by_code = {}
    for code, g in br.groupby("code", sort=False):
        br_by_code[code] = (g["publish_date"].to_numpy(), g["is_first_coverage"].to_numpy(dtype=bool))

    # 3. Concept first-add (strictly KPL_CONCEPT_FIRST_ADD_PIT & IR_REPORT_CONCEPT_MENTION_PIT)
    cb = pq.read_table(
        ROOT / "sim-portfolio/data/a_concept_business_pit.parquet",
        columns=["record_type", "pit_avail_date", "code", "item_name"],
    ).to_pandas()
    cb = cb[cb["record_type"].isin(["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"])].sort_values(["code", "pit_avail_date"])
    kpl_by_code = {}
    ir_by_code = {}
    for (rt, code), g in cb.groupby(["record_type", "code"], sort=False):
        arr = g["pit_avail_date"].to_numpy()
        if rt == "KPL_CONCEPT_FIRST_ADD_PIT":
            kpl_by_code[code] = arr
        else:
            ir_by_code[code] = arr

    del pm, br, cb
    gc.collect()
    return (pm_dates, pm_snap), br_by_code, (kpl_by_code, ir_by_code)


def query_retail_crowding(pairs):
    """Query Xueqiu & Guba strictly time <= T 15:00:00 (NEVER d1_date) for sampled (code, date_str) pairs."""
    if not pairs:
        return {}
    conn = sqlite3.connect(f"file:{ROOT}/sim-portfolio/data/xueqiu_guba_5y_pit.db?mode=ro", uri=True)
    by_code = {}
    for code, dstr in pairs:
        by_code.setdefault(code, set()).add(dstr)

    euph_words = ("翻倍", "起飞", "牛股", "龙头", "主升", "涨停", "连板", "格局", "满仓", "梭哈", "暴涨", "突破", "十倍", "百元", "妖股")
    out = {}
    for code, dset in by_code.items():
        xq_rows = conn.execute(
            "SELECT created_time_str FROM xueqiu_posts WHERE symbol=? ORDER BY created_time_str",
            (code,),
        ).fetchall()
        xq_ts = [r[0] for r in xq_rows]
        gb_rows = conn.execute(
            "SELECT pub_time, title FROM guba_posts WHERE sec_code=? ORDER BY pub_time",
            (code,),
        ).fetchall()
        gb_ts = [r[0] for r in gb_rows]
        gb_titles = [r[1] or "" for r in gb_rows]

        for dstr in dset:
            t_end = f"{dstr} 15:00:00"
            dt_end = pd.Timestamp(dstr)
            t_7d = (dt_end - pd.Timedelta(days=7)).strftime("%Y-%m-%d 15:00:00")
            t_84d = (dt_end - pd.Timedelta(days=84)).strftime("%Y-%m-%d 15:00:00")

            # Xueqiu
            x_e = int(np.searchsorted(xq_ts, t_end, side="right")) if xq_ts else 0
            x_7 = int(np.searchsorted(xq_ts, t_7d, side="right")) if xq_ts else 0
            x_84 = int(np.searchsorted(xq_ts, t_84d, side="right")) if xq_ts else 0
            xc_7, xc_84 = x_e - x_7, x_e - x_84
            xq_surge = (xc_7 / 7.0) / (xc_84 / 84.0) if xc_84 >= 3 else np.nan

            # Guba
            g_e = int(np.searchsorted(gb_ts, t_end, side="right")) if gb_ts else 0
            g_7 = int(np.searchsorted(gb_ts, t_7d, side="right")) if gb_ts else 0
            g_84 = int(np.searchsorted(gb_ts, t_84d, side="right")) if gb_ts else 0
            gc_7, gc_84 = g_e - g_7, g_e - g_84
            gb_surge = (gc_7 / 7.0) / (gc_84 / 84.0) if gc_84 >= 5 else np.nan
            if gc_7 >= 3:
                hits = sum(1 for tit in gb_titles[g_7:g_e] if any(w in tit for w in euph_words))
                gb_euph = hits / gc_7
            else:
                gb_euph = np.nan

            out[(code, dstr)] = {
                "xq_5d_vs_60d": float(xq_surge) if np.isfinite(xq_surge) else np.nan,
                "guba_5d_vs_60d": float(gb_surge) if np.isfinite(gb_surge) else np.nan,
                "guba_euph": float(gb_euph) if np.isfinite(gb_euph) else np.nan,
            }
    conn.close()
    return out


def enrich_cohort_rows(rows, dates, mats, tech, sw1_list, sw2_list, sw3_list, sw1_mat, sw2_mat, sw3_mat,
                       sw2_idx, sw2_mats, sw3_idx, sw3_rank20, bkt_names, cn_bkt_r1, cn_bkt_r20, cn_bkt_r60, cn_bkt_near120,
                       pm_bundle, br_by_code, concept_bundle, retail_map, rs_cache=None):
    pm_dates, pm_snap = pm_bundle
    kpl_by_code, ir_by_code = concept_bundle
    bkt_map = {b: i for i, b in enumerate(bkt_names)}
    H, L, C, V, A = mats["H"], mats["L"], mats["C"], mats["V"], mats["A"]

    if rs_cache is None:
        rs_cache = {}
        uniq_ts = sorted({r["t0"] for r in rows} | {max(0, r["t0"] - 20) for r in rows})
        for t_u in uniq_ts:
            r20_u = C[t_u] / C[t_u - 20] - 1.0 if t_u >= 20 else np.full(C.shape[1], np.nan)
            r60_u = C[t_u] / C[t_u - 60] - 1.0 if t_u >= 60 else np.full(C.shape[1], np.nan)
            r120_u = C[t_u] / C[t_u - 120] - 1.0 if t_u >= 120 else np.full(C.shape[1], np.nan)
            rs_cache[t_u] = (
                pd.Series(r20_u).rank(pct=True).to_numpy(dtype=np.float32),
                pd.Series(r60_u).rank(pct=True).to_numpy(dtype=np.float32),
                pd.Series(r120_u).rank(pct=True).to_numpy(dtype=np.float32),
            )

    for r in rows:
        t0, j = r["t0"], r["j"]
        d0 = dates[t0]
        t_20 = max(0, t0 - 20)
        d_20_lo = str(dates[max(0, t0 - 19)])
        d_60_lo = str(dates[max(0, t0 - 59)])
        code = r["ticker"][:6]

        # On-demand Price/Vol at (t0, j) -> zero full-grid bloat
        r["rs_20d_pct"] = float(rs_cache[t0][0][j]) if np.isfinite(rs_cache[t0][0][j]) else np.nan
        r["rs_60d_pct"] = float(rs_cache[t0][1][j]) if np.isfinite(rs_cache[t0][1][j]) else np.nan
        r["rs_120d_pct"] = float(rs_cache[t0][2][j]) if np.isfinite(rs_cache[t0][2][j]) else np.nan
        r["delta20_rs_20d_pct"] = float(rs_cache[t0][0][j] - rs_cache[t_20][0][j]) if (np.isfinite(rs_cache[t0][0][j]) and np.isfinite(rs_cache[t_20][0][j])) else np.nan

        c0 = float(C[t0, j])
        r["dist_high_60d"] = float(tech["dist_high_60d"][t0, j]) if np.isfinite(tech["dist_high_60d"][t0, j]) else np.nan
        h120 = float(np.nanmax(H[max(0, t0 - 119):t0 + 1, j]))
        l120 = float(np.nanmin(L[max(0, t0 - 119):t0 + 1, j]))
        h250 = float(np.nanmax(H[max(0, t0 - 249):t0 + 1, j]))
        l250 = float(np.nanmin(L[max(0, t0 - 249):t0 + 1, j]))
        r["dist_high_120d"] = c0 / h120 - 1.0 if h120 > 0 else np.nan
        r["dist_high_250d"] = c0 / h250 - 1.0 if h250 > 0 else np.nan
        r["pos_120d"] = (c0 - l120) / max(h120 - l120, 1e-6)
        r["pos_250d"] = (c0 - l250) / max(h250 - l250, 1e-6)

        v5 = float(np.nanmean(V[max(0, t0 - 4):t0 + 1, j]))
        v20 = float(tech["vol20"][t0, j])
        r["vol_ratio_5v20"] = v5 / max(v20, 1e-6) if np.isfinite(v20) else np.nan

        a5 = float(np.nanmean(A[max(0, t0 - 4):t0 + 1, j]))
        a20 = float(np.nanmean(A[max(0, t0 - 19):t0 + 1, j]))
        a60 = float(np.nanmean(A[max(0, t0 - 59):t0 + 1, j]))
        r["amt_surge_5v20"] = a5 / max(a20, 1e-6)
        r["amt_surge_20v60"] = a20 / max(a60, 1e-6)
        a20_prev = float(np.nanmean(A[max(0, t_20 - 19):t_20 + 1, j]))
        a60_prev = float(np.nanmean(A[max(0, t_20 - 59):t_20 + 1, j]))
        r["delta20_amt_surge_20v60"] = (a20 / max(a60, 1e-6)) - (a20_prev / max(a60_prev, 1e-6))
        r["amt20_yi"] = float(tech["amt20_yi"][t0, j]) if np.isfinite(tech["amt20_yi"][t0, j]) else np.nan

        ma10_0, ma20_0, ma60_0 = tech["ma10"][t0, j], tech["ma20"][t0, j], tech["ma60"][t0, j]
        r["ma10_slope_5d"] = float(ma10_0 / tech["ma10"][max(0, t0 - 5), j] - 1.0) if t0 >= 5 else np.nan
        r["ma20_slope_10d"] = float(ma20_0 / tech["ma20"][max(0, t0 - 10), j] - 1.0) if t0 >= 10 else np.nan
        r["ma60_slope_10d"] = float(ma60_0 / tech["ma60"][max(0, t0 - 10), j] - 1.0) if t0 >= 10 else np.nan
        r["bull_ma_stack"] = 1.0 if (c0 > ma10_0 > ma20_0 > ma60_0) else 0.0

        c_p20 = C[max(0, t0 - 20):t0, j]
        h_20 = H[max(0, t0 - 19):t0 + 1, j]
        l_20 = L[max(0, t0 - 19):t0 + 1, j]
        r["amp_20d"] = float(np.nanmean((h_20 - l_20) / np.maximum(c_p20, 1e-6))) if len(c_p20) == len(h_20) else np.nan
        r1_20 = tech["ret_1d"][max(0, t0 - 19):t0 + 1, j]
        r["up5pct_days_20d"] = float(np.sum(r1_20 >= 0.05))
        r["board_20cm_share"] = 1.0 if tech["board_20cm"][j] else 0.0
        fmv = mats["float_mv_yi"][t0, j]
        r["float_mv_yi"] = float(fmv) if np.isfinite(fmv) else np.nan

        # SW industry & Three-Layer Heat
        i1, i2, i3 = int(sw1_mat[t0, j]), int(sw2_mat[t0, j]), int(sw3_mat[t0, j])
        sw1_nm = sw1_list[i1] if i1 >= 0 else None
        sw2_nm = sw2_list[i2] if i2 >= 0 else None
        sw3_nm = sw3_list[i3] if i3 >= 0 else None
        r["sw1"] = sw1_nm
        r["sw2"] = sw2_nm
        r["sw3"] = sw3_nm

        s2_col = sw2_idx.get(sw2_nm, -1) if sw2_nm else -1
        s3_col = sw3_idx.get(sw3_nm, -1) if sw3_nm else -1
        if s2_col >= 0:
            s2_map_cols = {
                "sw2_rank_ret20": "cs_rank_ex3_ret20",
                "sw2_rank_ret60": "cs_rank_ex3_ret60",
                "sw2_pct_above_ma20": "pct_above_ma20",
                "sw2_ex3_pct_above_ma20": "ex_top3_pct_above_ma20",
                "sw2_new_high_60d_pct": "new_high_60d_pct",
                "sw2_amt_share_surge_5v60": "ind_amt_share_surge_5v60",
                "sw2_desoe_rank": "desoe_strength_rank",
                "inst_ind_lead_z_3layer": "inst_ind_lead_z_3layer",
                "retail_lag_z": "retail_lag_z",
                "inst_lead_minus_retail_lag_3layer": "inst_lead_minus_retail_lag_3layer",
                "early_inst_golden_flag": "early_inst_golden_flag",
                "flash_x_ir_resonance": "flash_x_ir_resonance",
                "heat_z_60d": "heat_z_60d",
                "top3_streak_days": "top3_streak_days",
                "sw2_ew_ret_20d": "sw2_ew_ret_20d",
            }
            for out_k, src_k in s2_map_cols.items():
                val = sw2_mats[src_k][t0, s2_col]
                r[out_k] = float(val) if np.isfinite(val) else np.nan
            r["delta20_sw2_rank_ret20"] = float(sw2_mats["cs_rank_ex3_ret20"][t0, s2_col] - sw2_mats["cs_rank_ex3_ret20"][t_20, s2_col]) if np.isfinite(sw2_mats["cs_rank_ex3_ret20"][t_20, s2_col]) else np.nan
            r["delta20_inst_ind_lead_z_3layer"] = float(sw2_mats["inst_ind_lead_z_3layer"][t0, s2_col] - sw2_mats["inst_ind_lead_z_3layer"][t_20, s2_col]) if np.isfinite(sw2_mats["inst_ind_lead_z_3layer"][t_20, s2_col]) else np.nan
        else:
            for k in ["sw2_rank_ret20", "sw2_rank_ret60", "sw2_pct_above_ma20", "sw2_ex3_pct_above_ma20",
                      "sw2_new_high_60d_pct", "sw2_amt_share_surge_5v60", "sw2_desoe_rank",
                      "inst_ind_lead_z_3layer", "retail_lag_z", "inst_lead_minus_retail_lag_3layer",
                      "early_inst_golden_flag", "flash_x_ir_resonance", "heat_z_60d", "top3_streak_days",
                      "sw2_ew_ret_20d", "delta20_sw2_rank_ret20", "delta20_inst_ind_lead_z_3layer"]:
                r[k] = np.nan

        r["sw3_rank_ret20"] = float(sw3_rank20[t0, s3_col]) if (s3_col >= 0 and np.isfinite(sw3_rank20[t0, s3_col])) else np.nan

        # Top-50 PM Holdings (strictly pit_avail_date <= T0)
        pm_pos = int(np.searchsorted(pm_dates, d0, side="right")) - 1
        if pm_pos >= 0:
            hold, new_heavy, chg_pp = pm_snap[pm_dates[pm_pos]].get(code, (0, 0, 0.0))
        else:
            hold, new_heavy, chg_pp = 0, 0, 0.0
        r["n_top_pm_hold"] = float(hold)
        r["pct_1_to_5_pm"] = 1.0 if (1 <= hold <= 5) else 0.0
        r["pct_0_pm"] = 1.0 if hold == 0 else 0.0
        r["pct_ge6_pm"] = 1.0 if hold >= 6 else 0.0
        r["n_top_pm_new_or_heavy_add"] = float(new_heavy)
        r["sum_weight_chg_pp"] = float(chg_pp)

        # Broker coverage count acceleration (ZERO valuation/rating)
        br_rec = br_by_code.get(code)
        if br_rec is not None:
            b_dates, b_fc = br_rec
            hi = int(np.searchsorted(b_dates, d0, side="right"))
            lo20 = int(np.searchsorted(b_dates, d_20_lo, side="left"))
            lo60 = int(np.searchsorted(b_dates, d_60_lo, side="left"))
            c20 = hi - lo20
            c60 = hi - lo60
            has_fc = 1.0 if (c60 > 0 and np.any(b_fc[lo60:hi])) else 0.0
            accel = c20 / (c60 / 3.0 + 0.5)
        else:
            c20, c60, has_fc, accel = 0, 0, 0.0, 0.0
        r["broker_cnt_20d"] = float(c20)
        r["broker_cnt_60d"] = float(c60)
        r["broker_accel_20v60"] = float(accel)
        r["has_first_cov_60d"] = float(has_fc)

        # Concept first-add (strictly pit_avail_date <= T0)
        k_arr = kpl_by_code.get(code)
        r["kpl_first_add_60d_rate"] = 1.0 if (k_arr is not None and np.searchsorted(k_arr, d0, side="right") > np.searchsorted(k_arr, d_60_lo, side="left")) else 0.0
        ir_arr = ir_by_code.get(code)
        r["ir_concept_60d_rate"] = 1.0 if (ir_arr is not None and np.searchsorted(ir_arr, d0, side="right") > np.searchsorted(ir_arr, d_60_lo, side="left")) else 0.0

        # US Cross-Asset Mapping (strictly date_us < T0)
        bkt_code = SW1_TO_BKT.get(sw1_nm) if sw1_nm else None
        if bkt_code and bkt_code in bkt_map and t0 >= 60:
            bi = bkt_map[bkt_code]
            ur20 = float(cn_bkt_r20[t0, bi])
            ur60 = float(cn_bkt_r60[t0, bi])
            un120 = float(cn_bkt_near120[t0, bi])
            r["us_bkt_ret20"] = ur20 if np.isfinite(ur20) else np.nan
            r["us_bkt_ret60"] = ur60 if np.isfinite(ur60) else np.nan
            r["us_bkt_near_120h"] = un120 if np.isfinite(un120) else np.nan
            r20_stk = tech["ret_20d"][t0, j]
            r["us_cn_scissors_20d"] = float(ur20 - r20_stk) if (np.isfinite(ur20) and np.isfinite(r20_stk)) else np.nan
            s_r1 = tech["ret_1d"][t0 - 59:t0 + 1, j]
            u_r1 = cn_bkt_r1[t0 - 59:t0 + 1, bi]
            ok_c = np.isfinite(s_r1) & np.isfinite(u_r1)
            if ok_c.sum() >= 30 and np.std(s_r1[ok_c]) > 1e-8 and np.std(u_r1[ok_c]) > 1e-8:
                r["corr60_us_cn"] = float(np.corrcoef(s_r1[ok_c], u_r1[ok_c])[0, 1])
            else:
                r["corr60_us_cn"] = np.nan
        else:
            for k in ["us_bkt_ret20", "us_bkt_ret60", "us_bkt_near_120h", "us_cn_scissors_20d", "corr60_us_cn"]:
                r[k] = np.nan

        # Retail community crowding at T0
        rc = retail_map.get((code, d0), {})
        r["xq_5d_vs_60d"] = rc.get("xq_5d_vs_60d", np.nan)
        r["guba_5d_vs_60d"] = rc.get("guba_5d_vs_60d", np.nan)
        r["guba_euph"] = rc.get("guba_euph", np.nan)


def analyze_peak_vs_trough_and_exits(leaders, fake_breakouts, dates, mats, tech, sw2_mat, sw2_list, sw2_idx, sw2_mats, retail_map):
    O, H, L, C, V = mats["O"], mats["H"], mats["L"], mats["C"], mats["V"]
    T, N = C.shape
    ma10, ma20, ma30, ma60 = tech["ma10"], tech["ma20"], tech["ma30"], tech["ma60"]
    vol20, ret_1d, turn_5v60 = tech["vol20"], tech["ret_1d"], tech["turn_5v60"]
    ma20_s5, ma30_s5 = tech["ma20_slope_5d"], tech["ma30_slope_5d"]

    def get_sw2_col(t, j):
        i2 = int(sw2_mat[t, j])
        if i2 < 0:
            return -1
        return sw2_idx.get(sw2_list[i2], -1)

    # 1. Peak [Peak-5d .. Peak+10d] vs Deepest Mid-Trend Washout Trough before peak
    peak_stats = []
    trough_stats = []
    for ld in leaders:
        t0, tp, j = ld["t0"], ld["t_peak"], ld["j"]
        code = ld["ticker"][:6]
        # Find deepest mid-trend washout trough in [t0+2 .. tp-3]
        if tp - t0 >= 6:
            run_c = C[t0 + 1:tp - 2, j]
            run_max = np.maximum.accumulate(np.where(np.isfinite(run_c), run_c, 0.0))
            dd = run_c / np.maximum(run_max, 1e-6) - 1.0
            tr_rel = int(np.argmin(dd))
            t_tr = t0 + 1 + tr_rel
        else:
            t_tr = max(t0 + 1, tp - 3)
        ld["t_trough"] = t_tr
        ld["trough_date"] = str(dates[t_tr])

        # Evaluate indicator rates inside [tp-5 .. tp+10] vs [t_tr-3 .. t_tr+2]
        def eval_zone(t_a, t_b, t_center):
            t_a = max(t0 + 1, t_a)
            t_b = min(T - 1, t_b)
            ts_z = np.arange(t_a, t_b + 1)
            c_z, o_z, h_z, v_z = C[ts_z, j], O[ts_z, j], H[ts_z, j], V[ts_z, j]
            r1_z, v20_z = ret_1d[ts_z, j], vol20[ts_z, j]
            heavy_bear = np.any((r1_z <= -0.04) & (c_z < o_z) & (v_z >= 1.8 * v20_z))
            upper_climax = np.any(((h_z - c_z) / np.maximum(c_z, 1e-6) >= 0.05) & (v_z >= 2.0 * v20_z))
            turn_climax = float(np.nanmax(turn_5v60[ts_z, j])) if np.any(np.isfinite(turn_5v60[ts_z, j])) else np.nan
            brk_ma10 = np.any(c_z < ma10[ts_z, j])
            brk_ma20 = np.any(c_z < ma20[ts_z, j])
            brk_ma30 = np.any(c_z < ma30[ts_z, j])
            brk_ma20_sneg = np.any((c_z < ma20[ts_z, j]) & (ma20_s5[ts_z, j] < 0))
            brk_ma30_sneg = np.any((c_z < ma30[ts_z, j]) & (ma30_s5[ts_z, j] < 0))

            s2_t0 = get_sw2_col(t0, j)
            r20_t0 = float(sw2_mats["cs_rank_ex3_ret20"][t0, s2_t0]) if s2_t0 >= 0 else np.nan
            p95_hit, esc_hit, rlag_hi, sec_lt40, sec_drop30 = False, False, False, False, False
            for t in ts_z:
                sc = get_sw2_col(t, j)
                if sc >= 0:
                    if sw2_mats["ind_rep_crowding_p95_flag"][t, sc] == 1:
                        p95_hit = True
                    if sw2_mats["ind_rep_crowding_escape_alarm"][t, sc] == 1:
                        esc_hit = True
                    if sw2_mats["retail_lag_pct_rank"][t, sc] >= 0.85:
                        rlag_hi = True
                    if sw2_mats["pct_above_ma20"][t, sc] < 0.40:
                        sec_lt40 = True
                    if np.isfinite(r20_t0) and (r20_t0 - sw2_mats["cs_rank_ex3_ret20"][t, sc] >= 0.30):
                        sec_drop30 = True

            rc = retail_map.get((code, dates[t_center]), {})
            return {
                "heavy_vol_bear_bar": float(heavy_bear),
                "upper_shadow_climax": float(upper_climax),
                "turn_5d_vs_60d_max": turn_climax,
                "close_lt_ma10": float(brk_ma10),
                "close_lt_ma20": float(brk_ma20),
                "close_lt_ma30": float(brk_ma30),
                "ma20_brk_and_slope_neg": float(brk_ma20_sneg),
                "ma30_brk_and_slope_neg": float(brk_ma30_sneg),
                "ind_rep_crowding_p95": float(p95_hit),
                "ind_rep_crowding_escape": float(esc_hit),
                "retail_lag_pct_ge85": float(rlag_hi),
                "sw2_pct_ma20_lt40": float(sec_lt40),
                "sw2_rank_drop_ge30pp": float(sec_drop30),
                "xq_5d_vs_60d": rc.get("xq_5d_vs_60d", np.nan),
                "guba_5d_vs_60d": rc.get("guba_5d_vs_60d", np.nan),
                "guba_euph": rc.get("guba_euph", np.nan),
            }

        peak_stats.append(eval_zone(tp - 5, tp + 10, tp))
        trough_stats.append(eval_zone(t_tr - 3, t_tr + 2, t_tr))

    # 2. Simulate 8 Exit Architectures on Leaders + Fake Breakouts
    RULES = [
        "EX1_MA10_Close",
        "EX2_MA20_Close",
        "EX3_MA20_SlopeNeg_Break",
        "EX4_HeavyVol_MA20_or_MA30",
        "EX5_MA30_Trail",
        "EX6_Trail_18pct_From_Peak",
        "EX7_Staged50_ClimaxTrim_MA30_Trail",
        "EX8_Staged50_SectorCollapse_MA30_MA60",
    ]

    def sim_cohort(cohort_rows, is_leader=True):
        res = {rname: [] for rname in RULES}
        for row in cohort_rows:
            t0, j = row["t0"], row["j"]
            if t0 + 2 >= T:
                continue
            entry_px = float(O[t0 + 1, j])
            if not np.isfinite(entry_px) or entry_px <= 0:
                continue
            t_end = min(T - 1, t0 + 150)
            pk_close = float(np.nanmax(C[t0 + 1:t_end + 1, j]))
            peak_gain = max(pk_close / entry_px - 1.0, 1e-4)

            # Precompute sw2 series for [t0..t_end]
            s2_t0 = get_sw2_col(t0, j)
            rank_t0 = float(sw2_mats["cs_rank_ex3_ret20"][t0, s2_t0]) if s2_t0 >= 0 else np.nan
            run_max_rank = rank_t0 if np.isfinite(rank_t0) else 0.0

            for rname in RULES:
                run_max_c = float(C[t0 + 1, j])
                sold_half = False
                half1_px = None
                exit_px_full = None
                exit_t = t_end

                for t in range(t0 + 1, t_end + 1):
                    ct = float(C[t, j])
                    ot = float(O[t, j])
                    ht = float(H[t, j])
                    vt = float(V[t, j])
                    if not np.isfinite(ct):
                        continue
                    if ct > run_max_c:
                        run_max_c = ct
                    gain_now = ct / entry_px - 1.0
                    max_gain_so_far = run_max_c / entry_px - 1.0

                    sc = get_sw2_col(t, j)
                    if sc >= 0 and np.isfinite(sw2_mats["cs_rank_ex3_ret20"][t, sc]):
                        rk = float(sw2_mats["cs_rank_ex3_ret20"][t, sc])
                        if rk > run_max_rank:
                            run_max_rank = rk
                        rk_drop = run_max_rank - rk
                        p95_f = sw2_mats["ind_rep_crowding_p95_flag"][t, sc] == 1
                        esc_f = sw2_mats["ind_rep_crowding_escape_alarm"][t, sc] == 1
                        rlag_p = sw2_mats["retail_lag_pct_rank"][t, sc]
                        sw2_ma20_p = sw2_mats["pct_above_ma20"][t, sc]
                    else:
                        rk_drop, p95_f, esc_f, rlag_p, sw2_ma20_p = 0.0, False, False, 0.5, 0.5

                    trigger_full = False
                    trigger_half = False

                    if rname == "EX1_MA10_Close":
                        trigger_full = np.isfinite(ma10[t, j]) and (ct < ma10[t, j])
                    elif rname == "EX2_MA20_Close":
                        trigger_full = np.isfinite(ma20[t, j]) and (ct < ma20[t, j])
                    elif rname == "EX3_MA20_SlopeNeg_Break":
                        trigger_full = np.isfinite(ma20[t, j]) and (ct < ma20[t, j]) and (ma20_s5[t, j] < 0)
                    elif rname == "EX4_HeavyVol_MA20_or_MA30":
                        hv_ma20 = np.isfinite(ma20[t, j]) and (ct < ma20[t, j]) and (vt >= 1.5 * vol20[t, j]) and (ret_1d[t, j] <= -0.03)
                        brk30 = np.isfinite(ma30[t, j]) and (ct < ma30[t, j])
                        trigger_full = hv_ma20 or brk30
                    elif rname == "EX5_MA30_Trail":
                        trigger_full = np.isfinite(ma30[t, j]) and (ct < ma30[t, j])
                    elif rname == "EX6_Trail_18pct_From_Peak":
                        trigger_full = ct <= run_max_c * 0.82
                    elif rname == "EX7_Staged50_ClimaxTrim_MA30_Trail":
                        if (max_gain_so_far < 0.15) and (gain_now <= -0.12):
                            trigger_full = True
                        else:
                            if (not sold_half) and (gain_now >= 0.40):
                                heavy_b = (ret_1d[t, j] <= -0.04) and (ct < ot) and (vt >= 1.8 * vol20[t, j])
                                up_sh = ((ht - ct) / max(ct, 1e-6) >= 0.05) and (vt >= 2.0 * vol20[t, j])
                                if heavy_b or up_sh or p95_f or (np.isfinite(rlag_p) and rlag_p >= 0.95):
                                    trigger_half = True
                            brk30_sn = np.isfinite(ma30[t, j]) and (ct < ma30[t, j]) and (ma30_s5[t, j] < 0)
                            brk60 = np.isfinite(ma60[t, j]) and (ct < ma60[t, j])
                            if brk30_sn or brk60:
                                trigger_full = True
                    elif rname == "EX8_Staged50_SectorCollapse_MA30_MA60":
                        if (max_gain_so_far < 0.15) and (gain_now <= -0.12):
                            trigger_full = True
                        else:
                            if (not sold_half) and (gain_now >= 0.40):
                                if (np.isfinite(sw2_ma20_p) and sw2_ma20_p < 0.40) or (rk_drop >= 0.30) or esc_f:
                                    trigger_half = True
                            brk30_sn = np.isfinite(ma30[t, j]) and (ct < ma30[t, j]) and (ma30_s5[t, j] < 0)
                            brk60 = np.isfinite(ma60[t, j]) and (ct < ma60[t, j])
                            if brk30_sn or brk60:
                                trigger_full = True

                    exec_px = float(O[t + 1, j]) if (t + 1 <= t_end and np.isfinite(O[t + 1, j]) and O[t + 1, j] > 0) else ct
                    if trigger_full:
                        exit_px_full = exec_px
                        exit_t = min(t + 1, t_end)
                        break
                    if trigger_half and (not sold_half):
                        sold_half = True
                        half1_px = exec_px

                if exit_px_full is None:
                    exit_px_full = float(C[t_end, j])
                    exit_t = t_end

                if sold_half and half1_px is not None:
                    blended_px = 0.5 * half1_px + 0.5 * exit_px_full
                else:
                    blended_px = exit_px_full

                net_ret = (blended_px / entry_px) * (1.0 - 0.003) - 1.0
                cap_pct = net_ret / peak_gain if is_leader else np.nan
                res[rname].append({
                    "net_ret": float(net_ret),
                    "peak_gain": float(peak_gain),
                    "capture_pct": float(cap_pct) if np.isfinite(cap_pct) else np.nan,
                    "hold_days": int(exit_t - (t0 + 1)),
                    "early_shakeout": bool(is_leader and (net_ret < 0.35 * peak_gain)),
                    "staged_trimmed": bool(sold_half),
                })
        return res

    leader_sim = sim_cohort(leaders, is_leader=True)
    fb_sim = sim_cohort(fake_breakouts, is_leader=False)
    return peak_stats, trough_stats, leader_sim, fb_sim


def summarize_feature_distributions(cohorts_dict, feature_list):
    out = {}
    for feat in feature_list:
        out[feat] = {}
        for cname, rows in cohorts_dict.items():
            vals = np.array([r.get(feat, np.nan) for r in rows], dtype=np.float64)
            v = vals[np.isfinite(vals)]
            if len(v) == 0:
                out[feat][cname] = {"n": 0, "mean": None, "p25": None, "median": None, "p75": None}
            else:
                out[feat][cname] = {
                    "n": int(len(v)),
                    "mean": round(float(np.mean(v)), 4),
                    "p25": round(float(np.percentile(v, 25)), 4),
                    "median": round(float(np.median(v)), 4),
                    "p75": round(float(np.percentile(v, 75)), 4),
                }
    return out


def compute_separation_table(pos_rows, neg_rows, feature_list):
    table = []
    for feat in feature_list:
        xp = [r.get(feat, np.nan) for r in pos_rows]
        xn = [r.get(feat, np.nan) for r in neg_rows]
        st = fast_auroc_and_d(xp, xn)
        if st["auroc"] is not None:
            st["abs_auc_edge"] = round(abs(st["auroc"] - 0.5), 4)
            st["feature"] = feat
            table.append(st)
    table.sort(key=lambda x: x["abs_auc_edge"], reverse=True)
    return table


def main():
    t_start = time.time()
    print("[1/6] Loading pure non-financial price & ST/float_mv matrices...")
    dates, tickers, mats = load_price_matrices()
    print(f"  Price matrix: T={len(dates)}, N={len(tickers)}, RSS={rss_mb()} MB")

    print("[2/6] Computing vectorized technical features & selecting cohorts...")
    tech = compute_tech_matrices(dates, tickers, mats)
    sw1_list, sw2_list, sw3_list, sw1_mat, sw2_mat, sw3_mat = build_pit_industry_mats(dates, tickers)
    leaders, slow_bottom, slow_defensive, fake_breakouts = select_cohorts(dates, tickers, mats["C"], tech, sw1_list, sw1_mat)
    for k_drop in ["TURN", "isST"]:
        mats.pop(k_drop, None)
    for k_drop in ["is_ignition", "eligible", "fwd_ret_60d", "fwd_ret_to_end"]:
        tech.pop(k_drop, None)
    gc.collect()
    print(f"  Cohorts: leaders={len(leaders)}, slow_bottom={len(slow_bottom)}, slow_defensive={len(slow_defensive)}, fake_breakouts={len(fake_breakouts)}, RSS={rss_mb()} MB")

    print("[3/6] Loading SW2/SW3 heat, US buckets, Top-50 PM, Broker counts, Concept first-add...")
    sw2_idx, sw2_mats, sw3_idx, sw3_rank20 = load_sw2_sw3_mats(dates)
    bkt_names, cn_bkt_r1, cn_bkt_r20, cn_bkt_r60, cn_bkt_near120 = load_us_bucket_mats(dates)
    pm_bundle, br_by_code, concept_bundle = load_pm_broker_concept(dates)

    # Pre-determine leader troughs for retail query
    C_mat = mats["C"]
    T_len = len(dates)
    for ld in leaders:
        t0, tp, j = ld["t0"], ld["t_peak"], ld["j"]
        if tp - t0 >= 6:
            run_c = C_mat[t0 + 1:tp - 2, j]
            run_max = np.maximum.accumulate(np.where(np.isfinite(run_c), run_c, 0.0))
            dd = run_c / np.maximum(run_max, 1e-6) - 1.0
            t_tr = t0 + 1 + int(np.argmin(dd))
        else:
            t_tr = max(t0 + 1, tp - 3)
        ld["t_trough"] = t_tr
        ld["trough_date"] = str(dates[t_tr])

    print("[4/6] Querying SQLite retail crowding (?mode=ro, strictly time <= T 15:00:00)...")
    pairs = set()
    for grp in (leaders, slow_bottom, slow_defensive, fake_breakouts):
        for r in grp:
            pairs.add((r["ticker"][:6], r["t0_date"]))
    for ld in leaders:
        pairs.add((ld["ticker"][:6], ld["peak_date"]))
        pairs.add((ld["ticker"][:6], ld["trough_date"]))
    retail_map = query_retail_crowding(pairs)
    print(f"  Queried {len(pairs)} stock-day pairs, RSS={rss_mb()} MB")

    print("[5/6] Enriching entry DNA & running Peak/Trough + 8 Exit Simulations...")
    C_r = mats["C"]
    rs_cache = {}
    uniq_ts = sorted({r["t0"] for grp in (leaders, slow_bottom, slow_defensive, fake_breakouts) for r in grp}
                     | {max(0, r["t0"] - 20) for grp in (leaders, slow_bottom, slow_defensive, fake_breakouts) for r in grp})
    for t_u in uniq_ts:
        r20_u = C_r[t_u] / C_r[t_u - 20] - 1.0 if t_u >= 20 else np.full(C_r.shape[1], np.nan)
        r60_u = C_r[t_u] / C_r[t_u - 60] - 1.0 if t_u >= 60 else np.full(C_r.shape[1], np.nan)
        r120_u = C_r[t_u] / C_r[t_u - 120] - 1.0 if t_u >= 120 else np.full(C_r.shape[1], np.nan)
        rs_cache[t_u] = (
            pd.Series(r20_u).rank(pct=True).to_numpy(dtype=np.float32),
            pd.Series(r60_u).rank(pct=True).to_numpy(dtype=np.float32),
            pd.Series(r120_u).rank(pct=True).to_numpy(dtype=np.float32),
        )
    for grp in (leaders, slow_bottom, slow_defensive, fake_breakouts):
        enrich_cohort_rows(
            grp, dates, mats, tech, sw1_list, sw2_list, sw3_list, sw1_mat, sw2_mat, sw3_mat,
            sw2_idx, sw2_mats, sw3_idx, sw3_rank20, bkt_names, cn_bkt_r1, cn_bkt_r20, cn_bkt_r60, cn_bkt_near120,
            pm_bundle, br_by_code, concept_bundle, retail_map, rs_cache=rs_cache,
        )
    mats.pop("A", None)
    del rs_cache
    gc.collect()

    peak_stats, trough_stats, leader_sim, fb_sim = analyze_peak_vs_trough_and_exits(
        leaders, fake_breakouts, dates, mats, tech, sw2_mat, sw2_list, sw2_idx, sw2_mats, retail_map
    )

    ENTRY_FEATURES = [
        "rs_20d_pct", "rs_60d_pct", "rs_120d_pct", "dist_high_60d", "dist_high_120d", "dist_high_250d",
        "pos_120d", "pos_250d", "vol_ratio_5v20", "amt_surge_5v20", "amt_surge_20v60",
        "ma10_slope_5d", "ma20_slope_10d", "ma60_slope_10d", "bull_ma_stack", "amp_20d",
        "up5pct_days_20d", "board_20cm_share", "float_mv_yi", "amt20_yi",
        "delta20_rs_20d_pct", "delta20_amt_surge_20v60",
        "sw2_rank_ret20", "sw2_rank_ret60", "sw3_rank_ret20", "sw2_pct_above_ma20",
        "sw2_ex3_pct_above_ma20", "sw2_new_high_60d_pct", "sw2_amt_share_surge_5v60", "sw2_desoe_rank",
        "delta20_sw2_rank_ret20",
        "inst_ind_lead_z_3layer", "retail_lag_z", "inst_lead_minus_retail_lag_3layer",
        "early_inst_golden_flag", "flash_x_ir_resonance", "heat_z_60d", "top3_streak_days",
        "delta20_inst_ind_lead_z_3layer",
        "n_top_pm_hold", "pct_1_to_5_pm", "pct_0_pm", "pct_ge6_pm", "n_top_pm_new_or_heavy_add", "sum_weight_chg_pp",
        "broker_cnt_20d", "broker_cnt_60d", "broker_accel_20v60", "has_first_cov_60d",
        "kpl_first_add_60d_rate", "ir_concept_60d_rate",
        "us_bkt_ret20", "us_bkt_ret60", "us_bkt_near_120h", "us_cn_scissors_20d", "corr60_us_cn",
        "xq_5d_vs_60d", "guba_5d_vs_60d", "guba_euph",
    ]

    def split_era(rows, era):
        return [r for r in rows if r["era"] == era]

    entry_comparisons = {}
    separation_rankings = {}
    for era_key, era_filter in [("pooled_2022_2026", None), ("train_2022_2024", "2022_2024"), ("blind_oos_2025_2026", "2025_2026")]:
        c_dict = {
            "leaders": leaders if era_filter is None else split_era(leaders, era_filter),
            "slow_bottom": slow_bottom if era_filter is None else split_era(slow_bottom, era_filter),
            "slow_defensive": slow_defensive if era_filter is None else split_era(slow_defensive, era_filter),
            "fake_breakout": fake_breakouts if era_filter is None else split_era(fake_breakouts, era_filter),
        }
        entry_comparisons[era_key] = summarize_feature_distributions(c_dict, ENTRY_FEATURES)
        sep_slow = compute_separation_table(c_dict["leaders"], c_dict["slow_bottom"], ENTRY_FEATURES)
        sep_fb = compute_separation_table(c_dict["leaders"], c_dict["fake_breakout"], ENTRY_FEATURES)
        separation_rankings[era_key] = {
            "leader_vs_slow_top15": sep_slow[:15],
            "leader_vs_fake_breakout_top15": sep_fb[:15],
            "leader_vs_slow_all": sep_slow,
            "leader_vs_fake_breakout_all": sep_fb,
        }

    # Peak vs Trough summary
    PEAK_KEYS = [
        "heavy_vol_bear_bar", "upper_shadow_climax", "turn_5d_vs_60d_max",
        "close_lt_ma10", "close_lt_ma20", "close_lt_ma30",
        "ma20_brk_and_slope_neg", "ma30_brk_and_slope_neg",
        "ind_rep_crowding_p95", "ind_rep_crowding_escape", "retail_lag_pct_ge85",
        "sw2_pct_ma20_lt40", "sw2_rank_drop_ge30pp",
        "xq_5d_vs_60d", "guba_5d_vs_60d", "guba_euph",
    ]
    peak_vs_trough = {}
    for k in PEAK_KEYS:
        pv = np.array([x[k] for x in peak_stats], dtype=np.float64)
        tv = np.array([x[k] for x in trough_stats], dtype=np.float64)
        pv_ok = pv[np.isfinite(pv)]
        tv_ok = tv[np.isfinite(tv)]
        peak_vs_trough[k] = {
            "peak_zone_mean": round(float(np.mean(pv_ok)), 4) if len(pv_ok) else None,
            "peak_zone_median": round(float(np.median(pv_ok)), 4) if len(pv_ok) else None,
            "trough_zone_mean": round(float(np.mean(tv_ok)), 4) if len(tv_ok) else None,
            "trough_zone_median": round(float(np.median(tv_ok)), 4) if len(tv_ok) else None,
            "peak_minus_trough_mean": round(float(np.mean(pv_ok) - np.mean(tv_ok)), 4) if (len(pv_ok) and len(tv_ok)) else None,
            "n_peak": int(len(pv_ok)),
            "n_trough": int(len(tv_ok)),
        }

    # Exit rules benchmark
    exit_benchmark = {}
    for rname in leader_sim:
        ld_arr = leader_sim[rname]
        fb_arr = fb_sim[rname]
        ld_rets = np.array([x["net_ret"] for x in ld_arr])
        ld_caps = np.array([x["capture_pct"] for x in ld_arr])
        ld_shake = np.mean([x["early_shakeout"] for x in ld_arr])
        ld_hold = np.median([x["hold_days"] for x in ld_arr])
        fb_rets = np.array([x["net_ret"] for x in fb_arr])

        comb_rets = np.concatenate([ld_rets, fb_rets])
        wins = comb_rets[comb_rets > 0]
        losses = comb_rets[comb_rets <= 0]
        payoff = (np.mean(wins) / abs(np.mean(losses))) if (len(wins) and len(losses) and abs(np.mean(losses)) > 1e-8) else None

        # Also 1:3 realistic breakout base-rate weighted expectancy (25% true leader, 75% fake breakout)
        w_exp = 0.25 * float(np.mean(ld_rets)) + 0.75 * float(np.mean(fb_rets))

        exit_benchmark[rname] = {
            "leaders": {
                "n": int(len(ld_rets)),
                "median_net_ret": round(float(np.median(ld_rets)), 4),
                "mean_net_ret": round(float(np.mean(ld_rets)), 4),
                "median_profit_capture_pct": round(float(np.median(ld_caps)), 4),
                "mean_profit_capture_pct": round(float(np.mean(ld_caps)), 4),
                "pct_leaders_capture_ge_70pct": round(float(np.mean(ld_caps >= 0.70)), 4),
                "pct_leaders_capture_ge_60pct": round(float(np.mean(ld_caps >= 0.60)), 4),
                "early_washout_shakeout_rate": round(float(ld_shake), 4),
                "median_hold_days": int(ld_hold),
                "staged_trim_trigger_rate": round(float(np.mean([x["staged_trimmed"] for x in ld_arr])), 4),
            },
            "fake_breakouts": {
                "n": int(len(fb_rets)),
                "median_net_ret": round(float(np.median(fb_rets)), 4),
                "mean_net_ret": round(float(np.mean(fb_rets)), 4),
                "win_rate": round(float(np.mean(fb_rets > 0)), 4),
            },
            "combined_raw": {
                "mean_expectancy": round(float(np.mean(comb_rets)), 4),
                "win_rate": round(float(np.mean(comb_rets > 0)), 4),
                "payoff_ratio": round(float(payoff), 4) if payoff is not None else None,
            },
            "realistic_25pct_hit_expectancy": round(w_exp, 4),
        }

    # Spotlight Leaders report
    leader_by_tk = {}
    for ld in leaders:
        leader_by_tk.setdefault(ld["ticker"], []).append(ld)
    spotlight_report = {}
    for tk, nm in SPOTLIGHT_TICKERS.items():
        runs = leader_by_tk.get(tk, [])
        clean_runs = []
        for r in runs:
            clean_runs.append({
                "quarter": r["quarter"],
                "q_rank": r["q_rank"],
                "t0_date": r["t0_date"],
                "peak_date": r["peak_date"],
                "trough_date": r["trough_date"],
                "max_ret_30_90d": round(r["max_ret_30_90d"], 4),
                "peak_days": r["peak_days"],
                "sw1": r["sw1"],
                "sw2": r["sw2"],
                "rs_20d_pct": round(r["rs_20d_pct"], 4) if np.isfinite(r["rs_20d_pct"]) else None,
                "dist_high_60d": round(r["dist_high_60d"], 4) if np.isfinite(r["dist_high_60d"]) else None,
                "amt_surge_20v60": round(r["amt_surge_20v60"], 4) if np.isfinite(r["amt_surge_20v60"]) else None,
                "sw2_rank_ret20": round(r["sw2_rank_ret20"], 4) if np.isfinite(r["sw2_rank_ret20"]) else None,
                "inst_ind_lead_z_3layer": round(r["inst_ind_lead_z_3layer"], 4) if np.isfinite(r["inst_ind_lead_z_3layer"]) else None,
                "n_top_pm_hold": int(r["n_top_pm_hold"]),
                "broker_cnt_20d": int(r["broker_cnt_20d"]),
                "broker_accel_20v60": round(r["broker_accel_20v60"], 4),
                "us_bkt_ret20": round(r["us_bkt_ret20"], 4) if np.isfinite(r["us_bkt_ret20"]) else None,
            })
        spotlight_report[tk] = {
            "name": nm,
            "appeared_in_top10_per_q": len(clean_runs) > 0,
            "n_appearances": len(clean_runs),
            "runs": clean_runs,
        }

    # Build v5_actionable_blueprint dynamically from empirical findings
    best_exit_cap = max(exit_benchmark.items(), key=lambda kv: kv[1]["leaders"]["median_profit_capture_pct"])
    best_exit_exp = max(exit_benchmark.items(), key=lambda kv: kv[1]["realistic_25pct_hit_expectancy"])
    top_fb_disc = separation_rankings["pooled_2022_2026"]["leader_vs_fake_breakout_top15"][:7]
    top_slow_disc = separation_rankings["pooled_2022_2026"]["leader_vs_slow_top15"][:7]

    blueprint = {
        "purpose": "Pure non-financial V5.1-S2 (SW2/SW3 mainline + rotation) & V5.1-S3 (single-slot leader sniper) ruleset — 100% ZERO financials/valuation.",
        "v5_entry_golden_dna": {
            "top_leader_vs_fake_breakout_discriminators": [
                {"feature": x["feature"], "auroc": x["auroc"], "leader_med": x["med_pos"], "fake_breakout_med": x["med_neg"]}
                for x in top_fb_disc
            ],
            "top_leader_vs_slow_discriminators": [
                {"feature": x["feature"], "auroc": x["auroc"], "leader_med": x["med_pos"], "slow_med": x["med_neg"]}
                for x in top_slow_disc
            ],
            "recommended_hard_and_scoring_gates": [
                "1. Liquidity & Non-ST Gate: isST == 0, listing_days >= 120, amt20_yi >= 2.0, not one-word limit-up at T0 or T0+1 open.",
                "2. Causal Trend Ignition: dist_high_60d >= -0.08 (near 60d high) OR fresh MA20 cross with ret_5d > +2%, plus bull_ma_stack or MA20_slope_10d > 0.",
                "3. Volume/Turnover Impulse: amt_surge_20v60 & vol_ratio_5v20 confirmation (avoid low-volume fake breakouts).",
                "4. SW2/SW3 Sector Resonance (V5.1-S2 Core): sw2_rank_ret20 & sw2_pct_above_ma20 & desoe_strength_rank elevated; avoid isolated stocks in lagging sectors.",
                "5. Three-Layer Institutional Lead (V5.1-S2/S3 Edge): inst_lead_minus_retail_lag_3layer > 0 and inst_ind_lead_z_3layer > 0 (institutions leading before retail crowding spikes).",
                "6. Non-Financial Attention & PM Sweet Spot: Top-50 PM holding in 1-to-5 sweet spot or broker_accel_20v60 > 1.0 / concept first-add impulse.",
                "7. US Cross-Asset Tailwind (V5.1-S3 Global Agnostic): Mapped US bucket ret20 > 0 or near 120d high with positive stock/sector coupling.",
            ],
        },
        "v5_exit_true_top_state_machine": {
            "best_profit_capture_rule": {
                "rule": best_exit_cap[0],
                "median_profit_capture_pct": best_exit_cap[1]["leaders"]["median_profit_capture_pct"],
                "pct_capture_ge_70pct": best_exit_cap[1]["leaders"]["pct_leaders_capture_ge_70pct"],
                "early_shakeout_rate": best_exit_cap[1]["leaders"]["early_washout_shakeout_rate"],
            },
            "best_realistic_expectancy_rule": {
                "rule": best_exit_exp[0],
                "realistic_25pct_hit_expectancy": best_exit_exp[1]["realistic_25pct_hit_expectancy"],
                "payoff_ratio": best_exit_exp[1]["combined_raw"]["payoff_ratio"],
            },
            "state_machine_spec": [
                "State 0 (Failure Cut, max_gain_so_far < +15%): Hard stop if net gain <= -12% (kills fake breakouts early without shaking out big winners).",
                "State 1 (Mid-Trend Washout Immunity, gain in [+15%, +40%)): Ignore MA10/MA20 dips when MA30 slope >= 0 and SW2 breadth >= 40%.",
                "State 2 (Staged 50% Climax Trim, gain >= +40%): Trim 50% on heavy-vol bearish bar (ret<=-4%, close<open, vol>=1.8x), upper-shadow climax (>=5% shadow, vol>=2.0x), ind_rep_crowding_p95, or retail_lag >= 95th pct.",
                "State 3 (Remaining 50% True-Top Structural Exit): Exit remaining 50% ONLY when (Close < MA30 AND MA30_slope_5d < 0) OR Close < MA60 (or SW2 breadth collapse < 40%).",
            ],
        },
    }

    elapsed = round(time.time() - t_start, 2)
    payload = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_sec": elapsed,
            "peak_rss_mb": rss_mb(),
            "zero_financials_contract": True,
            "window": "2022-01-01 to 2026-11-27 (2020-11-01 warmup)",
            "cohorts": {
                "leaders_total": len(leaders),
                "leaders_train_2022_2024": len(split_era(leaders, "2022_2024")),
                "leaders_oos_2025_2026": len(split_era(leaders, "2025_2026")),
                "slow_bottom_total": len(slow_bottom),
                "slow_defensive_total": len(slow_defensive),
                "fake_breakout_total": len(fake_breakouts),
                "n_quarters": len(set(r["quarter"] for r in leaders)),
            },
        },
        "spotlight_leaders": spotlight_report,
        "entry_dna_comparisons": entry_comparisons,
        "separation_power_rankings": separation_rankings,
        "peak_vs_washout_trough_dna": peak_vs_trough,
        "exit_simulation_benchmark": exit_benchmark,
        "v5_actionable_blueprint": blueprint,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[6/6] Done in {elapsed}s! Peak RSS={rss_mb()} MB -> {OUT_JSON}")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_s2_sw2_sw3_daily_pit.py
Builds the 10-year (2016-01-04 .. 2026-11-26) SW2 (131) + SW3 (~400) PIT wide daily base table:
  `s2_sw2_sw3_daily_pit_2016_2026.parquet`
and verifies strict 2024-12-31 physical truncation parity (`max_abs_diff == 0.0`):
  `trunc_20241231_proof_s2_w1a.json`

Hard Constraints:
- ZERO akshare, ZERO yfinance.
- Single-process peak RSS < 2.0 GB (`OMP_NUM_THREADS=1`, mmap row reads + streaming 200k-row join).
- Strictly causal PIT features at T 15:00 EOD (never `buyable_T1`, never future-looking metadata).
- De-SOE / de-monopoly industry strength: excludes top-3 largest total_mv_yi stocks within industry,
  computes equal-weight, median, Top-5 active-army (`amt20`) mean, Top-5 strong-leader mean,
  market turnover share, 20d/60d turnover surge, and pct_above_ma20.
- Joins all 79-col `pit_flash_ir_industry_heat_2021_2026.parquet` and `pit_flash_ir_regime_daily_2021_2026.parquet`
  (strictly NaN in 2016-2020, NEVER zero-filled!).
- Joins `a_industry_reports_5y_pit.parquet` (excludes '头豹研究院', strict T+1 alignment, report share & 95th crowding alarm).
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
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TMT_SW1 = {"电子", "通信", "计算机", "传媒"}
PHARMA_SW1 = {"医药生物"}
CONSUMER_SW1 = {"食品饮料", "家用电器", "美容护理", "社会服务", "商贸零售", "轻工制造", "纺织服饰"}

EM_TO_SW2 = {
    "电子元件": "元件", "输配电气": "电网设备", "券商信托": "证券Ⅱ", "通讯行业": "通信设备",
    "化纤行业": "化学纤维", "水泥建材": "水泥", "汽车整车": "乘用车", "医药制造": "化学制药",
    "中药": "中药Ⅱ", "证券": "证券Ⅱ", "保险": "保险Ⅱ", "燃气": "燃气Ⅱ",
    "互联网服务": "IT服务Ⅱ", "文化传媒": "数字媒体", "旅游酒店": "旅游及景区", "物流行业": "物流",
    "交运物流": "物流", "商业百货": "一般零售", "电源设备": "其他电源设备Ⅱ", "电力行业": "电力",
    "煤炭行业": "煤炭开采", "石油行业": "炼化及贸易", "工程建设": "基础建设", "家用轻工": "家居用品",
    "医疗行业": "医疗器械", "环保行业": "环境治理", "航天航空": "航空装备Ⅱ", "文教休闲": "文娱用品",
    "珠宝首饰": "饰品", "化工行业": "化学制品", "汽车行业": "汽车零部件", "机械行业": "通用设备",
    "房地产": "房地产开发", "公用事业": "电力", "美容护理": "个护用品", "材料行业": "非金属材料Ⅱ",
    "有色金属": "工业金属", "食品饮料": "食品加工", "玻璃陶瓷": "玻璃玻纤", "船舶制造": "航海装备Ⅱ",
    "钢铁行业": "普钢", "贵金属": "贵金属", "农牧饲渔": "养殖业", "软件服务": "软件开发",
    "装修装饰": "装修装饰Ⅱ", "多元金融": "多元金融", "造纸印刷": "造纸", "纺织服装": "服装家纺",
    "家电行业": "白色家电", "专用设备": "专用设备", "医疗器械": "医疗器械", "酿酒行业": "白酒Ⅱ",
    "安防设备": "计算机设备", "仪器仪表": "通用设备",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _causal_rolling_mean(arr: np.ndarray, valid: np.ndarray, win: int, min_p: int) -> np.ndarray:
    T, K = arr.shape
    v2d = valid[:, None] if valid.ndim == 1 else valid
    ok = v2d & np.isfinite(arr)
    x = np.where(ok, arr.astype(np.float64), 0.0)
    c = ok.astype(np.int32)
    cs_x = np.cumsum(x, axis=0)
    cs_c = np.cumsum(c, axis=0)
    out = np.full((T, K), np.nan, dtype=np.float32)
    for t in range(T):
        if not np.any(v2d[t]):
            continue
        lo = t - win
        cnt = cs_c[t] - (cs_c[lo] if lo >= 0 else 0)
        sx = cs_x[t] - (cs_x[lo] if lo >= 0 else 0.0)
        good = v2d[t] & (cnt >= min_p)
        if np.any(good):
            out[t, good] = (sx[good] / cnt[good]).astype(np.float32)
    return out


def _causal_prior_zscore(arr: np.ndarray, valid: np.ndarray, win: int, min_p: int, std_floor: float = 1e-4) -> np.ndarray:
    T, K = arr.shape
    v2d = valid[:, None] if valid.ndim == 1 else valid
    ok = v2d & np.isfinite(arr)
    x = np.where(ok, arr.astype(np.float64), 0.0)
    c = ok.astype(np.int32)
    cs_x = np.cumsum(x, axis=0)
    cs_x2 = np.cumsum(x * x, axis=0)
    cs_c = np.cumsum(c, axis=0)
    out = np.full((T, K), np.nan, dtype=np.float32)
    for t in range(1, T):
        if not np.any(v2d[t]):
            continue
        hi = t - 1
        lo = t - win - 1
        cnt = cs_c[hi] - (cs_c[lo] if lo >= 0 else 0)
        sx = cs_x[hi] - (cs_x[lo] if lo >= 0 else 0.0)
        sx2 = cs_x2[hi] - (cs_x2[lo] if lo >= 0 else 0.0)
        good = (cnt >= min_p) & ok[t]
        if not np.any(good):
            continue
        cnt_f = cnt[good].astype(np.float64)
        mu = sx[good] / cnt_f
        var = np.maximum(sx2[good] / cnt_f - mu * mu, 0.0)
        sd = np.maximum(np.sqrt(var), std_floor)
        out[t, good] = ((x[t, good] - mu) / sd).astype(np.float32)
    return out


def _causal_compound_ret(ret1_2d: np.ndarray, valid_2d: np.ndarray, horizons: tuple[int, ...]) -> dict[int, np.ndarray]:
    T, K = ret1_2d.shape
    lr = np.log1p(np.where(valid_2d & np.isfinite(ret1_2d), np.clip(ret1_2d.astype(np.float64), -0.99, 10.0), 0.0))
    vc = (valid_2d & np.isfinite(ret1_2d)).astype(np.int32)
    cs_lr = np.cumsum(lr, axis=0)
    cs_vc = np.cumsum(vc, axis=0)
    res = {}
    for H in horizons:
        out = np.full((T, K), np.nan, dtype=np.float32)
        min_req = max(1, int(np.ceil(H * 0.70)))
        for t in range(H - 1, T):
            lo = t - H
            cnt = cs_vc[t] - (cs_vc[lo] if lo >= 0 else 0)
            ok = valid_2d[t] & (cnt >= min_req)
            if np.any(ok):
                s = cs_lr[t, ok] - (cs_lr[lo, ok] if lo >= 0 else 0.0)
                out[t, ok] = np.expm1(s).astype(np.float32)
        res[H] = out
    return res


def _causal_pct_rank_time(val_2d: np.ndarray, valid_2d: np.ndarray, win: int = 250, min_p: int = 60) -> np.ndarray:
    T, K = val_2d.shape
    out = np.full((T, K), np.nan, dtype=np.float32)
    for k in range(K):
        col = val_2d[:, k]
        vk = valid_2d[:, k] & np.isfinite(col)
        idx_v = np.flatnonzero(vk)
        if len(idx_v) < min_p:
            continue
        for t in idx_v:
            lo = max(0, t - win + 1)
            sub_m = vk[lo : t + 1]
            if int(np.sum(sub_m)) >= min_p:
                vals = col[lo : t + 1][sub_m]
                out[t, k] = np.float32(np.mean(vals <= col[t]))
    return out


def _cs_pct_rank(mat: np.ndarray, valid_mask: np.ndarray, min_k: int = 6) -> np.ndarray:
    T, K = mat.shape
    out = np.full((T, K), np.nan, dtype=np.float32)
    for t in range(T):
        ok = valid_mask[t] & np.isfinite(mat[t])
        cnt = int(np.sum(ok))
        if cnt >= min_k:
            out[t, ok] = (rankdata(mat[t, ok], method="average") / float(cnt)).astype(np.float32)
    return out


def _compute_stock_bitmasks_and_amt(dates_all: np.ndarray, t_end: int, i_start_2015: int):
    """Computes only ret1_s, ret20_s, amt20_s, flags_s (~215 MB total) using 500-stock chunks."""
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    is_st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    trad_mm = np.load(W2B_RAW / "tradable_T.npy", mmap_mode="r")
    bt = np.load(W2B_RAW / "board_type.npy")
    tickers = np.load(W2B_RAW / "tickers.npy")

    dates_s = dates_all[i_start_2015:t_end]
    T_s = len(dates_s)
    N = ac_mm.shape[1]

    ret1_s = np.full((T_s, N), np.nan, dtype=np.float32)
    ret20_s = np.full((T_s, N), np.nan, dtype=np.float32)
    amt20_s = np.full((T_s, N), np.nan, dtype=np.float32)
    flags_s = np.zeros((T_s, N), dtype=np.uint8)

    # Market total daily turnover directly from mmap row chunks
    mkt_amt_yi = np.zeros(T_s, dtype=np.float64)
    for t in range(T_s):
        tr_row = trad_mm[i_start_2015 + t]
        am_row = amt_mm[i_start_2015 + t]
        mkt_amt_yi[t] = float(np.nansum(np.where(tr_row, am_row, 0.0))) / 1e8

    i20_dt = int(np.searchsorted(dates_s, "2020-08-24"))
    ist_dt = int(np.searchsorted(dates_s, "2026-07-06"))

    chunk = 500
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ht_c = np.array(ht_mm[i_start_2015:t_end, c0:c1], dtype=bool)
        ac_c = np.array(ac_mm[i_start_2015:t_end, c0:c1], dtype=np.float32)
        st_c = np.array(is_st_mm[i_start_2015:t_end, c0:c1], dtype=bool)
        am_c = np.array(amt_mm[i_start_2015:t_end, c0:c1], dtype=np.float32)

        ac_ff = pd.DataFrame(np.where(ht_c, ac_c, np.nan)).ffill().to_numpy(dtype=np.float32)
        prev_ff = np.vstack([np.full((1, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            r1 = np.where(ht_c & (prev_ff > 0), ac_c / prev_ff - 1.0, np.nan).astype(np.float32)
        p20 = np.vstack([np.full((20, c1 - c0), np.nan, dtype=np.float32), ac_ff[:-20]])
        with np.errstate(divide="ignore", invalid="ignore"):
            r20 = np.where(ht_c & (p20 > 0), ac_ff / p20 - 1.0, np.nan).astype(np.float32)
        ret1_s[:, c0:c1] = r1
        ret20_s[:, c0:c1] = r20

        df_ac = pd.DataFrame(ac_ff)
        ma5 = df_ac.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32)
        ma10 = df_ac.rolling(10, min_periods=10).mean().to_numpy(dtype=np.float32)
        ma20 = df_ac.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float32)
        ma60 = df_ac.rolling(60, min_periods=40).mean().to_numpy(dtype=np.float32)
        hi20 = df_ac.rolling(20, min_periods=15).max().to_numpy(dtype=np.float32)
        hi60 = df_ac.rolling(60, min_periods=40).max().to_numpy(dtype=np.float32)

        amt_tr = np.where(ht_c & (am_c > 0), am_c, np.nan).astype(np.float32)
        amt20_s[:, c0:c1] = pd.DataFrame(amt_tr).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)

        bt_c = bt[c0:c1]
        tks_c = tickers[c0:c1]
        lim_c = np.full((T_s, c1 - c0), 0.095, dtype=np.float32)
        lim_c[:, np.array([str(t).startswith(("688", "689")) for t in tks_c])] = 0.195
        if i20_dt < T_s:
            lim_c[i20_dt:, np.array([str(t).startswith(("300", "301")) for t in tks_c])] = 0.195
        lim_c[:, bt_c == 2] = 0.292
        if ist_dt > 0:
            lim_c[:min(ist_dt, T_s)] = np.where((bt_c[None, :] == 0) & st_c[:min(ist_dt, T_s)], 0.046, lim_c[:min(ist_dt, T_s)])

        f_c = np.zeros((T_s, c1 - c0), dtype=np.uint8)
        f_c |= np.where(ht_c & np.isfinite(ma5) & (ac_ff > ma5), 1, 0).astype(np.uint8)
        f_c |= np.where(ht_c & np.isfinite(ma10) & (ac_ff > ma10), 2, 0).astype(np.uint8)
        f_c |= np.where(ht_c & np.isfinite(ma20) & (ac_ff > ma20), 4, 0).astype(np.uint8)
        f_c |= np.where(ht_c & np.isfinite(ma60) & (ac_ff > ma60), 8, 0).astype(np.uint8)
        f_c |= np.where(ht_c & np.isfinite(hi20) & (ac_ff >= hi20 * 0.999), 16, 0).astype(np.uint8)
        f_c |= np.where(ht_c & np.isfinite(hi60) & (ac_ff >= hi60 * 0.999), 32, 0).astype(np.uint8)
        f_c |= np.where(ht_c & np.isfinite(r1) & (r1 >= lim_c), 64, 0).astype(np.uint8)
        flags_s[:, c0:c1] = f_c

        del ht_c, ac_c, st_c, am_c, ac_ff, prev_ff, r1, p20, r20, df_ac, ma5, ma10, ma20, ma60, hi20, hi60, amt_tr, lim_c, f_c

    gc.collect()
    return dates_s, mkt_amt_yi, ret1_s, ret20_s, amt20_s, flags_s


def _aggregate_layer(
    layer_name: str,
    dates_s: np.ndarray,
    i_start_2015: int,
    sw_mm_name: str,
    vocab_names: list[str],
    unk_id: int,
    stock_mats: dict[str, np.ndarray],
    free_after_loop: bool,
    sw1_names: list[str],
    sw2_names: list[str],
    mkt_amt_yi: np.ndarray,
) -> tuple[Path, pd.DataFrame | None, np.ndarray | None]:
    ret1_s = stock_mats["ret1_s"]
    ret20_s = stock_mats["ret20_s"]
    amt20_s = stock_mats["amt20_s"]
    flags_s = stock_mats["flags_s"]
    T_s, N = ret1_s.shape
    K = len(vocab_names)

    sw_mm = np.load(W2B_RAW / sw_mm_name, mmap_mode="r")
    trad_mm = np.load(W2B_RAW / "tradable_T.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    tmv_mm = np.load(W2B_RAW / "total_mv_yi.npy", mmap_mode="r")
    fmv_mm = np.load(W2B_RAW / "float_mv_yi.npy", mmap_mode="r")
    sw1_mm = np.load(W2B_RAW / "sw_l1.npy", mmap_mode="r")
    sw2_mm = np.load(W2B_RAW / "sw_l2.npy", mmap_mode="r")

    valid_k = np.zeros((T_s, K), dtype=bool)
    n_all = np.zeros((T_s, K), dtype=np.int16)
    n_ex3 = np.zeros((T_s, K), dtype=np.int16)
    n_amt2y = np.zeros((T_s, K), dtype=np.int16)
    ind_tmv = np.full((T_s, K), np.nan, dtype=np.float32)
    ind_fmv = np.full((T_s, K), np.nan, dtype=np.float32)
    top3_mv_conc = np.full((T_s, K), np.nan, dtype=np.float32)

    ew_r1 = np.full((T_s, K), np.nan, dtype=np.float32)
    ex3_r1 = np.full((T_s, K), np.nan, dtype=np.float32)
    med_r1 = np.full((T_s, K), np.nan, dtype=np.float32)
    top5_amt_r1 = np.full((T_s, K), np.nan, dtype=np.float32)
    top5_strong_r1 = np.full((T_s, K), np.nan, dtype=np.float32)
    cap_r1 = np.full((T_s, K), np.nan, dtype=np.float32)

    ind_amt = np.full((T_s, K), np.nan, dtype=np.float32)
    ind_amt_sh = np.full((T_s, K), np.nan, dtype=np.float32)
    pct_ma5 = np.full((T_s, K), np.nan, dtype=np.float32)
    pct_ma10 = np.full((T_s, K), np.nan, dtype=np.float32)
    pct_ma20 = np.full((T_s, K), np.nan, dtype=np.float32)
    ex3_pct_ma20 = np.full((T_s, K), np.nan, dtype=np.float32)
    pct_ma60 = np.full((T_s, K), np.nan, dtype=np.float32)
    up_r1 = np.full((T_s, K), np.nan, dtype=np.float32)
    zt_cnt = np.zeros((T_s, K), dtype=np.int16)
    zt_pct = np.full((T_s, K), np.nan, dtype=np.float32)
    nh20_pct = np.full((T_s, K), np.nan, dtype=np.float32)
    nh60_pct = np.full((T_s, K), np.nan, dtype=np.float32)
    disp20 = np.full((T_s, K), np.nan, dtype=np.float32)

    par_sw1 = np.full((T_s, K), -1, dtype=np.int16)
    par_sw2 = np.full((T_s, K), -1, dtype=np.int16)

    for t in range(T_s):
        ti_raw = i_start_2015 + t
        sw_t = sw_mm[ti_raw]
        trad_t = trad_mm[ti_raw]
        r1_t = ret1_s[t]
        mask_t = trad_t & (sw_t != unk_id) & np.isfinite(r1_t)
        cols = np.flatnonzero(mask_t)
        if len(cols) < 20:
            continue

        tmv_row = tmv_mm[ti_raw]
        g_c = sw_t[cols]
        tmv_c = np.nan_to_num(tmv_row[cols], nan=0.0)
        ord_idx = np.lexsort((-tmv_c, g_c))
        cols_s = cols[ord_idx]
        gs = sw_t[cols_s]

        brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
        starts = np.concatenate(([0], brk))
        ends = np.concatenate((brk, [len(cols_s)]))

        r1_s = r1_t[cols_s]
        r20_s = ret20_s[t, cols_s]
        am_s = amt_mm[ti_raw, cols_s] / 1e8
        a20_s = np.nan_to_num(amt20_s[t, cols_s], nan=0.0) / 1e8
        tmv_ord = np.nan_to_num(tmv_row[cols_s], nan=0.0)
        fmv_ord = np.nan_to_num(fmv_mm[ti_raw, cols_s], nan=0.0)
        fl_s = flags_s[t, cols_s]
        s1_s = sw1_mm[ti_raw, cols_s]
        s2_s = sw2_mm[ti_raw, cols_s]

        ma5_b = (fl_s & 1) > 0
        ma10_b = (fl_s & 2) > 0
        ma20_b = (fl_s & 4) > 0
        ma60_b = (fl_s & 8) > 0
        nh20_b = (fl_s & 16) > 0
        nh60_b = (fl_s & 32) > 0
        zt_b = (fl_s & 64) > 0

        mkt_a = max(float(mkt_amt_yi[t]), 1.0)
        for st, en in zip(starts, ends):
            gid = int(gs[st])
            cnt = en - st
            if cnt <= 0:
                continue
            valid_k[t, gid] = True
            n_all[t, gid] = cnt

            gr1 = r1_s[st:en]
            gr20 = r20_s[st:en]
            gam = am_s[st:en]
            ga20 = a20_s[st:en]
            gtmv = tmv_ord[st:en]
            gfmv = fmv_ord[st:en]

            k_drop = min(3, max(0, cnt - 3))
            n_ex3[t, gid] = cnt - k_drop
            n_amt2y[t, gid] = int(np.sum(ga20 >= 2.0))

            tot_tmv = float(np.sum(gtmv))
            tot_fmv = float(np.sum(gfmv))
            ind_tmv[t, gid] = tot_tmv
            ind_fmv[t, gid] = tot_fmv
            if tot_tmv > 0 and cnt >= 4:
                top3_mv_conc[t, gid] = float(np.sum(gtmv[:min(3, cnt)]) / tot_tmv)

            ew_r1[t, gid] = float(np.mean(gr1))
            ex3_r1[t, gid] = float(np.mean(gr1[k_drop:]))
            med_r1[t, gid] = float(np.median(gr1))
            cap_r1[t, gid] = float(np.sum(gr1 * gfmv) / tot_fmv) if tot_fmv > 0 else ew_r1[t, gid]

            k5 = min(5, cnt)
            top5_a_idx = np.argpartition(-ga20, k5 - 1)[:k5]
            top5_amt_r1[t, gid] = float(np.mean(gr1[top5_a_idx]))

            liq_idx = np.flatnonzero(ga20 >= 2.0)
            if len(liq_idx) < 3:
                liq_idx = np.flatnonzero(ga20 >= 0.5)
            if len(liq_idx) == 0:
                liq_idx = np.arange(cnt)
            k5s = min(5, len(liq_idx))
            top5_s_idx = liq_idx[np.argpartition(-gr1[liq_idx], k5s - 1)[:k5s]]
            top5_strong_r1[t, gid] = float(np.mean(gr1[top5_s_idx]))

            amt_sum = float(np.sum(gam))
            ind_amt[t, gid] = amt_sum
            ind_amt_sh[t, gid] = amt_sum / mkt_a

            pct_ma5[t, gid] = float(np.mean(ma5_b[st:en]))
            pct_ma10[t, gid] = float(np.mean(ma10_b[st:en]))
            pct_ma20[t, gid] = float(np.mean(ma20_b[st:en]))
            ex3_pct_ma20[t, gid] = float(np.mean(ma20_b[st + k_drop : en]))
            pct_ma60[t, gid] = float(np.mean(ma60_b[st:en]))
            up_r1[t, gid] = float(np.mean(gr1 > 0.0))
            zc = int(np.sum(zt_b[st:en]))
            zt_cnt[t, gid] = zc
            zt_pct[t, gid] = float(zc / cnt)
            nh20_pct[t, gid] = float(np.mean(nh20_b[st:en]))
            nh60_pct[t, gid] = float(np.mean(nh60_b[st:en]))

            fin20 = gr20[np.isfinite(gr20)]
            if len(fin20) >= 3:
                disp20[t, gid] = float(np.std(fin20))

            u1, c1 = np.unique(s1_s[st:en], return_counts=True)
            par_sw1[t, gid] = int(u1[np.argmax(c1)])
            u2, c2 = np.unique(s2_s[st:en], return_counts=True)
            par_sw2[t, gid] = int(u2[np.argmax(c2)])

    del ret1_s, ret20_s, amt20_s, flags_s, sw_mm, trad_mm, amt_mm, tmv_mm, fmv_mm, sw1_mm, sw2_mm
    if free_after_loop:
        stock_mats.clear()
    gc.collect()

    ew_c = _causal_compound_ret(ew_r1, valid_k, (5, 10, 20, 60, 120))
    ex3_c = _causal_compound_ret(ex3_r1, valid_k, (5, 10, 20, 60, 120))
    med_c = _causal_compound_ret(med_r1, valid_k, (5, 10, 20, 60))
    t5a_c = _causal_compound_ret(top5_amt_r1, valid_k, (5, 10, 20, 60))
    t5s_c = _causal_compound_ret(top5_strong_r1, valid_k, (5, 20))
    cap_c = _causal_compound_ret(cap_r1, valid_k, (20, 60))

    amt_ma5 = _causal_rolling_mean(ind_amt, valid_k, 5, 3)
    amt_ma20 = _causal_rolling_mean(ind_amt, valid_k, 20, 10)
    amt_ma60 = _causal_rolling_mean(ind_amt, valid_k, 60, 20)
    sh_5 = _causal_rolling_mean(ind_amt_sh, valid_k, 5, 3)
    sh_20 = _causal_rolling_mean(ind_amt_sh, valid_k, 20, 10)
    sh_60 = _causal_rolling_mean(ind_amt_sh, valid_k, 60, 20)

    with np.errstate(divide="ignore", invalid="ignore"):
        amt_spk_1v20 = np.where(valid_k & (amt_ma20 > 0), ind_amt / amt_ma20, np.nan).astype(np.float32)
        amt_spk_5v20 = np.where(valid_k & (amt_ma20 > 0), amt_ma5 / amt_ma20, np.nan).astype(np.float32)
        amt_spk_20v60 = np.where(valid_k & (amt_ma60 > 0), amt_ma20 / amt_ma60, np.nan).astype(np.float32)
        sh_spk_5v60 = np.where(valid_k & (sh_60 > 0), sh_5 / sh_60, np.nan).astype(np.float32)
        sh_spk_20v60 = np.where(valid_k & (sh_60 > 0), sh_20 / sh_60, np.nan).astype(np.float32)

    sh_z60 = _causal_prior_zscore(sh_5, valid_k, 60, 20, std_floor=1e-4)

    pma20_chg5 = np.full((T_s, K), np.nan, dtype=np.float32)
    pma20_chg5[5:] = np.where(valid_k[5:] & valid_k[:-5], pct_ma20[5:] - pct_ma20[:-5], np.nan)
    zt_5d = np.zeros((T_s, K), dtype=np.int16)
    cs_zt = np.cumsum(zt_cnt.astype(np.int32), axis=0)
    zt_5d[:5] = cs_zt[:5]
    zt_5d[5:] = (cs_zt[5:] - cs_zt[:-5]).astype(np.int16)

    rk_ex3_5 = _cs_pct_rank(ex3_c[5], valid_k)
    rk_ex3_20 = _cs_pct_rank(ex3_c[20], valid_k)
    rk_ex3_60 = _cs_pct_rank(ex3_c[60], valid_k)
    rk_med_20 = _cs_pct_rank(med_c[20], valid_k)
    rk_t5a_20 = _cs_pct_rank(t5a_c[20], valid_k)
    rk_t5a_5 = _cs_pct_rank(t5a_c[5], valid_k)
    rk_med_5 = _cs_pct_rank(med_c[5], valid_k)
    rk_sh_5v60 = _cs_pct_rank(sh_spk_5v60, valid_k)
    rk_amt_20v60 = _cs_pct_rank(amt_spk_20v60, valid_k)
    rk_pma20 = _cs_pct_rank(pct_ma20, valid_k)
    rk_pma20_c5 = _cs_pct_rank(pma20_chg5, valid_k)
    rk_zt = _cs_pct_rank(zt_pct, valid_k)
    rk_amt_sh = _cs_pct_rank(sh_20, valid_k)

    desoe_5d = (
        0.25 * np.nan_to_num(rk_ex3_5, nan=0.5)
        + 0.20 * np.nan_to_num(rk_med_5, nan=0.5)
        + 0.20 * np.nan_to_num(rk_t5a_5, nan=0.5)
        + 0.20 * np.nan_to_num(rk_sh_5v60, nan=0.5)
        + 0.15 * np.nan_to_num(rk_pma20_c5, nan=0.5)
    ).astype(np.float32)
    desoe_5d = np.where(valid_k & np.isfinite(rk_ex3_5), desoe_5d, np.nan).astype(np.float32)

    desoe_20d = (
        0.25 * np.nan_to_num(rk_ex3_20, nan=0.5)
        + 0.20 * np.nan_to_num(rk_med_20, nan=0.5)
        + 0.20 * np.nan_to_num(rk_t5a_20, nan=0.5)
        + 0.20 * np.nan_to_num(rk_pma20, nan=0.5)
        + 0.15 * np.nan_to_num(rk_amt_20v60, nan=0.5)
    ).astype(np.float32)
    desoe_20d = np.where(valid_k & np.isfinite(rk_ex3_20), desoe_20d, np.nan).astype(np.float32)
    desoe_rk = _cs_pct_rank(desoe_20d, valid_k)

    def _lag1(a: np.ndarray) -> np.ndarray:
        res = np.full_like(a, np.nan)
        res[1:] = a[:-1]
        return res

    desoe_20d_t1 = _lag1(desoe_20d)
    desoe_rk_t1 = _lag1(desoe_rk)
    ex3_20_t1 = _lag1(ex3_c[20])
    pma20_t1 = _lag1(pct_ma20)
    amt20v60_t1 = _lag1(amt_spk_20v60)

    mkt_extra = None
    sw2_ret60_for_rep = None
    if layer_name == "SW2":
        top3_sets = [set() for _ in range(T_s)]
        for t in range(T_s):
            row = desoe_20d[t]
            fin = np.flatnonzero(valid_k[t] & np.isfinite(row))
            if len(fin) >= 3:
                ord3 = fin[np.argsort(-row[fin], kind="mergesort")[:3]]
                top3_sets[t] = set(int(x) for x in ord3)
        jacc5 = np.full(T_s, np.nan, dtype=np.float32)
        jacc20 = np.full(T_s, np.nan, dtype=np.float32)
        for t in range(5, T_s):
            if top3_sets[t] and top3_sets[t - 5]:
                jacc5[t] = float(len(top3_sets[t] & top3_sets[t - 5]) / len(top3_sets[t] | top3_sets[t - 5]))
        for t in range(20, T_s):
            if top3_sets[t] and top3_sets[t - 20]:
                jacc20[t] = float(len(top3_sets[t] & top3_sets[t - 20]) / len(top3_sets[t] | top3_sets[t - 20]))

        sw2_disp20 = np.full(T_s, np.nan, dtype=np.float32)
        for t in range(T_s):
            ok = valid_k[t] & np.isfinite(ex3_c[20][t])
            if np.sum(ok) >= 10:
                sw2_disp20[t] = float(np.std(ex3_c[20][t, ok]))

        sw2_primary_sw1 = {}
        for gid in range(K):
            vals = par_sw1[:, gid]
            vals = vals[vals >= 0]
            if len(vals) > 0:
                u, c = np.unique(vals, return_counts=True)
                sw2_primary_sw1[gid] = sw1_names[int(u[np.argmax(c)])]

        def _bucket_stats(target_sw1: set[str]):
            gids = [g for g, s1 in sw2_primary_sw1.items() if s1 in target_sw1]
            r1_b = np.full((T_s, 1), np.nan, dtype=np.float32)
            pma_b = np.full(T_s, np.nan, dtype=np.float32)
            val_b = np.zeros((T_s, 1), dtype=bool)
            for t in range(T_s):
                gs_ok = [g for g in gids if valid_k[t, g] and np.isfinite(ex3_r1[t, g])]
                if gs_ok:
                    r1_b[t, 0] = float(np.mean(ex3_r1[t, gs_ok]))
                    pma_b[t] = float(np.mean(pct_ma20[t, gs_ok]))
                    val_b[t, 0] = True
            cc = _causal_compound_ret(r1_b, val_b, (5, 10, 20, 60))
            return r1_b[:, 0], cc[5][:, 0], cc[10][:, 0], cc[20][:, 0], cc[60][:, 0], pma_b

        _, tmt_r5, tmt_r10, tmt_r20, tmt_r60, tmt_pma20 = _bucket_stats(TMT_SW1)
        _, _, _, ph_r20, _, _ = _bucket_stats(PHARMA_SW1)
        _, _, _, con_r20, _, _ = _bucket_stats(CONSUMER_SW1)

        i16 = int(np.searchsorted(dates_s, "2016-01-04"))
        mkt_extra = pd.DataFrame({
            "trade_date": dates_s[i16:],
            "mkt_total_amt_yi": mkt_amt_yi[i16:].astype(np.float32),
            "mkt_sw2_ret20_disp": sw2_disp20[i16:],
            "mkt_sw2_top3_jaccard_5d": jacc5[i16:],
            "mkt_sw2_top3_jaccard_20d": jacc20[i16:],
            "mkt_tmt_ex3_ret5d": tmt_r5[i16:],
            "mkt_tmt_ex3_ret10d": tmt_r10[i16:],
            "mkt_tmt_ex3_ret20d": tmt_r20[i16:],
            "mkt_tmt_ex3_ret60d": tmt_r60[i16:],
            "mkt_tmt_pct_ma20": tmt_pma20[i16:],
            "mkt_pharma_ex3_ret20d": ph_r20[i16:],
            "mkt_consumer_ex3_ret20d": con_r20[i16:],
        })
        i21 = int(np.searchsorted(dates_s, "2021-01-04"))
        sw2_names_real_idx = [i for i, nm in enumerate(vocab_names) if nm != "未知"]
        sw2_names_sorted = sorted(sw2_names_real_idx, key=lambda idx: vocab_names[idx])
        sw2_ret60_for_rep = ex3_c[60][i21:, :][:, sw2_names_sorted].astype(np.float32)

    i16 = int(np.searchsorted(dates_s, "2016-01-04"))
    ti, gi = np.nonzero(valid_k[i16:])
    ti = ti + i16

    sw1_arr = np.array(sw1_names, dtype=object)
    sw2_arr = np.array(sw2_names, dtype=object)
    nm_arr = np.array(vocab_names, dtype=object)

    p1_idx = par_sw1[ti, gi]
    p2_idx = par_sw2[ti, gi]
    p1_str = np.where(p1_idx >= 0, sw1_arr[np.maximum(p1_idx, 0)], "未知")
    p2_str = nm_arr[gi] if layer_name == "SW2" else np.where(p2_idx >= 0, sw2_arr[np.maximum(p2_idx, 0)], "未知")
    n_out = len(ti)

    cols_dict = {
        "trade_date": dates_s[ti],
        "layer": np.full(n_out, layer_name, dtype=object),
        "ind_id": gi.astype(np.int16),
        "ind_name": nm_arr[gi],
        "parent_sw1": p1_str,
        "parent_sw2": p2_str,
        "n_stocks_all": n_all[ti, gi],
        "n_stocks_ex_top3": n_ex3[ti, gi],
        "n_stocks_amt20_ge2y": n_amt2y[ti, gi],
        "ind_total_mv_yi": ind_tmv[ti, gi],
        "ind_float_mv_yi": ind_fmv[ti, gi],
        "top3_mv_concentration": top3_mv_conc[ti, gi],
        "ew_ret_1d": ew_r1[ti, gi],
        "ew_ret_5d": ew_c[5][ti, gi],
        "ew_ret_10d": ew_c[10][ti, gi],
        "ew_ret_20d": ew_c[20][ti, gi],
        "ew_ret_60d": ew_c[60][ti, gi],
        "ew_ret_120d": ew_c[120][ti, gi],
        "ex_top3_ew_ret_1d": ex3_r1[ti, gi],
        "ex_top3_ew_ret_5d": ex3_c[5][ti, gi],
        "ex_top3_ew_ret_10d": ex3_c[10][ti, gi],
        "ex_top3_ew_ret_20d": ex3_c[20][ti, gi],
        "ex_top3_ew_ret_60d": ex3_c[60][ti, gi],
        "ex_top3_ew_ret_120d": ex3_c[120][ti, gi],
        "med_ret_1d": med_r1[ti, gi],
        "med_ret_5d": med_c[5][ti, gi],
        "med_ret_10d": med_c[10][ti, gi],
        "med_ret_20d": med_c[20][ti, gi],
        "med_ret_60d": med_c[60][ti, gi],
        "top5_amt_ret_1d": top5_amt_r1[ti, gi],
        "top5_amt_ret_5d": t5a_c[5][ti, gi],
        "top5_amt_ret_10d": t5a_c[10][ti, gi],
        "top5_amt_ret_20d": t5a_c[20][ti, gi],
        "top5_amt_ret_60d": t5a_c[60][ti, gi],
        "top5_strong_ret_1d": top5_strong_r1[ti, gi],
        "top5_strong_ret_5d": t5s_c[5][ti, gi],
        "top5_strong_ret_20d": t5s_c[20][ti, gi],
        "cap_w_ret_1d": cap_r1[ti, gi],
        "cap_w_ret_20d": cap_c[20][ti, gi],
        "ex3_minus_cap_20d": (ex3_c[20][ti, gi] - cap_c[20][ti, gi]).astype(np.float32),
        "ind_amt_yi": ind_amt[ti, gi],
        "ind_amt_share": ind_amt_sh[ti, gi],
        "ind_amt_share_5d": sh_5[ti, gi],
        "ind_amt_share_20d": sh_20[ti, gi],
        "ind_amt_share_60d": sh_60[ti, gi],
        "ind_amt_surge_1v20": amt_spk_1v20[ti, gi],
        "ind_amt_surge_5v20": amt_spk_5v20[ti, gi],
        "ind_amt_surge_20v60": amt_spk_20v60[ti, gi],
        "ind_amt_share_surge_5v60": sh_spk_5v60[ti, gi],
        "ind_amt_share_surge_20v60": sh_spk_20v60[ti, gi],
        "ind_amt_share_z60": sh_z60[ti, gi],
        "pct_above_ma5": pct_ma5[ti, gi],
        "pct_above_ma10": pct_ma10[ti, gi],
        "pct_above_ma20": pct_ma20[ti, gi],
        "ex_top3_pct_above_ma20": ex3_pct_ma20[ti, gi],
        "pct_above_ma60": pct_ma60[ti, gi],
        "pct_above_ma20_chg5d": pma20_chg5[ti, gi],
        "up_ratio_1d": up_r1[ti, gi],
        "zt_cnt_1d": zt_cnt[ti, gi],
        "zt_pct_1d": zt_pct[ti, gi],
        "zt_cnt_5d": zt_5d[ti, gi],
        "new_high_20d_pct": nh20_pct[ti, gi],
        "new_high_60d_pct": nh60_pct[ti, gi],
        "ind_ret20_disp": disp20[ti, gi],
        "cs_rank_ex3_ret5": rk_ex3_5[ti, gi],
        "cs_rank_ex3_ret20": rk_ex3_20[ti, gi],
        "cs_rank_ex3_ret60": rk_ex3_60[ti, gi],
        "cs_rank_med_ret20": rk_med_20[ti, gi],
        "cs_rank_top5amt_ret20": rk_t5a_20[ti, gi],
        "cs_rank_amt_share": rk_amt_sh[ti, gi],
        "cs_rank_amt_share_5v60": rk_sh_5v60[ti, gi],
        "cs_rank_amt_surge_20v60": rk_amt_20v60[ti, gi],
        "cs_rank_pct_ma20": rk_pma20[ti, gi],
        "cs_rank_zt_pct": rk_zt[ti, gi],
        "desoe_strength_5d": desoe_5d[ti, gi],
        "desoe_strength_20d": desoe_20d[ti, gi],
        "desoe_strength_rank": desoe_rk[ti, gi],
        "desoe_strength_20d_t1": desoe_20d_t1[ti, gi],
        "desoe_strength_rank_t1": desoe_rk_t1[ti, gi],
        "ex_top3_ew_ret_20d_t1": ex3_20_t1[ti, gi],
        "pct_above_ma20_t1": pma20_t1[ti, gi],
        "ind_amt_surge_20v60_t1": amt20v60_t1[ti, gi],
    }

    del (
        ew_r1, ex3_r1, med_r1, top5_amt_r1, top5_strong_r1, cap_r1,
        ew_c, ex3_c, med_c, t5a_c, t5s_c, cap_c,
        amt_ma5, amt_ma20, amt_ma60, sh_5, sh_20, sh_60,
        amt_spk_1v20, amt_spk_5v20, amt_spk_20v60, sh_spk_5v60, sh_spk_20v60, sh_z60,
        pct_ma5, pct_ma10, pct_ma20, ex3_pct_ma20, pct_ma60, pma20_chg5,
        up_r1, zt_cnt, zt_pct, zt_5d, nh20_pct, nh60_pct, disp20,
        rk_ex3_5, rk_ex3_20, rk_ex3_60, rk_med_20, rk_t5a_20, rk_t5a_5, rk_med_5,
        rk_sh_5v60, rk_amt_20v60, rk_pma20, rk_pma20_c5, rk_zt, rk_amt_sh,
        desoe_5d, desoe_20d, desoe_rk, desoe_20d_t1, desoe_rk_t1, ex3_20_t1, pma20_t1, amt20v60_t1,
        n_all, n_ex3, n_amt2y, ind_tmv, ind_fmv, top3_mv_conc, ind_amt, ind_amt_sh, par_sw1, par_sw2, valid_k,
    )
    gc.collect()

    # Write part parquet directly in 60k slices via PyArrow (avoids Pandas DataFrame RAM spike!)
    part_path = Path(f"/tmp/s2_part_{layer_name}_{os.getpid()}.parquet")
    col_names = list(cols_dict.keys())
    str_cols = {c for c in col_names if cols_dict[c].dtype.kind in ("O", "U", "S")}
    part_fields = [
        pa.field(c, pa.string()) if c in str_cols else pa.field(c, pa.from_numpy_dtype(cols_dict[c].dtype))
        for c in col_names
    ]
    part_schema = pa.schema(part_fields)
    with pq.ParquetWriter(part_path, part_schema, compression="snappy") as pw:
        for r0 in range(0, n_out, 60_000):
            r1 = min(n_out, r0 + 60_000)
            arrs = [
                pa.array(cols_dict[c][r0:r1].tolist(), type=pa.string()) if c in str_cols
                else pa.array(cols_dict[c][r0:r1])
                for c in col_names
            ]
            pw.write_table(pa.table(arrs, schema=part_schema))
            del arrs
    del cols_dict
    pa.default_memory_pool().release_unused()
    gc.collect()
    return part_path, mkt_extra, sw2_ret60_for_rep


def _build_industry_reports_features(
    cal_dates_2021: np.ndarray,
    sw2_names_real: list[str],
    cutoff_date: str | None,
    sw2_ret60_mat: np.ndarray,
    retail_pct_rank_mat: np.ndarray,
) -> pd.DataFrame:
    sw2_to_k = {s: i for i, s in enumerate(sw2_names_real)}
    K = len(sw2_names_real)
    n_d = len(cal_dates_2021)

    rep = pd.read_parquet(
        DATA_DIR / "a_industry_reports_5y_pit.parquet",
        columns=["publish_date", "org_name", "org_full_name", "org_code", "industry_name", "is_first_coverage"],
    )
    rep["publish_date"] = rep["publish_date"].astype(str).str.slice(0, 10)
    if cutoff_date is not None:
        rep = rep[rep["publish_date"] <= cutoff_date].copy()
    is_tb = (
        rep["org_name"].astype(str).str.contains("头豹", na=False)
        | rep["org_full_name"].astype(str).str.contains("头豹", na=False)
    )
    rep = rep[~is_tb].reset_index(drop=True)

    pd_arr = rep["publish_date"].to_numpy(dtype=str)
    ei_arr = np.searchsorted(cal_dates_2021, pd_arr, side="left")

    tot_1d = np.zeros(n_d, dtype=np.float32)
    cnt_1d = np.zeros((n_d, K), dtype=np.float32)
    fc_1d = np.zeros((n_d, K), dtype=np.float32)
    day_brokers: list[list[set[str]]] = [[set() for _ in range(K)] for _ in range(n_d)]

    for ei, ind_raw, fc_flag, org_c in zip(
        ei_arr, rep["industry_name"], rep["is_first_coverage"], rep["org_code"]
    ):
        ei_i = int(ei)
        if ei_i < 0 or ei_i >= n_d:
            continue
        tot_1d[ei_i] += 1.0
        ind_s = str(ind_raw or "").strip()
        sw2_s = ind_s if ind_s in sw2_to_k else EM_TO_SW2.get(ind_s)
        if sw2_s not in sw2_to_k:
            continue
        k = sw2_to_k[sw2_s]
        cnt_1d[ei_i, k] += 1.0
        if bool(fc_flag):
            fc_1d[ei_i, k] += 1.0
        oc = str(org_c or "").strip()
        if oc:
            day_brokers[ei_i][k].add(oc)

    def _roll_sum_1d(arr: np.ndarray, win: int) -> np.ndarray:
        cs = np.cumsum(arr.astype(np.float64))
        out = np.empty_like(cs)
        out[:win] = cs[:win]
        out[win:] = cs[win:] - cs[:-win]
        return out.astype(np.float32)[:, None]

    def _roll_sum(mat: np.ndarray, win: int) -> np.ndarray:
        cs = np.cumsum(mat.astype(np.float64), axis=0)
        out = np.empty_like(cs)
        out[:win] = cs[:win]
        out[win:] = cs[win:] - cs[:-win]
        return out.astype(np.float32)

    cnt_5d = _roll_sum(cnt_1d, 5)
    cnt_20d = _roll_sum(cnt_1d, 20)
    cnt_30d = _roll_sum(cnt_1d, 30)
    cnt_60d = _roll_sum(cnt_1d, 60)
    fc_20d = _roll_sum(fc_1d, 20)

    sh_5d = (cnt_5d / np.maximum(_roll_sum_1d(tot_1d, 5), 1.0)).astype(np.float32)
    sh_20d = (cnt_20d / np.maximum(_roll_sum_1d(tot_1d, 20), 1.0)).astype(np.float32)
    sh_30d = (cnt_30d / np.maximum(_roll_sum_1d(tot_1d, 30), 1.0)).astype(np.float32)
    sh_60d = (cnt_60d / np.maximum(_roll_sum_1d(tot_1d, 60), 1.0)).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        fc_sh_20d = np.where(cnt_20d > 0, fc_20d / np.maximum(cnt_20d, 1.0), 0.0).astype(np.float32)

    valid_all = np.ones(n_d, dtype=bool)
    z_20v120 = _causal_prior_zscore(sh_20d, valid_all, win=120, min_p=30, std_floor=5e-4)

    brk_cnt_20d = np.zeros((n_d, K), dtype=np.float32)
    for k in range(K):
        ref: Counter[str] = Counter()
        for t in range(n_d):
            for oc in day_brokers[t][k]:
                ref[oc] += 1
            if t >= 20:
                for oc in day_brokers[t - 20][k]:
                    ref[oc] -= 1
                    if ref[oc] <= 0:
                        del ref[oc]
            brk_cnt_20d[t, k] = float(len(ref))

    valid_2d = np.ones((n_d, K), dtype=bool)
    sh_30d_pct250 = _causal_pct_rank_time(sh_30d, valid_2d, win=250, min_p=60)
    p95_flag = np.where(
        np.isfinite(sh_30d_pct250),
        ((sh_30d_pct250 >= 0.95) & (cnt_30d >= 5)).astype(np.float32),
        np.nan,
    ).astype(np.float32)

    yellow_alarm = np.where(
        np.isfinite(p95_flag) & np.isfinite(sw2_ret60_mat),
        ((p95_flag == 1.0) & (sw2_ret60_mat >= 0.15)).astype(np.float32),
        np.nan,
    ).astype(np.float32)

    escape_alarm = np.where(
        np.isfinite(p95_flag) & np.isfinite(sw2_ret60_mat) & np.isfinite(retail_pct_rank_mat),
        ((p95_flag == 1.0) & (sw2_ret60_mat >= 0.25) & (retail_pct_rank_mat >= 0.70)).astype(np.float32),
        np.nan,
    ).astype(np.float32)

    def _lag1(a: np.ndarray) -> np.ndarray:
        out = np.full_like(a, np.nan)
        out[1:] = a[:-1]
        return out

    return pd.DataFrame({
        "trade_date": np.repeat(cal_dates_2021, K),
        "parent_sw2": np.tile(np.array(sw2_names_real, dtype=object), n_d),
        "ind_rep_cnt_1d": cnt_1d.reshape(-1),
        "ind_rep_cnt_5d": cnt_5d.reshape(-1),
        "ind_rep_cnt_20d": cnt_20d.reshape(-1),
        "ind_rep_cnt_30d": cnt_30d.reshape(-1),
        "ind_rep_share_5d": sh_5d.reshape(-1),
        "ind_rep_share_20d": sh_20d.reshape(-1),
        "ind_rep_share_30d": sh_30d.reshape(-1),
        "ind_rep_share_60d": sh_60d.reshape(-1),
        "ind_rep_z_20v120": z_20v120.reshape(-1),
        "ind_rep_first_cov_share_20d": fc_sh_20d.reshape(-1),
        "ind_rep_broker_cnt_20d": brk_cnt_20d.reshape(-1),
        "ind_rep_share_30d_pct250": sh_30d_pct250.reshape(-1),
        "ind_rep_crowding_p95_flag": p95_flag.reshape(-1),
        "ind_rep_crowding_yellow_alarm": yellow_alarm.reshape(-1),
        "ind_rep_crowding_escape_alarm": escape_alarm.reshape(-1),
        "ind_rep_cnt_20d_t1": _lag1(cnt_20d).reshape(-1),
        "ind_rep_share_20d_t1": _lag1(sh_20d).reshape(-1),
        "ind_rep_share_30d_t1": _lag1(sh_30d).reshape(-1),
        "ind_rep_z_20v120_t1": _lag1(z_20v120).reshape(-1),
        "ind_rep_first_cov_share_20d_t1": _lag1(fc_sh_20d).reshape(-1),
        "ind_rep_broker_cnt_20d_t1": _lag1(brk_cnt_20d).reshape(-1),
        "ind_rep_share_30d_pct250_t1": _lag1(sh_30d_pct250).reshape(-1),
        "ind_rep_crowding_p95_flag_t1": _lag1(p95_flag).reshape(-1),
        "ind_rep_crowding_yellow_alarm_t1": _lag1(yellow_alarm).reshape(-1),
        "ind_rep_crowding_escape_alarm_t1": _lag1(escape_alarm).reshape(-1),
    })


def _prepare_src_table(src_df: pd.DataFrame, key_cols: list[str], prefix: str = "", skip_cols: set[str] | None = None):
    skip = set(key_cols) | (skip_cols or set())
    if len(key_cols) == 1:
        k = key_cols[0]
        kmap = {str(v): i for i, v in enumerate(src_df[k].astype(str))}
    else:
        k1, k2 = key_cols
        kmap = {(str(a), str(b)): i for i, (a, b) in enumerate(zip(src_df[k1], src_df[k2]))}

    col_specs = []
    for col in src_df.columns:
        if col in skip:
            continue
        out_name = f"{prefix}{col}"
        is_str = (src_df[col].dtype == object or str(src_df[col].dtype) == "string")
        arr = src_df[col].to_numpy() if is_str else src_df[col].to_numpy(dtype=np.float32)
        col_specs.append((out_name, is_str, arr))
    return key_cols, kmap, col_specs


def build_and_save_panel(out_path: Path, cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    dates_all = np.array([str(x) for x in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    t_end = int(np.searchsorted(dates_all, cutoff_date, side="right")) if cutoff_date is not None else len(dates_all)
    i_start_2015 = int(np.searchsorted(dates_all, "2015-01-05"))

    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)

    dates_s, mkt_amt_yi, ret1_s, ret20_s, amt20_s, flags_s = _compute_stock_bitmasks_and_amt(dates_all, t_end, i_start_2015)
    stock_mats = {"ret1_s": ret1_s, "ret20_s": ret20_s, "amt20_s": amt20_s, "flags_s": flags_s}
    del ret1_s, ret20_s, amt20_s, flags_s

    part_sw2, mkt_extra, sw2_ret60_mat = _aggregate_layer(
        "SW2", dates_s, i_start_2015, "sw_l2.npy", vocab["sw2"], vocab["unk2"],
        stock_mats, False, vocab["sw1"], vocab["sw2"], mkt_amt_yi,
    )
    part_sw3, _, _ = _aggregate_layer(
        "SW3", dates_s, i_start_2015, "sw_l3.npy", vocab["sw3"], vocab["unk3"],
        stock_mats, True, vocab["sw1"], vocab["sw2"], mkt_amt_yi,
    )
    del stock_mats
    gc.collect()

    i16 = int(np.searchsorted(dates_s, "2016-01-04"))
    cal_2016 = dates_s[i16:]
    cal_2021 = dates_s[dates_s >= "2021-01-04"]
    max_dt = str(dates_s[-1])

    # Load compact auxiliary tables using Parquet filters & column projection
    heat = pd.read_parquet(
        DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet",
        filters=[("theme_layer", "==", "SW2"), ("trade_date", "<=", max_dt)],
    ).rename(columns={"theme_name": "parent_sw2"})

    sw2_names_real = sorted([s for s in vocab["sw2"] if s != "未知"])
    sw2_to_k = {s: i for i, s in enumerate(sw2_names_real)}
    d2i_21 = {str(d): i for i, d in enumerate(cal_2021)}
    ret_pct_mat = np.full((len(cal_2021), len(sw2_names_real)), np.nan, dtype=np.float32)

    for d, s, v in zip(heat["trade_date"], heat["parent_sw2"], heat["retail_lag_pct_rank"]):
        if pd.notna(v):
            di = d2i_21.get(str(d))
            ki = sw2_to_k.get(str(s))
            if di is not None and ki is not None:
                ret_pct_mat[di, ki] = np.float32(v)

    ind_rep_df = _build_industry_reports_features(
        cal_2021, sw2_names_real, cutoff_date=max_dt,
        sw2_ret60_mat=sw2_ret60_mat, retail_pct_rank_mat=ret_pct_mat,
    )
    del sw2_ret60_mat, ret_pct_mat

    reg_skip = {
        "flash_avail_flag", "ir_avail_flag", "retail_avail_flag", "retail_sources_active",
        "top5_themes_today", "top3_themes_20d", "top5_sw2_today", "top3_sw2_20d",
        "top3_inst_lead_themes_today", "top3_golden_themes_today",
        "top5_themes_today_t1", "top3_themes_20d_t1", "top5_sw2_today_t1", "top3_golden_themes_today_t1",
    }
    reg_cols = [
        c for c in pq.ParquetFile(DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet").schema_arrow.names
        if c not in reg_skip
    ]
    reg = pd.read_parquet(
        DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet",
        columns=reg_cols,
        filters=[("trade_date", "<=", max_dt)],
    )

    join_specs = [
        _prepare_src_table(mkt_extra, ["trade_date"]),
        _prepare_src_table(heat, ["trade_date", "parent_sw2"], skip_cols={"theme_layer", "theme_id", "sw1_group"}),
        _prepare_src_table(ind_rep_df, ["trade_date", "parent_sw2"]),
        _prepare_src_table(reg, ["trade_date"], prefix="reg_", skip_cols={"trade_date"}),
    ]
    del mkt_extra, heat, ind_rep_df, reg
    gc.collect()

    # Build Arrow schema from part_sw2 + join_specs
    part_schema = pq.ParquetFile(part_sw2).schema_arrow
    base_cols = part_schema.names
    fields = [part_schema.field(c) for c in base_cols]
    fields.append(pa.field("heat_is_parent_sw2", pa.float32()))
    for _kcols, _kmap, col_specs in join_specs:
        for cname, is_str, _arr in col_specs:
            fields.append(pa.field(cname, pa.string() if is_str else pa.float32()))
    schema = pa.schema(fields)
    n_cols = len(fields)

    # Stream part_sw2 + part_sw3 in 220-date batches (~75k rows per batch) -> Peak extra RAM < 80 MB!
    n_rows = 0
    sw2_set: set[str] = set()
    sw3_set: set[str] = set()
    dt0: str | None = None
    dt1: str | None = None
    pre21_nonnull_errors = 0
    date_step = 220

    with pq.ParquetWriter(out_path, schema, compression="zstd") as writer:
        for d0 in range(0, len(cal_2016), date_step):
            c_lo = str(cal_2016[d0])
            c_hi = str(cal_2016[min(len(cal_2016) - 1, d0 + date_step - 1)])
            c2 = pd.read_parquet(part_sw2, filters=[("trade_date", ">=", c_lo), ("trade_date", "<=", c_hi)])
            c3 = pd.read_parquet(part_sw3, filters=[("trade_date", ">=", c_lo), ("trade_date", "<=", c_hi)])
            sub_b = pd.concat([c2, c3], ignore_index=True)
            del c2, c3
            if sub_b.empty:
                continue
            sub_b = sub_b.sort_values(["trade_date", "layer", "ind_name"]).reset_index(drop=True)

            n_rows += len(sub_b)
            if dt0 is None:
                dt0 = str(sub_b["trade_date"].iloc[0])
            dt1 = str(sub_b["trade_date"].iloc[-1])
            sw2_set.update(sub_b.loc[sub_b["layer"] == "SW2", "ind_name"].unique().tolist())
            sw3_set.update(sub_b.loc[sub_b["layer"] == "SW3", "ind_name"].unique().tolist())

            td_sl = sub_b["trade_date"].to_numpy()
            ly_sl = sub_b["layer"].to_numpy()
            p2_sl = sub_b["parent_sw2"].to_numpy()
            pre21_sl = td_sl < "2021-01-04"

            pa_arrays = []
            for c in base_cols:
                sl = sub_b[c].to_numpy()
                pa_arrays.append(pa.array(sl.tolist(), type=pa.string()) if part_schema.field(c).type == pa.string() else pa.array(sl))

            h_is_p = np.where(td_sl >= "2021-01-04", np.where(ly_sl == "SW3", 1.0, 0.0), np.nan).astype(np.float32)
            if np.any(pre21_sl) and np.any(np.isfinite(h_is_p[pre21_sl])):
                pre21_nonnull_errors += 1
            pa_arrays.append(pa.array(h_is_p))

            for idx_js, (kcols, kmap, col_specs) in enumerate(join_specs):
                if len(kcols) == 1:
                    idx_arr = np.array([kmap.get(str(v), -1) for v in td_sl], dtype=np.int32)
                else:
                    idx_arr = np.array([kmap.get((str(a), str(b)), -1) for a, b in zip(td_sl, p2_sl)], dtype=np.int32)
                hit = idx_arr >= 0
                safe_idx = np.maximum(idx_arr, 0)
                for _cname, is_str, arr in col_specs:
                    if is_str:
                        vals = np.where(hit, arr[safe_idx], None).astype(object)
                        if idx_js >= 1 and np.any(pre21_sl) and pd.notna(vals[pre21_sl]).any():
                            pre21_nonnull_errors += 1
                        pa_arrays.append(pa.array(vals, type=pa.string(), from_pandas=True))
                    else:
                        vals = np.where(hit, arr[safe_idx], np.float32(np.nan)).astype(np.float32)
                        if idx_js >= 1 and np.any(pre21_sl) and np.isfinite(vals[pre21_sl]).any():
                            pre21_nonnull_errors += 1
                        pa_arrays.append(pa.array(vals))

            tbl = pa.table(pa_arrays, schema=schema)
            writer.write_table(tbl)
            del sub_b, pa_arrays, tbl
            gc.collect()

    for pp in (part_sw2, part_sw3):
        if pp.exists():
            pp.unlink()

    assert pre21_nonnull_errors == 0, f"2016-2020 non-null leak detected: {pre21_nonnull_errors}"
    del join_specs
    pa.default_memory_pool().release_unused()
    gc.collect()
    meta = {
        "rows": int(n_rows), "cols": int(n_cols),
        "dt0": dt0 or "", "dt1": dt1 or "",
        "n_sw2": len(sw2_set), "n_sw3": len(sw3_set),
        "peak_rss_mb": rss_mb(), "elapsed_sec": round(time.time() - t0, 1),
    }
    print(
        f"[Saved {cutoff_date or 'FULL'}] {n_rows:,} rows x {n_cols} cols ({dt0}..{dt1}) "
        f"| SW2={len(sw2_set)}, SW3={len(sw3_set)} | RSS={meta['peak_rss_mb']} MB | {meta['elapsed_sec']}s",
        flush=True,
    )
    return meta


def verify_truncation_pair(out_full: Path, out_trunc: Path, full_meta: dict, trunc_meta: dict, total_elapsed: float) -> dict:
    pf_full = pq.ParquetFile(out_full)
    pf_tr = pq.ParquetFile(out_trunc)
    cols = pf_full.schema_arrow.names
    assert cols == pf_tr.schema_arrow.names

    kf = pd.read_parquet(out_full, columns=["trade_date", "layer", "ind_name"])
    mask_le = (kf["trade_date"] <= "2024-12-31").to_numpy()
    kf_sub = kf.loc[mask_le].reset_index(drop=True)
    kt = pd.read_parquet(out_trunc, columns=["trade_date", "layer", "ind_name"])
    assert len(kf_sub) == len(kt), f"Row mismatch: {len(kf_sub)} vs {len(kt)}"
    for kc in ("trade_date", "layer", "ind_name"):
        assert (kf_sub[kc].astype(str).to_numpy() == kt[kc].astype(str).to_numpy()).all(), f"Key mismatch {kc}"
    del kf, kf_sub, kt
    gc.collect()

    feat_cols = [c for c in cols if c not in ("trade_date", "layer", "ind_name")]
    max_diff = 0.0
    worst_col = ""
    nan_mismatches = 0
    str_mismatches = 0
    nonzero_cols = {}

    batch_sz = 20
    for i0 in range(0, len(feat_cols), batch_sz):
        bcols = feat_cols[i0 : i0 + batch_sz]
        df_f = pd.read_parquet(out_full, columns=bcols).loc[mask_le].reset_index(drop=True)
        df_t = pd.read_parquet(out_trunc, columns=bcols)
        for col in bcols:
            if df_f[col].dtype == object or str(df_f[col].dtype) == "string":
                sa = df_f[col].fillna("__NA__").astype(str).to_numpy()
                sb = df_t[col].fillna("__NA__").astype(str).to_numpy()
                mm = int(np.sum(sa != sb))
                if mm > 0:
                    str_mismatches += mm
                    nonzero_cols[col] = float(mm)
            else:
                a = df_f[col].to_numpy(dtype=np.float64)
                b = df_t[col].to_numpy(dtype=np.float64)
                nm = int(np.sum(np.isnan(a) != np.isnan(b)))
                if nm > 0:
                    nan_mismatches += nm
                    nonzero_cols[f"{col}__nan"] = float(nm)
                fin = np.isfinite(a) & np.isfinite(b)
                d = float(np.max(np.abs(a[fin] - b[fin]))) if np.any(fin) else 0.0
                if d > max_diff:
                    max_diff = d
                    worst_col = col
                if d > 0.0:
                    nonzero_cols[col] = d
        del df_f, df_t
        gc.collect()

    if out_trunc.exists():
        out_trunc.unlink()

    ver_rss = rss_mb()
    peak_rss = max(float(full_meta["peak_rss_mb"]), float(trunc_meta["peak_rss_mb"]), ver_rss)
    status = "PASS" if (max_diff == 0.0 and nan_mismatches == 0 and str_mismatches == 0) else "FAIL"
    proof = {
        "trunc_date": "2024-12-31",
        "full_rows": full_meta["rows"],
        "full_cols": full_meta["cols"],
        "full_date_range": [full_meta["dt0"], full_meta["dt1"]],
        "unique_sw2_count": full_meta["n_sw2"],
        "unique_sw3_count": full_meta["n_sw3"],
        "trunc_rows_checked": trunc_meta["rows"],
        "cols_checked": len(feat_cols),
        "nan_mask_mismatches": int(nan_mismatches),
        "str_mismatches": int(str_mismatches),
        "nonzero_diff_cols": nonzero_cols,
        "max_abs_diff": max_diff,
        "worst_col": worst_col,
        "stage_peak_rss_mb": {"full": full_meta["peak_rss_mb"], "trunc": trunc_meta["peak_rss_mb"], "verify": ver_rss},
        "peak_rss_mb": peak_rss,
        "elapsed_sec": round(total_elapsed, 1),
        "status": status,
    }
    with open(OUT_DIR / "trunc_20241231_proof_s2_w1a.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)

    print(f"[TRUNC-20241231 PROOF] {json.dumps(proof, ensure_ascii=False)}", flush=True)
    assert status == "PASS", f"TRUNCATION FAILED: {proof}"
    return proof


def main() -> None:
    import argparse
    import subprocess

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["all", "full", "trunc", "verify"], default="all")
    args = ap.parse_args()

    out_full = OUT_DIR / "s2_sw2_sw3_daily_pit_2016_2026.parquet"
    out_trunc = Path("/tmp/s2_sw2_sw3_daily_pit_trunc_20241231.parquet")
    full_meta_p = Path("/tmp/s2_full_meta.json")
    trunc_meta_p = Path("/tmp/s2_trunc_meta.json")

    if args.mode == "full":
        m = build_and_save_panel(out_full, cutoff_date=None)
        full_meta_p.write_text(json.dumps(m), encoding="utf-8")
    elif args.mode == "trunc":
        m = build_and_save_panel(out_trunc, cutoff_date="2024-12-31")
        trunc_meta_p.write_text(json.dumps(m), encoding="utf-8")
    elif args.mode == "verify":
        fm = json.loads(full_meta_p.read_text(encoding="utf-8"))
        tm = json.loads(trunc_meta_p.read_text(encoding="utf-8"))
        verify_truncation_pair(out_full, out_trunc, fm, tm, fm["elapsed_sec"] + tm["elapsed_sec"])
    else:
        t0 = time.time()
        script = str(Path(__file__).resolve())
        for sub_mode in ("full", "trunc", "verify"):
            subprocess.run([sys.executable, "-u", script, "--mode", sub_mode], check=True)
        for p in (full_meta_p, trunc_meta_p):
            if p.exists():
                p.unlink()
        print(f"[ALL DONE] Total wall={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

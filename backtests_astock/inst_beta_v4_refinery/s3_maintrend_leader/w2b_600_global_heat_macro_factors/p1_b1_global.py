#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p1_b1_global.py
Domain 1 (`B1_Global_CrossAsset_Agnostic`, 112 factors, 100% `FULL_10Y_2016_2026`):
  - Full encoding of all 40 `global_cross_asset_agnostic_factors_40.json` factors (strictly <= T causal!)
  - Systematic S3 extensions (~72 factors): 40d/60d/90d cross-asset scissors, corr60/corr120-gated
    low-pos relay, US 120d/250d breakout x CN trend alignment, commodity momentum & MA20<MA60 peak-reversal
    guard, FRED real-rate/yield-curve/credit-spread/FX x 7 equal-weight industry buckets, and
    overnight US-spike -> CN high-open gap trap shields.
  - 100% sector-agnostic symmetric across 7 buckets; strictly date_us < T_cn (+2 biz-day buffer on DEXCHUS/DTWEXBGS);
    ZERO akshare, ZERO yfinance, ZERO hk_daily, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2b_common import (
    BUCKETS,
    RAW_CACHE_FULL,
    S1_W1_DIR,
    S3_W2B_DIR,
    TMP_SLICE_DIR,
    US_DB_DIR,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    load_arr,
    load_raw_ctx,
    within_group_rank_pct,
)

US_INVENTORY = {
    "benchmarks": ["GSPC", "IXIC", "QQQ", "SPY", "IWM", "RUT", "DIA", "DX-Y_NYB", "TNX", "VIX"],
    "sectors": sorted({e for b in BUCKETS for e in b["etfs"]}),
    "commodities": ["GC_F", "SI_F", "HG_F", "ALI_F", "CL_F", "BZ_F", "NG_F", "ZC_F", "ZS_F", "ZW_F", "LE_F", "HE_F", "PA_F", "PL_F"],
    "macro": ["DFII10", "DFII5", "DGS10", "DGS2", "T10Y2Y", "T10Y3M", "T10YIE", "BAA10Y", "AAA10Y", "DTWEXBGS", "DEXCHUS", "VIXCLS", "NFCI", "STLFSI4"],
}


def _load_us_series_causal(cutoff: str) -> tuple[dict, dict]:
    series_dict, vol_dict = {}, {}
    for cat, syms in US_INVENTORY.items():
        for sym in syms:
            fp = US_DB_DIR / cat / f"{sym}.parquet"
            df = pd.read_parquet(fp)
            idx = pd.to_datetime(df.index).tz_localize(None)
            d_str = idx.strftime("%Y-%m-%d")
            # STRICT PHYSICAL TRUNCATION BEFORE ANY ffill / rolling!
            keep = d_str <= cutoff
            df = df.iloc[keep].copy()
            d_str = d_str[keep]
            col = "value" if cat == "macro" else ("adj_close" if "adj_close" in df.columns else "close")
            s = pd.Series(df[col].to_numpy(np.float64), index=pd.Index(d_str, name="date"))
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if cat == "macro":
                s = s.dropna()
            elif s.isna().any():
                s = s.ffill()
            series_dict[(cat, sym)] = s
            if cat == "sectors" and "volume" in df.columns:
                vs = pd.Series(df["volume"].to_numpy(np.float64), index=pd.Index(d_str, name="date"))
                vs = vs[~vs.index.duplicated(keep="last")].sort_index()
                vol_dict[sym] = vs
    import pyarrow as _pa
    _pa.default_memory_pool().release_unused()
    gc.collect()
    return series_dict, vol_dict


def _build_global_macro_ts(cn_dates: np.ndarray, cutoff: str) -> dict:
    series_dict, vol_dict = _load_us_series_causal(cutoff)
    spy_s = series_dict[("benchmarks", "SPY")]
    spy_s = spy_s[spy_s.index >= "2014-01-01"].copy()
    us_dates = spy_s.index.to_numpy(dtype="<U10")
    n_us = len(us_dates)

    def _us_arr(cat: str, sym: str) -> np.ndarray:
        return series_dict[(cat, sym)].reindex(us_dates).ffill().to_numpy(np.float64)

    spy_lvl = spy_s.to_numpy(np.float64)
    qqq_lvl = _us_arr("benchmarks", "QQQ")
    iwm_lvl = _us_arr("benchmarks", "IWM")
    dxy_lvl = _us_arr("benchmarks", "DX-Y_NYB")
    kweb_lvl = _us_arr("sectors", "KWEB")
    fxi_lvl = _us_arr("sectors", "FXI")

    spy_r1 = np.zeros(n_us, dtype=np.float64)
    spy_r1[1:] = spy_lvl[1:] / np.maximum(spy_lvl[:-1], 1e-8) - 1.0
    spy_s_pd = pd.Series(spy_lvl)
    spy_r5 = spy_s_pd.pct_change(5).to_numpy()
    spy_r20 = spy_s_pd.pct_change(20).to_numpy()
    spy_r40 = spy_s_pd.pct_change(40).to_numpy()
    spy_r60 = spy_s_pd.pct_change(60).to_numpy()
    spy_r90 = spy_s_pd.pct_change(90).to_numpy()

    qqq_spy_r20 = (pd.Series(qqq_lvl).pct_change(20) - spy_s_pd.pct_change(20)).to_numpy()
    iwm_spy_r20 = (pd.Series(iwm_lvl).pct_change(20) - spy_s_pd.pct_change(20)).to_numpy()
    dxy_r20 = pd.Series(dxy_lvl).pct_change(20).to_numpy()
    dxy_r60 = pd.Series(dxy_lvl).pct_change(60).to_numpy()
    kf_r20 = 0.5 * pd.Series(kweb_lvl).pct_change(20).to_numpy() + 0.5 * pd.Series(fxi_lvl).pct_change(20).to_numpy()
    kf_r60 = 0.5 * pd.Series(kweb_lvl).pct_change(60).to_numpy() + 0.5 * pd.Series(fxi_lvl).pct_change(60).to_numpy()

    n_b = len(BUCKETS)
    bkt_lvl = np.ones((n_b, n_us), dtype=np.float64)
    bkt_r1 = np.zeros((n_b, n_us), dtype=np.float64)
    bkt_r5 = np.full((n_b, n_us), np.nan)
    bkt_r20 = np.full((n_b, n_us), np.nan)
    bkt_r40 = np.full((n_b, n_us), np.nan)
    bkt_r60 = np.full((n_b, n_us), np.nan)
    bkt_r90 = np.full((n_b, n_us), np.nan)
    bkt_r60_lag5 = np.full((n_b, n_us), np.nan)
    bkt_r120_lag20 = np.full((n_b, n_us), np.nan)
    bkt_ma20 = np.full((n_b, n_us), np.nan)
    bkt_ma60 = np.full((n_b, n_us), np.nan)
    bkt_hi20 = np.full((n_b, n_us), np.nan)
    bkt_hi120 = np.full((n_b, n_us), np.nan)
    bkt_hi250 = np.full((n_b, n_us), np.nan)
    bkt_rel_spy = np.full((n_b, n_us), np.nan)
    bkt_rel_spy_hi60 = np.full((n_b, n_us), np.nan)
    bkt_pct_hi120 = np.full((n_b, n_us), np.nan)
    bkt_pct_ab_ma20_spy = np.full((n_b, n_us), np.nan)
    bkt_pct_below_ma20 = np.full((n_b, n_us), np.nan)
    bkt_vol_ratio5 = np.full((n_b, n_us), np.nan)
    bkt_vol20 = np.full((n_b, n_us), np.nan)

    for b in BUCKETS:
        bi = b["id"]
        etfs = b["etfs"]
        mat_p = np.column_stack([_us_arr("sectors", e) for e in etfs])
        mat_r1 = np.zeros_like(mat_p)
        mat_r1[1:] = mat_p[1:] / np.maximum(mat_p[:-1], 1e-8) - 1.0
        ew_r1 = np.nanmean(mat_r1, axis=1)
        bkt_r1[bi] = ew_r1
        lvl = np.cumprod(1.0 + ew_r1)
        bkt_lvl[bi] = lvl

        s_lvl = pd.Series(lvl)
        bkt_r5[bi] = s_lvl.pct_change(5).to_numpy()
        bkt_r20[bi] = s_lvl.pct_change(20).to_numpy()
        bkt_r40[bi] = s_lvl.pct_change(40).to_numpy()
        bkt_r60[bi] = s_lvl.pct_change(60).to_numpy()
        bkt_r90[bi] = s_lvl.pct_change(90).to_numpy()
        bkt_r60_lag5[bi] = s_lvl.shift(5).pct_change(60).to_numpy()
        bkt_r120_lag20[bi] = s_lvl.shift(20).pct_change(120).to_numpy()
        bkt_ma20[bi] = s_lvl.rolling(20, min_periods=15).mean().to_numpy()
        bkt_ma60[bi] = s_lvl.rolling(60, min_periods=40).mean().to_numpy()
        bkt_hi20[bi] = s_lvl.rolling(20, min_periods=15).max().to_numpy()
        bkt_hi120[bi] = s_lvl.rolling(120, min_periods=60).max().to_numpy()
        bkt_hi250[bi] = s_lvl.rolling(250, min_periods=120).max().to_numpy()
        bkt_vol20[bi] = pd.Series(ew_r1).rolling(20, min_periods=15).std().to_numpy() * np.sqrt(252.0)

        rel = pd.Series(lvl / np.maximum(spy_lvl, 1e-8))
        bkt_rel_spy[bi] = rel.to_numpy()
        bkt_rel_spy_hi60[bi] = rel.rolling(60, min_periods=30).max().to_numpy()

        df_p = pd.DataFrame(mat_p)
        hi120_m = df_p.rolling(120, min_periods=60).max().to_numpy()
        ma20_m = df_p.rolling(20, min_periods=15).mean().to_numpy()
        r20_m = df_p.pct_change(20).to_numpy()
        bkt_pct_hi120[bi] = np.mean(mat_p >= 0.98 * hi120_m, axis=1)
        bkt_pct_ab_ma20_spy[bi] = np.mean((mat_p > ma20_m) & (r20_m > spy_r20[:, None]), axis=1)
        bkt_pct_below_ma20[bi] = np.mean(mat_p < ma20_m, axis=1)

        mat_v = np.column_stack([vol_dict[e].reindex(us_dates).ffill().to_numpy(np.float64) for e in etfs])
        df_v = pd.DataFrame(mat_v)
        v5 = df_v.rolling(5, min_periods=3).mean()
        v20 = df_v.rolling(20, min_periods=10).mean().shift(5)
        bkt_vol_ratio5[bi] = (v5 / v20.clip(lower=1.0)).mean(axis=1, skipna=True).to_numpy()

    univ_cmd = ["GC_F", "HG_F", "CL_F", "SI_F"]
    bkt_cmd_r20 = np.full((n_b, n_us), np.nan)
    bkt_cmd_r60 = np.full((n_b, n_us), np.nan)
    bkt_cmd_dd20_after_rally = np.zeros((n_b, n_us))
    bkt_cmd_struct_brk = np.zeros((n_b, n_us))
    for b in BUCKETS:
        bi = b["id"]
        cmds = b["commodities"] if len(b["commodities"]) > 0 else univ_cmd
        mat_c = np.column_stack([_us_arr("commodities", c) for c in cmds])
        mat_cr1 = np.zeros_like(mat_c)
        mat_cr1[1:] = mat_c[1:] / np.maximum(mat_c[:-1], 1e-8) - 1.0
        c_lvl = pd.Series(np.cumprod(1.0 + np.nanmean(mat_cr1, axis=1)))
        bkt_cmd_r20[bi] = c_lvl.pct_change(20).to_numpy()
        bkt_cmd_r60[bi] = c_lvl.pct_change(60).to_numpy()
        c_r60_l5 = c_lvl.shift(5).pct_change(60).to_numpy()
        c_r120_l20 = c_lvl.shift(20).pct_change(120).to_numpy()
        c_hi20 = c_lvl.rolling(20, min_periods=10).max().to_numpy()
        c_ma20 = c_lvl.rolling(20, min_periods=15).mean().to_numpy()
        c_ma60 = c_lvl.rolling(60, min_periods=40).mean().to_numpy()
        dd = np.maximum(0.0, 1.0 - c_lvl.to_numpy() / np.maximum(c_hi20, 1e-8))
        bkt_cmd_dd20_after_rally[bi] = np.where(c_r60_l5 >= 0.12, dd, 0.0)
        bkt_cmd_struct_brk[bi] = np.where((c_r120_l20 >= 0.12) & (c_lvl.to_numpy() < c_ma60) & (c_ma20 < c_ma60), np.maximum(0.0, c_ma60 / np.maximum(c_lvl.to_numpy(), 1e-8) - 1.0), 0.0)

    hg = pd.Series(_us_arr("commodities", "HG_F"))
    gc_s = pd.Series(_us_arr("commodities", "GC_F"))
    si_s = pd.Series(_us_arr("commodities", "SI_F"))
    cl_s = pd.Series(_us_arr("commodities", "CL_F"))
    ng_s = pd.Series(_us_arr("commodities", "NG_F"))
    cu_au_r20 = (hg / np.maximum(gc_s, 1e-8)).pct_change(20).to_numpy()
    cu_au_r60 = (hg / np.maximum(gc_s, 1e-8)).pct_change(60).to_numpy()
    au_si_r20 = (gc_s / np.maximum(si_s, 1e-8)).pct_change(20).to_numpy()
    cl_r20 = cl_s.pct_change(20).to_numpy()
    cl_r60 = cl_s.pct_change(60).to_numpy()
    cl_r20_abs = np.abs(cl_r20)
    gc_r20 = gc_s.pct_change(20).to_numpy()
    gc_r60 = gc_s.pct_change(60).to_numpy()
    hg_r20 = hg.pct_change(20).to_numpy()
    hg_r60 = hg.pct_change(60).to_numpy()
    ng_r20 = ng_s.pct_change(20).to_numpy()

    cn_arr = np.array(cn_dates, dtype="<U10")
    ui = np.searchsorted(us_dates, cn_arr, side="left") - 1
    assert np.all(ui >= 0) and np.all(us_dates[ui] < cn_arr), "CRITICAL US PIT LEAKAGE!"

    def _align_fred(sym: str, extra_lag: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s = series_dict[("macro", sym)]
        s = s[s.index >= "2014-01-01"].dropna()
        fd = s.index.to_numpy(dtype="<U10")
        fv = s.to_numpy(np.float64)
        idx = np.clip(np.searchsorted(fd, cn_arr, side="left") - 1 - extra_lag, 65, len(fd) - 1)
        assert np.all(fd[idx] < cn_arr), f"FRED leakage on {sym}"
        val = fv[idx]
        chg20 = fv[idx] - fv[np.maximum(idx - 20, 0)]
        chg60 = fv[idx] - fv[np.maximum(idx - 60, 0)]
        pct20 = fv[idx] / np.maximum(fv[np.maximum(idx - 20, 0)], 1e-8) - 1.0
        return val, chg20, chg60, pct20

    dfii10_v, dfii10_chg20, dfii10_chg60, _ = _align_fred("DFII10", 0)
    dgs10_v, dgs10_chg20, dgs10_chg60, _ = _align_fred("DGS10", 0)
    t10y2y_v, t10y2y_chg20, t10y2y_chg60, _ = _align_fred("T10Y2Y", 0)
    t10yie_v, t10yie_chg20, t10yie_chg60, _ = _align_fred("T10YIE", 0)
    baa10y_v, baa10y_chg20, baa10y_chg60, _ = _align_fred("BAA10Y", 0)
    nfci_v, nfci_chg20, _, _ = _align_fred("NFCI", 1)

    vix_s = series_dict[("macro", "VIXCLS")]
    vix_s = vix_s[vix_s.index >= "2014-01-01"].dropna()
    vix_fd = vix_s.index.to_numpy(dtype="<U10")
    vix_fv = vix_s.to_numpy(np.float64)
    vix_pct120 = vix_s.rolling(120, min_periods=30).rank(pct=True).to_numpy()
    vix_chg5 = vix_s.pct_change(5).to_numpy()
    vix_chg20 = vix_s.pct_change(20).to_numpy()
    vix_idx = np.clip(np.searchsorted(vix_fd, cn_arr, side="left") - 1, 30, len(vix_fd) - 1)
    assert np.all(vix_fd[vix_idx] < cn_arr)

    _, _, _, dexchus_pct20 = _align_fred("DEXCHUS", 2)
    _, _, dexchus_chg60, _ = _align_fred("DEXCHUS", 2)
    _, _, _, dtwex_pct20 = _align_fred("DTWEXBGS", 2)

    n_cn = len(cn_dates)
    rank_us_bkt_20 = np.full((n_b, n_cn), np.nan)
    rank_us_bkt_60 = np.full((n_b, n_cn), np.nan)
    for t in range(n_cn):
        c20 = bkt_r20[:, ui[t]]
        if np.all(np.isfinite(c20)):
            rank_us_bkt_20[:, t] = np.argsort(np.argsort(c20)) / (n_b - 1.0)
        c60 = bkt_r60[:, ui[t]]
        if np.all(np.isfinite(c60)):
            rank_us_bkt_60[:, t] = np.argsort(np.argsort(c60)) / (n_b - 1.0)

    return {
        "bkt_lvl": bkt_lvl[:, ui], "bkt_r1": bkt_r1[:, ui], "bkt_r5": bkt_r5[:, ui],
        "bkt_r20": bkt_r20[:, ui], "bkt_r40": bkt_r40[:, ui], "bkt_r60": bkt_r60[:, ui], "bkt_r90": bkt_r90[:, ui],
        "bkt_r60_lag5": bkt_r60_lag5[:, ui], "bkt_r120_lag20": bkt_r120_lag20[:, ui],
        "bkt_ma20": bkt_ma20[:, ui], "bkt_ma60": bkt_ma60[:, ui],
        "bkt_hi20": bkt_hi20[:, ui], "bkt_hi120": bkt_hi120[:, ui], "bkt_hi250": bkt_hi250[:, ui],
        "bkt_rel_spy": bkt_rel_spy[:, ui], "bkt_rel_spy_hi60": bkt_rel_spy_hi60[:, ui],
        "bkt_pct_hi120": bkt_pct_hi120[:, ui], "bkt_pct_ab_ma20_spy": bkt_pct_ab_ma20_spy[:, ui],
        "bkt_pct_below_ma20": bkt_pct_below_ma20[:, ui], "bkt_vol_ratio5": bkt_vol_ratio5[:, ui],
        "bkt_vol20": bkt_vol20[:, ui],
        "bkt_cmd_r20": bkt_cmd_r20[:, ui], "bkt_cmd_r60": bkt_cmd_r60[:, ui],
        "bkt_cmd_dd20_after_rally": bkt_cmd_dd20_after_rally[:, ui], "bkt_cmd_struct_brk": bkt_cmd_struct_brk[:, ui],
        "rank_us_bkt_20": rank_us_bkt_20, "rank_us_bkt_60": rank_us_bkt_60,
        "spy_r1": spy_r1[ui], "spy_r5": spy_r5[ui], "spy_r20": spy_r20[ui],
        "spy_r40": spy_r40[ui], "spy_r60": spy_r60[ui], "spy_r90": spy_r90[ui],
        "qqq_spy_r20": qqq_spy_r20[ui], "iwm_spy_r20": iwm_spy_r20[ui],
        "dxy_r20": dxy_r20[ui], "dxy_r60": dxy_r60[ui],
        "kf_r20": kf_r20[ui], "kf_r60": kf_r60[ui],
        "cu_au_r20": cu_au_r20[ui], "cu_au_r60": cu_au_r60[ui], "au_si_r20": au_si_r20[ui],
        "cl_r20": cl_r20[ui], "cl_r60": cl_r60[ui], "cl_r20_abs": cl_r20_abs[ui],
        "gc_r20": gc_r20[ui], "gc_r60": gc_r60[ui], "hg_r20": hg_r20[ui], "hg_r60": hg_r60[ui], "ng_r20": ng_r20[ui],
        "dfii10_v": dfii10_v, "dfii10_chg20": dfii10_chg20, "dfii10_chg60": dfii10_chg60,
        "dgs10_v": dgs10_v, "dgs10_chg20": dgs10_chg20, "dgs10_chg60": dgs10_chg60,
        "t10y2y_v": t10y2y_v, "t10y2y_chg20": t10y2y_chg20, "t10y2y_chg60": t10y2y_chg60,
        "t10yie_chg20": t10yie_chg20, "t10yie_chg60": t10yie_chg60,
        "baa10y_v": baa10y_v, "baa10y_chg20": baa10y_chg20, "baa10y_chg60": baa10y_chg60,
        "nfci_v": nfci_v, "nfci_chg20": nfci_chg20,
        "vix_val": vix_fv[vix_idx], "vix_pct120": vix_pct120[vix_idx],
        "vix_chg5": vix_chg5[vix_idx], "vix_chg20": vix_chg20[vix_idx],
        "dexchus_pct20": dexchus_pct20, "dexchus_chg60": dexchus_chg60, "dtwex_pct20": dtwex_pct20,
    }


def _compute_cn_sector_dynamics(ctx: dict, g: dict) -> dict:
    """Compute strictly causal CN SW1 & 7-bucket daily aggregates on full `T_ev` (chunked low-RSS)."""
    dates_ev = ctx["dates_ev"]
    T_ev, N, i16 = ctx["T_ev"], ctx["N"], ctx["i16"]
    raw_dir = ctx["raw_dir"]
    n_sw1 = len(ctx["sw_vocab"]["sw1"])
    n_b = len(BUCKETS)

    ht_mm = np.load(raw_dir / "has_trade.npy", mmap_mode="r")
    st_mm = np.load(raw_dir / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(raw_dir / "days_listed.npy", mmap_mode="r")
    rc_mm = np.load(raw_dir / "raw_close.npy", mmap_mode="r")
    r1_mm = np.load(raw_dir / "ret_1d.npy", mmap_mode="r")
    s1_mm = np.load(raw_dir / "sw1_id.npy", mmap_mode="r")
    bk_mm = np.load(raw_dir / "bkt_id.npy", mmap_mode="r")

    sw1_sum = np.zeros((n_sw1, T_ev), dtype=np.float64)
    sw1_cnt = np.zeros((n_sw1, T_ev), dtype=np.int64)
    bkt_sum = np.zeros((n_b, T_ev), dtype=np.float64)
    bkt_cnt = np.zeros((n_b, T_ev), dtype=np.int64)

    for c0 in range(0, N, 1200):
        c1 = min(N, c0 + 1200)
        ht = np.array(ht_mm[i16:, c0:c1], dtype=bool)
        st = np.array(st_mm[i16:, c0:c1], dtype=np.int8)
        dl = np.array(dl_mm[i16:, c0:c1], dtype=np.int32)
        rc = np.array(rc_mm[i16:, c0:c1], dtype=np.float32)
        r1 = np.array(r1_mm[i16:, c0:c1], dtype=np.float32)
        s1_c = np.array(s1_mm[:, c0:c1], dtype=np.int16)
        bk_c = np.array(bk_mm[:, c0:c1], dtype=np.int8)
        elig = ht & (st == 0) & (dl >= 60) & np.isfinite(rc) & (rc >= 1.2) & np.isfinite(r1)
        for t in range(T_ev):
            m = elig[t]
            if not m.any():
                continue
            rv = np.clip(r1[t, m].astype(np.float64), -0.25, 0.25)
            s1 = s1_c[t, m]
            vs1 = s1 >= 0
            if vs1.any():
                sw1_cnt[:, t] += np.bincount(s1[vs1], minlength=n_sw1)
                sw1_sum[:, t] += np.bincount(s1[vs1], weights=rv[vs1], minlength=n_sw1)
            bk = bk_c[t, m]
            vb = bk >= 0
            if vb.any():
                bkt_cnt[:, t] += np.bincount(bk[vb], minlength=n_b)
                bkt_sum[:, t] += np.bincount(bk[vb], weights=rv[vb], minlength=n_b)
        del ht, st, dl, rc, r1, s1_c, bk_c, elig
    del ht_mm, st_mm, dl_mm, rc_mm, r1_mm, s1_mm, bk_mm
    gc.collect()

    sw1_r1 = np.where(sw1_cnt > 0, sw1_sum / np.maximum(sw1_cnt, 1), 0.0)
    cn_bkt_r1 = np.where(bkt_cnt > 0, bkt_sum / np.maximum(bkt_cnt, 1), 0.0)

    sw1_lvl = np.cumprod(1.0 + sw1_r1, axis=1)
    cn_bkt_lvl = np.cumprod(1.0 + cn_bkt_r1, axis=1)

    pb = pd.read_parquet(S1_W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet", columns=["date", "csi300_close"])
    pb["date"] = pb["date"].astype(str).str.slice(0, 10)
    csi_c = pd.DataFrame({"date": dates_ev}).merge(pb, on="date", how="left")["csi300_close"].ffill().to_numpy(np.float64)
    csi_s = pd.Series(csi_c)
    csi_r20 = csi_s.pct_change(20).to_numpy()
    csi_r40 = csi_s.pct_change(40).to_numpy()
    csi_r60 = csi_s.pct_change(60).to_numpy()
    csi_r90 = csi_s.pct_change(90).to_numpy()

    def _pct_mat(lvl: np.ndarray, w: int) -> np.ndarray:
        return np.column_stack([pd.Series(lvl[i]).pct_change(w).to_numpy() for i in range(lvl.shape[0])]).T

    sw1_r20 = _pct_mat(sw1_lvl, 20)
    sw1_r40 = _pct_mat(sw1_lvl, 40)
    sw1_r60 = _pct_mat(sw1_lvl, 60)
    sw1_r90 = _pct_mat(sw1_lvl, 90)
    cn_bkt_r20 = _pct_mat(cn_bkt_lvl, 20)
    cn_bkt_r40 = _pct_mat(cn_bkt_lvl, 40)
    cn_bkt_r60 = _pct_mat(cn_bkt_lvl, 60)

    rank_cn_bkt_20 = np.full((n_b, T_ev), np.nan)
    rank_cn_bkt_60 = np.full((n_b, T_ev), np.nan)
    for t in range(T_ev):
        c20 = cn_bkt_r20[:, t]
        if np.all(np.isfinite(c20)):
            rank_cn_bkt_20[:, t] = np.argsort(np.argsort(c20)) / (n_b - 1.0)
        c60 = cn_bkt_r60[:, t]
        if np.all(np.isfinite(c60)):
            rank_cn_bkt_60[:, t] = np.argsort(np.argsort(c60)) / (n_b - 1.0)

    sw1_names = ctx["sw_vocab"]["sw1"]
    sw1_to_b = ctx["sw_vocab"]  # use SW1_TO_BKT directly
    from s3_w2b_common import SW1_TO_BKT

    sw1_corr20 = np.full((n_sw1, T_ev), np.nan)
    sw1_corr60 = np.full((n_sw1, T_ev), np.nan)
    sw1_corr120 = np.full((n_sw1, T_ev), np.nan)
    sw1_beta60 = np.full((n_sw1, T_ev), np.nan)
    scis_raw_20 = np.full((n_sw1, T_ev), np.nan)
    scis_raw_40 = np.full((n_sw1, T_ev), np.nan)
    scis_raw_60 = np.full((n_sw1, T_ev), np.nan)
    scis_raw_90 = np.full((n_sw1, T_ev), np.nan)
    scis_rel_20 = np.full((n_sw1, T_ev), np.nan)
    scis_rel_40 = np.full((n_sw1, T_ev), np.nan)
    scis_rel_60 = np.full((n_sw1, T_ev), np.nan)
    scis_rel_90 = np.full((n_sw1, T_ev), np.nan)
    scis_z250_20 = np.full((n_sw1, T_ev), np.nan)
    scis_z250_60 = np.full((n_sw1, T_ev), np.nan)

    for si, sname in enumerate(sw1_names):
        bi = SW1_TO_BKT.get(sname, -1)
        if bi < 0:
            continue
        s_cn = pd.Series(sw1_r1[si])
        s_us = pd.Series(g["bkt_r1"][bi])
        sw1_corr20[si] = s_cn.rolling(20, min_periods=15).corr(s_us).to_numpy()
        sw1_corr60[si] = s_cn.rolling(60, min_periods=40).corr(s_us).to_numpy()
        sw1_corr120[si] = s_cn.rolling(120, min_periods=60).corr(s_us).to_numpy()
        cov60 = s_cn.rolling(60, min_periods=40).cov(s_us).to_numpy()
        var60 = s_us.rolling(60, min_periods=40).var().to_numpy()
        sw1_beta60[si] = np.where(var60 > 1e-8, np.clip(cov60 / var60, -2.0, 4.0), np.nan)

        scis_raw_20[si] = g["bkt_r20"][bi] - sw1_r20[si]
        scis_raw_40[si] = g["bkt_r40"][bi] - sw1_r40[si]
        scis_raw_60[si] = g["bkt_r60"][bi] - sw1_r60[si]
        scis_raw_90[si] = g["bkt_r90"][bi] - sw1_r90[si]
        rel20 = (g["bkt_r20"][bi] - g["spy_r20"]) - (sw1_r20[si] - csi_r20)
        rel40 = (g["bkt_r40"][bi] - g["spy_r40"]) - (sw1_r40[si] - csi_r40)
        rel60 = (g["bkt_r60"][bi] - g["spy_r60"]) - (sw1_r60[si] - csi_r60)
        rel90 = (g["bkt_r90"][bi] - g["spy_r90"]) - (sw1_r90[si] - csi_r90)
        scis_rel_20[si], scis_rel_40[si], scis_rel_60[si], scis_rel_90[si] = rel20, rel40, rel60, rel90

        for rel_s, dst in [(rel20, scis_z250_20), (rel60, scis_z250_60)]:
            sr = pd.Series(rel_s)
            mu = sr.rolling(250, min_periods=60).mean().to_numpy()
            sd = sr.rolling(250, min_periods=60).std().to_numpy()
            dst[si] = np.where(sd > 1e-6, (rel_s - mu) / sd, np.nan)

    return {
        "csi_r20": csi_r20, "csi_r40": csi_r40, "csi_r60": csi_r60, "csi_r90": csi_r90,
        "sw1_r20": sw1_r20, "sw1_r40": sw1_r40, "sw1_r60": sw1_r60, "sw1_r90": sw1_r90,
        "cn_bkt_r20": cn_bkt_r20, "cn_bkt_r40": cn_bkt_r40, "cn_bkt_r60": cn_bkt_r60,
        "rank_cn_bkt_20": rank_cn_bkt_20, "rank_cn_bkt_60": rank_cn_bkt_60,
        "sw1_corr20": sw1_corr20, "sw1_corr60": sw1_corr60, "sw1_corr120": sw1_corr120,
        "sw1_beta60": sw1_beta60,
        "scis_raw_20": scis_raw_20, "scis_raw_40": scis_raw_40, "scis_raw_60": scis_raw_60, "scis_raw_90": scis_raw_90,
        "scis_rel_20": scis_rel_20, "scis_rel_40": scis_rel_40, "scis_rel_60": scis_rel_60, "scis_rel_90": scis_rel_90,
        "scis_z250_20": scis_z250_20, "scis_z250_60": scis_z250_60,
    }


def build_domain1_global(
    ctx: dict,
    collector: FactorCollector,
    out_idx: np.ndarray | None,
    t_start: int = 0,
    t_end: int | None = None,
) -> None:
    t0 = time.time()
    print("[S3-W2B-B1] Building Domain 1 (B1_Global_CrossAsset_Agnostic, 112 factors)...", flush=True)
    T_ev, N = ctx["T_ev"], ctx["N"]
    if out_idx is not None:
        req_idx = out_idx
    else:
        t1 = T_ev if t_end is None else min(T_ev, t_end)
        req_idx = np.arange(t_start, t1, dtype=np.int32)
    M = len(req_idx)

    g = _build_global_macro_ts(ctx["dates_ev"], ctx["cutoff"])
    check_mem("b1_after_us")
    cn = _compute_cn_sector_dynamics(ctx, g)
    check_mem("b1_after_cn")

    # Load required CN stock matrices ONLY on `req_idx` (low RAM!)
    ht = load_arr(ctx, "has_trade", eval_only=True, out_idx=req_idx)
    st = load_arr(ctx, "is_st", eval_only=True, out_idx=req_idx)
    dl = load_arr(ctx, "days_listed", eval_only=True, out_idx=req_idx)
    rc = load_arr(ctx, "raw_close", eval_only=True, out_idx=req_idx)
    a20 = load_arr(ctx, "amt20_yi", eval_only=True, out_idx=req_idx)
    trad = ht & (st == 0) & (dl >= 60) & np.isfinite(rc) & (rc >= 1.2) & np.isfinite(a20) & (a20 >= 2.0)
    del st, dl, rc, a20

    sw1 = load_arr(ctx, "sw1_id", eval_only=True, out_idx=req_idx)
    bkt = load_arr(ctx, "bkt_id", eval_only=True, out_idx=req_idx)
    bg_ok = bkt >= 0
    sg_ok = sw1 >= 0
    bg_safe = np.maximum(bkt, 0)
    sg_safe = np.maximum(sw1, 0)
    ri_c = req_idx[:, None]

    ac = load_arr(ctx, "adj_close", eval_only=True, out_idx=req_idx)
    ma20 = load_arr(ctx, "ma20", eval_only=True, out_idx=req_idx)
    ma60 = load_arr(ctx, "ma60", eval_only=True, out_idx=req_idx)
    ma120 = load_arr(ctx, "ma120", eval_only=True, out_idx=req_idx)
    p120 = load_arr(ctx, "pos_120d", eval_only=True, out_idx=req_idx)
    p250 = load_arr(ctx, "pos_250d", eval_only=True, out_idx=req_idx)
    dhi120 = load_arr(ctx, "dist_high_120d", eval_only=True, out_idx=req_idx)
    dhi250 = load_arr(ctx, "dist_high_250d", eval_only=True, out_idx=req_idx)
    r5 = load_arr(ctx, "ret_5d", eval_only=True, out_idx=req_idx)
    r20 = load_arr(ctx, "ret_20d", eval_only=True, out_idx=req_idx)
    r40 = load_arr(ctx, "ret_40d", eval_only=True, out_idx=req_idx)
    r60 = load_arr(ctx, "ret_60d", eval_only=True, out_idx=req_idx)
    r90 = load_arr(ctx, "ret_90d", eval_only=True, out_idx=req_idx)
    amtr = load_arr(ctx, "amt_ratio_20d", eval_only=True, out_idx=req_idx)
    vol20 = load_arr(ctx, "vol_20d", eval_only=True, out_idx=req_idx)
    vol60 = load_arr(ctx, "vol_60d", eval_only=True, out_idx=req_idx)
    ogap_T = load_arr(ctx, "open_gap_T", eval_only=True, out_idx=req_idx)

    ab_ma20 = (ac > ma20).astype(np.float32)
    ab_ma60 = (ac > ma60).astype(np.float32)
    bull_20_60 = ((ac > ma60) & (ma20 > ma60)).astype(np.float32)
    bull_3ma = ((ac > ma20) & (ma20 > ma60) & (ma60 > ma120)).astype(np.float32)
    low_120 = (1.0 - p120).astype(np.float32)
    low_250 = (1.0 - p250).astype(np.float32)
    inv_vol60 = np.clip(1.0 / np.maximum(vol60, 0.15), 0.2, 4.0).astype(np.float32)
    rk_low_vol = np.nan_to_num(1.0 - cs_rank_pct(vol60, trad), nan=0.5).astype(np.float32)
    rk_low_pos = np.nan_to_num(1.0 - cs_rank_pct(p120, trad), nan=0.5).astype(np.float32)
    rk_r60_inbkt = np.nan_to_num(within_group_rank_pct(r60, bkt, trad, unk_id=-1), nan=0.5).astype(np.float32)
    rk_dhi120_inbkt = np.nan_to_num(within_group_rank_pct(dhi120, bkt, trad, unk_id=-1), nan=0.5).astype(np.float32)
    del ac, ma20, ma60, ma120
    gc.collect()

    def _bkt_mat(arr_b_t: np.ndarray) -> np.ndarray:
        return np.where(bg_ok, arr_b_t[bg_safe, ri_c], np.nan).astype(np.float32)

    def _sw1_mat(arr_s_t: np.ndarray) -> np.ndarray:
        return np.where(sg_ok, arr_s_t[sg_safe, ri_c], np.nan).astype(np.float32)

    def _ts(arr_1d: np.ndarray) -> np.ndarray:
        return np.broadcast_to(arr_1d[req_idx][:, None].astype(np.float32), (M, N)).copy()

    def _emit(nm: str, mat: np.ndarray, desc: str = "", gr: str = "continuous", direction: int = 1) -> None:
        collector.add(
            nm, "B1_Global_CrossAsset_Agnostic",
            np.where(ht, mat, np.nan).astype(np.float32),
            desc=desc, granularity=gr, coverage_tier="FULL_10Y_2016_2026",
            coverage_start_date="2016-01-04", direction=direction,
        )

    # Pre-mapped (M, N) core arrays (compute remaining lazily per part to keep RSS < 1.2 GB)
    us_r1 = _bkt_mat(g["bkt_r1"])
    us_r5 = _bkt_mat(g["bkt_r5"])
    us_r20 = _bkt_mat(g["bkt_r20"])
    us_r40 = _bkt_mat(g["bkt_r40"])
    us_r60 = _bkt_mat(g["bkt_r60"])
    us_r90 = _bkt_mat(g["bkt_r90"])
    us_lvl = _bkt_mat(g["bkt_lvl"])
    us_ma20 = _bkt_mat(g["bkt_ma20"])
    us_ma60 = _bkt_mat(g["bkt_ma60"])
    us_hi120 = _bkt_mat(g["bkt_hi120"])
    us_hi250 = _bkt_mat(g["bkt_hi250"])

    corr20 = _sw1_mat(cn["sw1_corr20"])
    corr60 = _sw1_mat(cn["sw1_corr60"])
    corr120 = _sw1_mat(cn["sw1_corr120"])
    sc_rel20 = _sw1_mat(cn["scis_rel_20"])
    sc_rel40 = _sw1_mat(cn["scis_rel_40"])
    sc_rel60 = _sw1_mat(cn["scis_rel_60"])
    sc_rel90 = _sw1_mat(cn["scis_rel_90"])

    spy_r20_t = _ts(g["spy_r20"])
    sc_stk20 = ((us_r20 - spy_r20_t) - (r20 - _ts(cn["csi_r20"]))).astype(np.float32)
    sc_stk40 = ((us_r40 - _ts(g["spy_r40"])) - (r40 - _ts(cn["csi_r40"]))).astype(np.float32)
    sc_stk60 = ((us_r60 - _ts(g["spy_r60"])) - (r60 - _ts(cn["csi_r60"]))).astype(np.float32)
    sc_stk90 = ((us_r90 - _ts(g["spy_r90"])) - (r90 - _ts(cn["csi_r90"]))).astype(np.float32)
    gc.collect()

    # =========================================================================
    # Part 1: GLB_01 .. GLB_40 (All 40 Wave-12 Agnostic Factors, strictly <= T)
    # =========================================================================
    _emit("b1_glb_01_scis_raw_20d", _sw1_mat(cn["scis_raw_20"]), "GLB_01: US-CN SW1 20d raw scissors")
    _emit("b1_glb_02_scis_raw_60d", _sw1_mat(cn["scis_raw_60"]), "GLB_02: US-CN SW1 60d raw scissors")
    _emit("b1_glb_03_scis_rel_20d", sc_rel20, "GLB_03: US-CN SW1 excess 20d scissors")
    _emit("b1_glb_04_scis_z250", _sw1_mat(cn["scis_z250_20"]), "GLB_04: US-CN excess scissors 250d z-score")
    _emit("b1_glb_05_scis_stk_20d", sc_stk20, "GLB_05: US bucket excess minus stock 20d excess")
    _emit("b1_glb_06_scis_corr_gated", sc_rel20 * np.clip(corr60, 0.0, 1.0), "GLB_06: Scissors x positive corr60 gate")
    _emit("b1_glb_07_scis_lowpos", sc_rel20 * low_120, "GLB_07: Scissors x CN 120d low-pos")
    _emit("b1_glb_08_bkt_rank_diff20", _bkt_mat(g["rank_us_bkt_20"]) - _bkt_mat(cn["rank_cn_bkt_20"]), "GLB_08: US vs CN 7-bucket 20d rank diff")

    us_pct_hi120 = _bkt_mat(g["bkt_pct_hi120"])
    us_rel_spy = _bkt_mat(g["bkt_rel_spy"])
    us_rel_hi60 = _bkt_mat(g["bkt_rel_spy_hi60"])
    us_pct_ab20 = _bkt_mat(g["bkt_pct_ab_ma20_spy"])
    us_pct_bel20 = _bkt_mat(g["bkt_pct_below_ma20"])
    us_pct_bel20_l20 = np.where(bg_ok, g["bkt_pct_below_ma20"][bg_safe, np.maximum(ri_c - 20, 0)], np.nan).astype(np.float32)

    _emit("b1_glb_09_anti_us_hi120_iso", -(us_lvl / np.maximum(us_hi120, 1e-8) - 1.0), "GLB_09: Anti isolated US 120d peak chase")
    _emit("b1_glb_10_anti_us_breadth_hi120", -us_pct_hi120, "GLB_10: Anti US bucket 120d breakout crowding")
    _emit("b1_glb_11_us_hi120_x_cn_lowpos", (us_lvl / np.maximum(us_hi120, 1e-8)) * low_120, "GLB_11: US 120d high strength x CN low-pos relay")
    _emit("b1_glb_12_us_hi120_x_lowpos_vol", (us_lvl / np.maximum(us_hi120, 1e-8)) * low_120 * np.log1p(np.clip(amtr, 0.0, 5.0)), "GLB_12: US 120d high x CN low-pos volume ignition")
    _emit("b1_glb_13_anti_us_ma_stretch", -(us_ma20 / np.maximum(us_ma60, 1e-8) - 1.0), "GLB_13: Anti US MA20/MA60 overextension")
    _emit("b1_glb_14_anti_us_rel_spy_hi60", -(us_rel_spy / np.maximum(us_rel_hi60, 1e-8) - 1.0), "GLB_14: Anti US/SPY 60d peak overheat")
    _emit("b1_glb_15_anti_us_ab20_breadth", -us_pct_ab20, "GLB_15: Anti US >MA20 & >SPY crowding breadth")
    _emit("b1_glb_16_us_r60_x_low_ab20", np.clip(us_r60, -0.2, 0.4) * low_120 * ab_ma20, "GLB_16: US 60d trend x CN low-pos >MA20")

    _emit("b1_glb_17_us_dip20_after_rally", (_bkt_mat(g["bkt_r60_lag5"]) >= 0.12).astype(np.float32) * np.maximum(0.0, 1.0 - us_lvl / np.maximum(_bkt_mat(g["bkt_hi20"]), 1e-8)), "GLB_17: US strong trend short 20d dip pullback")
    _emit("b1_glb_18_us_below_ma20_rebound", np.maximum(0.0, us_ma20 / np.maximum(us_lvl, 1e-8) - 1.0), "GLB_18: US short-term <MA20 mean-reversion")
    _emit("b1_glb_19_anti_us_ma60_struct_brk", -((us_ma20 < us_ma60).astype(np.float32) * np.maximum(0.0, us_ma60 / np.maximum(us_lvl, 1e-8) - 1.0)), "GLB_19: Shield against US MA20<MA60 structural break")
    _emit("b1_glb_20_cmd_dip20_after_rally", _bkt_mat(g["bkt_cmd_dd20_after_rally"]), "GLB_20: Commodity 60d rally short pullback")
    _emit("b1_glb_21_us_vol_flush_down5", np.clip(_bkt_mat(g["bkt_vol_ratio5"]), 0.0, 4.0) * np.maximum(0.0, -us_r5), "GLB_21: US high-vol short flush rebound")
    _emit("b1_glb_22_anti_us_brk_x_cn_hi", -((us_lvl < us_ma60).astype(np.float32) * np.maximum(0.0, us_ma60 / np.maximum(us_lvl, 1e-8) - 1.0) * np.maximum(0.0, p120 - 0.60)), "GLB_22: Shield against US <MA60 x CN high-pos double top")
    _emit("b1_glb_23_cu_au_weak20", _ts(np.maximum(0.0, -g["cu_au_r20"])), "GLB_23: Cu/Au 20d weakness rotation")
    _emit("b1_glb_24_us_breadth_collapse_chg", us_pct_bel20 - us_pct_bel20_l20, "GLB_24: US <MA20 breadth collapse change")
    del us_pct_bel20, us_pct_bel20_l20

    _emit("b1_glb_25_dfii10_chg20", _ts(g["dfii10_chg20"]), "GLB_25: TIPS 10Y real rate 20d change")
    _emit("b1_glb_26_dxy_r20", _ts(g["dxy_r20"]), "GLB_26: DXY 20d momentum")
    _emit("b1_glb_27_dexchus_pct20", _ts(g["dexchus_pct20"]), "GLB_27: USDCNH lagged 20d change")
    _emit("b1_glb_28_anti_vix_spike", -_ts(g["vix_pct120"] * np.maximum(0.0, g["vix_chg5"])), "GLB_28: Anti VIX 120d-rank x 5d spike")
    _emit("b1_glb_29_baa10y_chg20", _ts(g["baa10y_chg20"]), "GLB_29: US BAA10Y credit spread 20d chg")
    _emit("b1_glb_30_t10y2y_chg20", _ts(g["t10y2y_chg20"]), "GLB_30: US 10Y-2Y curve 20d steepening")
    _emit("b1_glb_31_anti_kweb_fxi_r20", -_ts(g["kf_r20"]), "GLB_31: Anti KWEB/FXI 20d overheat")
    _emit("b1_glb_32_cl_r20_abs", _ts(g["cl_r20_abs"]), "GLB_32: Crude oil 20d abs volatility")

    _emit("b1_glb_33_corr60_us_cn", corr60, "GLB_33: US-CN SW1 60d rolling correlation")
    _emit("b1_glb_34_beta60_us_cn", _sw1_mat(cn["sw1_beta60"]), "GLB_34: CN SW1 60d beta to US bucket")
    _emit("b1_glb_35_corr_rebound_20v120", corr20 - corr120, "GLB_35: Mapping correlation 20d vs 120d recovery")
    _emit("b1_glb_36_anti_us_spike_cn_gap_T", -(np.maximum(0.0, us_r1) * np.maximum(0.0, ogap_T)), "GLB_36: Anti US spike x CN T-open gap chase (strict <=T)")
    _emit("b1_glb_37_anti_decoupled_scis", -(np.maximum(0.0, sc_rel20) * np.maximum(0.0, 0.15 - corr60)), "GLB_37: Anti decoupled low-corr extreme scissors trap")
    _emit("b1_glb_38_fx_stress_x_kf_drop", _ts(np.maximum(0.0, g["dexchus_pct20"]) * np.maximum(0.0, -g["kf_r20"])), "GLB_38: FX depreciation x offshore CN selloff rebound")
    _emit("b1_glb_39_anti_cn_hi_chase_us5", -(np.maximum(0.0, p120 - 0.75) * np.maximum(0.0, us_r5)), "GLB_39: Anti CN high-pos chasing US 5d surge")
    _emit("b1_glb_40_agnostic_master", (0.35 * sc_stk20 + 0.25 * sc_rel20 * np.clip(corr60, 0.0, 1.0) * low_120 + 0.25 * (us_lvl / np.maximum(us_hi120, 1e-8)) * low_120 - 0.15 * np.maximum(0.0, p120 - 0.75) * np.maximum(0.0, us_r5)).astype(np.float32), "GLB_40: Sector-agnostic cross-asset master score")

    # =========================================================================
    # Part 2: S3 Medium/Long-Horizon Scissors & Corr-Gated Relays (24 factors)
    # =========================================================================
    _emit("b1_glb_41_scis_raw_40d", _sw1_mat(cn["scis_raw_40"]), "US-CN SW1 40d raw scissors")
    _emit("b1_glb_42_scis_raw_90d", _sw1_mat(cn["scis_raw_90"]), "US-CN SW1 90d raw scissors")
    _emit("b1_glb_43_scis_rel_40d", sc_rel40, "US-CN SW1 excess 40d scissors")
    _emit("b1_glb_44_scis_rel_60d", sc_rel60, "US-CN SW1 excess 60d scissors")
    _emit("b1_glb_45_scis_rel_90d", sc_rel90, "US-CN SW1 excess 90d scissors")
    _emit("b1_glb_46_scis_z250_60d", _sw1_mat(cn["scis_z250_60"]), "US-CN excess 60d scissors 250d z-score")
    _emit("b1_glb_47_scis_stk_40d", sc_stk40, "US bucket excess minus stock 40d excess")
    _emit("b1_glb_48_scis_stk_60d", sc_stk60, "US bucket excess minus stock 60d excess")
    _emit("b1_glb_49_scis_stk_90d", sc_stk90, "US bucket excess minus stock 90d excess")
    _emit("b1_glb_50_scis_rel40_corr_gate", sc_rel40 * np.clip(corr60, 0.0, 1.0), "40d excess scissors x corr60 gate")
    _emit("b1_glb_51_scis_rel60_corr_gate", sc_rel60 * np.clip(corr60, 0.0, 1.0), "60d excess scissors x corr60 gate")
    _emit("b1_glb_52_scis_rel60_corr120_gate", sc_rel60 * np.clip(corr120, 0.0, 1.0), "60d excess scissors x corr120 gate")
    _emit("b1_glb_53_scis_sweet_5_20_corr", (1.0 - np.abs(np.clip(sc_rel20, -0.1, 0.4) - 0.125) / 0.125).clip(0.0, 1.0) * (corr60 >= 0.15).astype(np.float32) * low_120, "Sweet-spot 5-20% 20d scissors x corr>=0.15 x lowpos")
    _emit("b1_glb_54_scis60_sweet_5_25_corr", (1.0 - np.abs(np.clip(sc_rel60, -0.1, 0.5) - 0.15) / 0.15).clip(0.0, 1.0) * (corr60 >= 0.15).astype(np.float32) * low_250, "Sweet-spot 5-25% 60d scissors x corr>=0.15 x lowpos250")
    _emit("b1_glb_55_scis_stk60_lowpos250", sc_stk60 * low_250, "Stock 60d scissors x 250d low-pos")
    _emit("b1_glb_56_scis_stk60_trend_ma", sc_stk60 * bull_20_60, "Stock 60d scissors x CN MA20>MA60 trend")
    _emit("b1_glb_57_scis_stk40_lowvol", sc_stk40 * rk_low_vol, "Stock 40d scissors x low volatility")
    _emit("b1_glb_58_scis_stk60_lowvol", sc_stk60 * rk_low_vol, "Stock 60d scissors x low volatility")
    _emit("b1_glb_59_scis_rel20_midpos_trend", sc_rel20 * np.clip(corr60, 0.0, 1.0) * bull_20_60 * (1.0 - np.maximum(0.0, p120 - 0.70)), "Coupled 20d scissors x CN trend non-crowded")
    _emit("b1_glb_60_scis_rel60_midpos_trend", sc_rel60 * np.clip(corr60, 0.0, 1.0) * bull_20_60 * (1.0 - np.maximum(0.0, p250 - 0.75)), "Coupled 60d scissors x CN trend non-crowded250")
    rk_bdiff60 = _bkt_mat(g["rank_us_bkt_60"]) - _bkt_mat(cn["rank_cn_bkt_60"])
    _emit("b1_glb_61_bkt_rank_diff60", rk_bdiff60, "US vs CN 7-bucket 60d rank diff")
    _emit("b1_glb_62_bkt_rank60_x_lowpos", rk_bdiff60 * rk_low_pos, "US-CN 60d bucket rank diff x stock low-pos")
    _emit("b1_glb_63_corr60_x_scis_stk60", np.clip(corr60, 0.0, 1.0) * sc_stk60, "Corr60-weighted stock 60d scissors")
    _emit("b1_glb_64_scis_accel_20_60", sc_rel20 - sc_rel60 * 0.5, "Cross-asset scissors acceleration 20d vs 60d")
    del rk_bdiff60, sc_rel40, sc_rel90, corr20, corr120, sc_stk20, sc_stk40, sc_stk90

    # =========================================================================
    # Part 3: US 120d/250d Breakout Relay x CN Trend/Breakout (16 factors)
    # =========================================================================
    us_brk120_rat = (us_lvl / np.maximum(us_hi120, 1e-8)).astype(np.float32)
    us_brk250_rat = (us_lvl / np.maximum(us_hi250, 1e-8)).astype(np.float32)
    us_trend_ok = ((us_ma20 > us_ma60) & (us_r20 > spy_r20_t)).astype(np.float32)
    us_vol20 = _bkt_mat(g["bkt_vol20"])

    _emit("b1_glb_65_us250_x_cn_low250", us_brk250_rat * low_250, "US 250d high ratio x CN 250d low-pos")
    _emit("b1_glb_66_us250_x_cn_trend_low", us_brk250_rat * low_250 * bull_20_60, "US 250d high x CN low250 & >MA60 trend")
    _emit("b1_glb_67_us120_x_cn_mid30_70", us_brk120_rat * ((p120 >= 0.25) & (p120 <= 0.70)).astype(np.float32) * bull_20_60, "US 120d high x CN mid-pos trend leader")
    _emit("b1_glb_68_us120_x_inbkt_laggard", us_brk120_rat * (1.0 - rk_r60_inbkt) * bull_20_60, "US 120d high x CN intra-bucket 60d laggard in uptrend")
    _emit("b1_glb_69_us_trend_x_cn_dhi120", us_trend_ok * np.clip(1.0 + dhi120, 0.3, 1.0) * low_250, "US trend gate x CN 120d breakout proximity x low250")
    _emit("b1_glb_70_us_trend_x_cn_bull3ma", us_trend_ok * bull_3ma * rk_low_vol, "US trend gate x CN 20>60>120 low-vol leader")
    _emit("b1_glb_71_us_hi120_x_corr_lowpos", us_brk120_rat * np.clip(corr60, 0.0, 1.0) * low_120, "US 120d high x corr60 x CN low-pos")
    _emit("b1_glb_72_us_hi120_x_lowvol", us_brk120_rat * rk_low_vol, "US 120d high x CN low-vol")
    _emit("b1_glb_73_us_breadth_x_lowpos", us_pct_hi120 * low_120 * np.clip(corr60, 0.0, 1.0), "US ETF breakout breadth x CN low-pos x corr60")
    _emit("b1_glb_74_us_ab20_x_cn_lowpos", us_pct_ab20 * low_120, "US >MA20 & >SPY breadth x CN low-pos")
    _emit("b1_glb_75_us_rel_spy_x_cn_low", (us_rel_spy / np.maximum(us_rel_hi60, 1e-8)) * low_250, "US/SPY 60d strength x CN 250d low-pos")
    _emit("b1_glb_76_us_r40_x_cn_low250", np.clip(us_r40, -0.25, 0.45) * low_250 * ab_ma60, "US 40d momentum x CN low250 & >MA60")
    _emit("b1_glb_77_us_r90_x_cn_low250", np.clip(us_r90, -0.30, 0.60) * low_250 * ab_ma60, "US 90d momentum x CN low250 & >MA60")
    _emit("b1_glb_78_us_sharpe20_x_lowpos", (us_r20 / np.maximum(us_vol20, 0.08)) * low_120, "US bucket 20d risk-adj momentum x CN low-pos")
    _emit("b1_glb_79_us_sharpe60_x_lowpos", (us_r60 / np.maximum(us_vol20, 0.08)) * low_250, "US bucket 60d risk-adj momentum x CN low250")
    _emit("b1_glb_80_us_ma20_60_x_inbkt_brk", np.clip(us_ma20 / np.maximum(us_ma60, 1e-8) - 1.0, -0.2, 0.3) * rk_dhi120_inbkt * low_250, "US MA spread x intra-bucket breakout x low250")
    del us_pct_hi120, us_pct_ab20, us_rel_spy, us_rel_hi60, us_vol20, us_brk120_rat, us_trend_ok

    # =========================================================================
    # Part 4: Commodity Momentum & Structural Peak-Reversal Guards (14 factors)
    # =========================================================================
    cmd_r20 = _bkt_mat(g["bkt_cmd_r20"])
    cmd_r60 = _bkt_mat(g["bkt_cmd_r60"])
    cmd_brk60 = _bkt_mat(g["bkt_cmd_struct_brk"])
    sw1_r60 = _sw1_mat(cn["sw1_r60"])
    del cn
    gc.collect()
    _emit("b1_glb_81_cmd_r20_x_lowpos", cmd_r20 * low_120, "Bucket commodity 20d mom x CN low-pos")
    _emit("b1_glb_82_cmd_r60_x_lowpos", cmd_r60 * low_250, "Bucket commodity 60d mom x CN low250")
    _emit("b1_glb_83_anti_cmd_struct_brk", -cmd_brk60, "Shield against bucket commodity MA20<MA60 break")
    _emit("b1_glb_84_anti_cmd_brk_x_cn_hi", -(cmd_brk60 * np.maximum(0.0, p120 - 0.50)), "Shield: commodity structural break x CN high-pos")
    _emit("b1_glb_85_cmd_r60_x_trend", cmd_r60 * bull_20_60 * (cmd_brk60 == 0).astype(np.float32), "Commodity 60d uptrend (no MA60 break) x CN trend")
    _emit("b1_glb_86_cu_au_r60_x_lowvol", _ts(g["cu_au_r60"]) * rk_low_vol, "Cu/Au 60d reflation x CN low-vol")
    _emit("b1_glb_87_cu_au_weak20_x_lowvol", _ts(np.maximum(0.0, -g["cu_au_r20"])) * rk_low_vol, "Cu/Au 20d defensive x CN low-vol")
    _emit("b1_glb_88_au_si_r20_x_lowpos", _ts(g["au_si_r20"]) * rk_low_pos, "Au/Ag risk-off ratio 20d x CN low-pos")
    _emit("b1_glb_89_gc_r60_x_trend", _ts(g["gc_r60"]) * bull_20_60, "Gold 60d mom x CN trend")
    _emit("b1_glb_90_hg_r60_x_lowpos", _ts(g["hg_r60"]) * rk_low_pos, "Copper 60d mom x CN low-pos")
    _emit("b1_glb_91_anti_cl_spike_x_hi", -(_ts(np.maximum(0.0, g["cl_r20"])) * np.maximum(0.0, p120 - 0.60)), "Shield: oil 20d spike x CN high-pos")
    _emit("b1_glb_92_cl_r60_abs_x_lowvol", _ts(np.abs(g["cl_r60"])) * rk_low_vol, "Oil 60d vol shock x CN low-vol quality")
    _emit("b1_glb_93_ng_r20_x_bkt", _ts(g["ng_r20"]) * low_120, "NatGas 20d mom x CN low-pos")
    _emit("b1_glb_94_cmd_scis_60d", (cmd_r60 - sw1_r60) * (cmd_brk60 == 0).astype(np.float32), "Commodity 60d minus CN SW1 60d scissors (guarded)")

    # =========================================================================
    # Part 5: FRED Macro, FX & Volatility Conditionals x 7 Buckets (18 factors)
    # =========================================================================
    _emit("b1_glb_95_dfii10_chg60_x_lowvol", _ts(g["dfii10_chg60"]) * rk_low_vol, "TIPS 10Y 60d chg x CN low-vol")
    _emit("b1_glb_96_dgs10_chg60_x_lowpos", _ts(g["dgs10_chg60"]) * rk_low_pos, "US 10Y nominal yield 60d chg x CN low-pos")
    _emit("b1_glb_97_t10y2y_chg60_x_trend", _ts(g["t10y2y_chg60"]) * bull_20_60, "US 10Y-2Y 60d steepening x CN trend")
    _emit("b1_glb_98_t10yie_chg60_x_bkt_mom", _ts(g["t10yie_chg60"]) * rk_r60_inbkt, "US 10Y breakeven 60d chg x intra-bucket leader")
    _emit("b1_glb_99_baa10y_chg60_x_lowvol", _ts(g["baa10y_chg60"]) * rk_low_vol, "US BAA10Y 60d chg x CN low-vol")
    _emit("b1_glb_100_nfci_x_lowpos", _ts(g["nfci_v"]) * rk_low_pos, "Chicago NFCI financial conditions x CN low-pos")
    _emit("b1_glb_101_nfci_chg20_x_lowvol", _ts(g["nfci_chg20"]) * rk_low_vol, "Chicago NFCI 20d chg x CN low-vol")
    _emit("b1_glb_102_dxy_r60_x_lowvol", _ts(g["dxy_r60"]) * rk_low_vol, "DXY 60d strength x CN low-vol shield")
    _emit("b1_glb_103_dtwex_r20_x_lowpos", _ts(g["dtwex_pct20"]) * rk_low_pos, "Broad USD index 20d chg x CN low-pos")
    _emit("b1_glb_104_dexchus_chg60_x_lowvol", _ts(g["dexchus_chg60"]) * rk_low_vol, "USDCNH 60d chg x CN low-vol shield")
    _emit("b1_glb_105_kf_r60_anti_x_lowpos", -_ts(g["kf_r60"]) * low_120, "Anti KWEB/FXI 60d rally x CN low-pos")
    _emit("b1_glb_106_qqq_spy_x_scis20", _ts(g["qqq_spy_r20"]) * sc_rel20 * np.clip(corr60, 0.0, 1.0), "US growth/broad spread x coupled scissors")
    _emit("b1_glb_107_iwm_spy_x_lowpos", _ts(g["iwm_spy_r20"]) * rk_low_pos, "US small-cap risk-on breadth x CN low-pos")
    _emit("b1_glb_108_vix_chg20_x_lowvol", _ts(g["vix_chg20"]) * rk_low_vol, "VIX 20d change x CN low-vol flight to safety")
    _emit("b1_glb_109_vix_sweet_x_trend", (1.0 - np.abs(_ts(g["vix_pct120"]) - 0.50) * 2.0) * bull_20_60, "VIX mid-regime sweet spot x CN trend")
    _emit("b1_glb_110_anti_us1d_gap3_trap", -((us_r1 >= 0.015) & (ogap_T >= 0.025)).astype(np.float32), "Binary shield: US>=1.5% + CN T-open>=2.5% gap trap", gr="binary")
    _emit("b1_glb_111_anti_cn_vol_chase_us", -(np.clip(vol20, 0.1, 1.2) * np.maximum(0.0, p120 - 0.65) * np.maximum(0.0, us_r20)), "Anti high-vol CN chasing US 20d rally")
    _emit("b1_glb_112_s3_global_60d_combo", (0.30 * sc_stk60 + 0.25 * sc_rel60 * np.clip(corr60, 0.0, 1.0) * low_250 + 0.25 * us_brk250_rat * low_250 * bull_20_60 - 0.20 * cmd_brk60).astype(np.float32), "S3 60d global cross-asset trend-relay composite")

    del ht, trad, sw1, bkt, p120, p250, dhi120, dhi250, r5, r20, r40, r60, r90, amtr, vol20, vol60, ogap_T
    gc.collect()
    check_mem("b1_global_done")
    print(f"[S3-W2B-B1] Done 112 factors in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--raw-dir", default=str(RAW_CACHE_FULL))
    ap.add_argument("--eval-npz", default=str(S3_W2B_DIR / "s3_w2b_eval_base.npz"))
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--t-start", type=int, default=0)
    ap.add_argument("--t-end", type=int, default=-1)
    ap.add_argument("--manifest-out", default=str(S3_W2B_DIR / "_manifest_B1.json"))
    args = ap.parse_args()

    ctx = load_raw_ctx(Path(args.raw_dir))
    out_idx = np.load(args.eval_npz)["eval_ev_indices"] if args.mode == "slice" else None
    keep_names = set(json.loads(Path(args.keep_json).read_text())) if args.keep_json else None
    t_end = None if args.t_end < 0 else args.t_end

    collector = FactorCollector(
        mode=args.mode, out_dir=Path(args.out_dir),
        eval_ev_indices=out_idx, keep_names=keep_names,
        i21_ev=ctx["i21_ev"], t_start=args.t_start,
    )
    build_domain1_global(ctx, collector, out_idx, t_start=args.t_start, t_end=t_end)
    if args.mode == "slice":
        Path(args.manifest_out).write_text(json.dumps(collector.registry, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

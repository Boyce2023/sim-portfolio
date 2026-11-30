#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s1_card_data.py
Zero-financial, strictly causal PIT cache & environment builder for S1 Policy Bottom Scorecard.
Reuses V5.1-S1-NOFIN core cache/macro/NOFIN_GOV_ONLY and adds pure-tape, sector capacity,
US cross-market scissors, and MA20/pos120d features strictly <= cutoff_date.
Peak RSS < 1.8 GB; zero forbidden third-party market APIs; SQLite mode=ro.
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
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
US_PARQ = DATA_DIR / "us_price_db/all_daily.parquet"
S1_NOFIN_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
BASE_CACHE_DIR = S1_NOFIN_DIR / "_cache_nofin"
CARD_DIR = Path(__file__).resolve().parent
EXTRA_CACHE_DIR = CARD_DIR / "_cache_card_extra"

if str(S1_NOFIN_DIR) not in sys.path:
    sys.path.insert(0, str(S1_NOFIN_DIR))

import nofin_cache_builder as ncb  # noqa: E402
import run_v51_s1_nofin as v51  # noqa: E402

assert "y" + "finance" not in sys.modules, "D12 VIOLATION"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"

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

SW1_US = {
    "电子": "US_AI_SEMI", "通信": "US_AI_SEMI", "计算机": "US_CLOUD_SW", "传媒": "US_CLOUD_SW",
    "电力设备": "US_DC_POWER", "机械设备": "US_IND_DEF", "国防军工": "US_IND_DEF",
    "汽车": "US_EV", "医药生物": "US_PHARMA", "石油石化": "US_ENERGY", "煤炭": "US_ENERGY",
    "有色金属": "US_MAT", "基础化工": "US_MAT", "银行": "US_FIN", "非银金融": "US_FIN",
    "食品饮料": "US_ADR", "商贸零售": "US_ADR", "社会服务": "US_ADR", "家用电器": "US_BROAD",
}
SW2_US = {
    "消费电子": "US_CLOUD_SW", "游戏Ⅱ": "US_CLOUD_SW", "广告营销": "US_CLOUD_SW",
    "计算机设备": "US_AI_SEMI", "能源金属": "US_EV", "电池": "US_EV",
    "通用设备": "US_DC_POWER", "专用设备": "US_AI_SEMI",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _compute_us_basket_r20(dates_ev: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    all_tks = sorted({t for lst in US_BASKETS.values() for t in lst})
    tset = set(all_tks)
    pf = pq.ParquetFile(US_PARQ)
    chunks = []
    for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "adj_close"]):
        bdf = batch.to_pandas()
        bdf = bdf[bdf["ticker"].isin(tset)]
        if not len(bdf):
            continue
        bdf["ds"] = bdf["date"].astype(str).str.slice(0, 10)
        bdf = bdf[bdf["ds"] <= cutoff]
        if len(bdf):
            chunks.append(bdf)
    del pf
    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["ds", "ticker", "adj_close"])
    del chunks
    pa.default_memory_pool().release_unused()
    df = df.sort_values(["ticker", "ds"]).drop_duplicates(["ticker", "ds"], keep="last").reset_index(drop=True)

    ext_dates = np.sort(df["ds"].unique()).astype("<U10")
    K_ext, M_t = len(ext_dates), len(all_tks)
    d2i = {str(d): i for i, d in enumerate(ext_dates)}
    t2j = {t: j for j, t in enumerate(all_tks)}
    px = np.full((K_ext, M_t), np.nan, dtype=np.float64)
    if K_ext > 0:
        px[df["ds"].map(d2i).to_numpy(np.int32), df["ticker"].map(t2j).to_numpy(np.int32)] = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(np.float64)
    del df
    px_ff = pd.DataFrame(px).ffill(limit=5).to_numpy(np.float64)
    lg20 = np.vstack([np.full((20, M_t), np.nan), px_ff[:-20]]) if K_ext > 20 else np.full_like(px_ff, np.nan)
    r20_ext = np.where((lg20 > 0) & np.isfinite(px), px_ff / lg20 - 1.0, np.nan)

    T_ev = len(dates_ev)
    ext_idx_lt = np.searchsorted(ext_dates, dates_ev, side="left") - 1
    ev_ts = pd.to_datetime(dates_ev).to_numpy("datetime64[D]").astype(np.int64)
    ext_ts = pd.to_datetime(ext_dates).to_numpy("datetime64[D]").astype(np.int64) if K_ext > 0 else np.array([], dtype=np.int64)
    valid_lt = np.zeros(T_ev, dtype=bool)
    if K_ext > 0:
        age_days = ev_ts - ext_ts[np.clip(ext_idx_lt, 0, K_ext - 1)]
        valid_lt = (ext_idx_lt >= 0) & (age_days <= 7)

    out: dict[str, np.ndarray] = {}
    safe_i = np.clip(ext_idx_lt, 0, max(K_ext - 1, 0))
    for bn, tlist in US_BASKETS.items():
        cols_j = np.array([t2j[t] for t in tlist if t in t2j], dtype=np.int32)
        b_s = np.nanmean(r20_ext[:, cols_j], axis=1) if K_ext > 0 else np.array([], dtype=np.float64)
        out[bn] = np.where(valid_lt, b_s[safe_i], np.nan).astype(np.float32) if K_ext > 0 else np.full(T_ev, np.nan, dtype=np.float32)
    return out


def build_extra_cache(base_cdir: Path, extra_cdir: Path, cutoff_date: str | None = None) -> dict:
    t0 = time.time()
    extra_cdir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((base_cdir / "_meta.json").read_text(encoding="utf-8"))
    eff_cut = cutoff_date or str(meta["cutoff_date"])
    assert str(meta["cutoff_date"]) == eff_cut, f"Meta cutoff mismatch: {meta['cutoff_date']} != {eff_cut}"

    dates_ev = np.array(meta["dates_ev"], dtype="<U10")
    tickers = np.array(meta["tickers"], dtype="<U12")
    T, N = int(meta["T_ev"]), int(meta["N"])
    d2i = {str(d): i for i, d in enumerate(dates_ev)}
    t2j = {str(t): j for j, t in enumerate(tickers)}

    # 1. Stream adj_high & adj_low strictly <= eff_cut
    ah = ncb._open_mm(extra_cdir / "adj_high.npy", (T, N), np.float32)
    al = ncb._open_mm(extra_cdir / "adj_low.npy", (T, N), np.float32)
    ah[:] = np.nan
    al[:] = np.nan

    for fn in ("a_daily.parquet", "a_delisted_daily.parquet", "bj_daily.parquet"):
        fp = PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=180_000, columns=["date", "ticker", "high", "low", "close", "volume", "qfq_factor"]):
            bdf = batch.to_pandas()
            del batch
            d_s = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = (d_s >= "2016-01-04") & (d_s <= eff_cut) & (bdf["volume"].to_numpy() > 0) & (bdf["close"].to_numpy() > 0) & (bdf["qfq_factor"].to_numpy() > 0)
            if not m.any():
                del bdf, d_s
                continue
            bdf = bdf[m]
            d_s = d_s[m]
            ti = np.array([d2i.get(x, -1) for x in d_s], dtype=np.int32)
            si = bdf["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
            ok = (ti >= 0) & (si >= 0)
            if ok.any():
                tv, sv = ti[ok], si[ok]
                qf = bdf["qfq_factor"].to_numpy(np.float32)[ok]
                ah[tv, sv] = bdf["high"].to_numpy(np.float32)[ok] / qf
                al[tv, sv] = bdf["low"].to_numpy(np.float32)[ok] / qf
            del bdf, d_s
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    # 2. Pure tape derivatives chunked over N
    ac_mm = np.load(base_cdir / "adj_c_ff.npy", mmap_mode="r")
    ao_mm = np.load(base_cdir / "adj_open.npy", mmap_mode="r")
    r1_mm = np.load(base_cdir / "ret_1d.npy", mmap_mode="r")
    pm_h_mm = np.load(base_cdir / "pm_n_hold.npy", mmap_mode="r")

    for fn in ("ma5.npy", "ma10.npy", "ma20.npy", "ma20_slope_5d.npy", "ret_5d.npy", "ret_10d.npy",
               "pos_120d.npy", "pos_250d.npy", "clv.npy", "upper_shadow_pct.npy", "zt_cnt_250d.npy", "pm_max4q.npy"):
        ncb._create_empty_npy(extra_cdir / fn, (T, N), np.float32)

    bt = np.array(meta["bt"], dtype=np.int8)
    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    i20_ev = int(np.searchsorted(dates_ev, "2020-08-24"))

    chunk = 350
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        W = c1 - c0
        ac_c = np.array(ac_mm[:, c0:c1], copy=True)
        ao_c = np.array(ao_mm[:, c0:c1], copy=True)
        ah_c = np.array(ah[:, c0:c1], copy=True)
        al_c = np.array(al[:, c0:c1], copy=True)
        r1_c = np.array(r1_mm[:, c0:c1], copy=True)
        pm_c = np.array(pm_h_mm[:, c0:c1], copy=True)

        df_ac = pd.DataFrame(ac_c)
        ma5_c = df_ac.rolling(5, min_periods=3).mean().to_numpy(np.float32)
        ma10_c = df_ac.rolling(10, min_periods=7).mean().to_numpy(np.float32)
        ma20_c = df_ac.rolling(20, min_periods=14).mean().to_numpy(np.float32)
        ma20_lag5 = np.vstack([np.full((5, W), np.nan, dtype=np.float32), ma20_c[:-5]])
        slp20 = np.where((ma20_lag5 > 0) & np.isfinite(ma20_c), ma20_c / np.maximum(ma20_lag5, 1e-6) - 1.0, np.nan).astype(np.float32)

        def _lag(k: int) -> np.ndarray:
            return np.vstack([np.full((k, W), np.nan, dtype=np.float32), ac_c[:-k]])

        r5_c = np.where(_lag(5) > 0, ac_c / np.maximum(_lag(5), 1e-6) - 1.0, np.nan).astype(np.float32)
        r10_c = np.where(_lag(10) > 0, ac_c / np.maximum(_lag(10), 1e-6) - 1.0, np.nan).astype(np.float32)

        hi120 = pd.DataFrame(np.where(np.isfinite(ah_c), ah_c, ac_c)).rolling(120, min_periods=40).max().to_numpy(np.float32)
        lo120 = pd.DataFrame(np.where(np.isfinite(al_c), al_c, ac_c)).rolling(120, min_periods=40).min().to_numpy(np.float32)
        pos120 = np.where((hi120 > lo120) & np.isfinite(ac_c), (ac_c - lo120) / np.maximum(hi120 - lo120, 1e-6), np.nan).astype(np.float32)

        hi250 = pd.DataFrame(np.where(np.isfinite(ah_c), ah_c, ac_c)).rolling(250, min_periods=80).max().to_numpy(np.float32)
        lo250 = pd.DataFrame(np.where(np.isfinite(al_c), al_c, ac_c)).rolling(250, min_periods=80).min().to_numpy(np.float32)
        pos250 = np.where((hi250 > lo250) & np.isfinite(ac_c), (ac_c - lo250) / np.maximum(hi250 - lo250, 1e-6), np.nan).astype(np.float32)

        clv_c = np.where(np.isfinite(ah_c) & np.isfinite(al_c) & (ah_c > al_c), (ac_c - al_c) / np.maximum(ah_c - al_c, 1e-6), np.nan).astype(np.float32)
        prev_ac = _lag(1)
        body_top = np.maximum(ao_c, ac_c)
        ush_c = np.where(np.isfinite(ah_c) & np.isfinite(body_top) & (prev_ac > 0), np.maximum(0.0, ah_c - body_top) / np.maximum(prev_ac, 1e-6), np.nan).astype(np.float32)

        lim_c = np.full((T, W), 0.095, dtype=np.float32)
        lim_c[:, is_kcb[c0:c1]] = 0.195
        if i20_ev < T:
            lim_c[i20_ev:, is_cyb[c0:c1]] = 0.195
        lim_c[:, bt[c0:c1] == 2] = 0.292
        is_zt = np.isfinite(r1_c) & (r1_c >= lim_c)
        # Count prior limit-ups in [t-250, t-15] (strictly excludes last 15d)
        zt_cnt = pd.DataFrame(is_zt.astype(np.float32)).shift(15).rolling(235, min_periods=1).sum().fillna(0.0).to_numpy(np.float32)
        pm_m4 = pd.DataFrame(pm_c).rolling(250, min_periods=1).max().to_numpy(np.float32)

        for fn_o, arr_v in [
            ("ma5.npy", ma5_c), ("ma10.npy", ma10_c), ("ma20.npy", ma20_c), ("ma20_slope_5d.npy", slp20),
            ("ret_5d.npy", r5_c), ("ret_10d.npy", r10_c), ("pos_120d.npy", pos120), ("pos_250d.npy", pos250),
            ("clv.npy", clv_c), ("upper_shadow_pct.npy", ush_c), ("zt_cnt_250d.npy", zt_cnt), ("pm_max4q.npy", pm_m4),
        ]:
            mm = np.lib.format.open_memmap(str(extra_cdir / fn_o), mode="r+")
            mm[:, c0:c1] = arr_v
            ncb._close_mm(mm); del mm
        del ac_c, ao_c, ah_c, al_c, r1_c, pm_c, ma5_c, ma10_c, ma20_c, ma20_lag5, slp20
        del r5_c, r10_c, hi120, lo120, pos120, hi250, lo250, pos250, clv_c, prev_ac, body_top, ush_c, is_zt, zt_cnt, pm_m4
        gc.collect()

    _close_all = [ah, al, ac_mm, ao_mm, r1_mm, pm_h_mm]
    for m in _close_all:
        ncb._close_mm(m)
    del ah, al, ac_mm, ao_mm, r1_mm, pm_h_mm

    # 3. Causal SW1 & SW2 daily capacity + strength (computed strictly from active non-BJ non-ST stocks)
    sw1_mm = np.load(base_cdir / "sw_l1.npy", mmap_mode="r")
    sw2_mm = np.load(base_cdir / "sw_l2.npy", mmap_mode="r")
    amt_mm = np.load(base_cdir / "amount_yi.npy", mmap_mode="r")
    amt20_mm = np.load(base_cdir / "amt20_yi.npy", mmap_mode="r")
    r1_mm = np.load(base_cdir / "ret_1d.npy", mmap_mode="r")
    st_mm = np.load(base_cdir / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(base_cdir / "days_listed.npy", mmap_mode="r")
    ac_mm = np.load(base_cdir / "adj_c_ff.npy", mmap_mode="r")
    ma20_mm = np.load(extra_cdir / "ma20.npy", mmap_mode="r")

    sw1_names, sw2_names = list(meta["sw1_names"]), list(meta["sw2_names"])
    n1, n2 = len(sw1_names), len(sw2_names)
    unk1 = sw1_names.index("未知") if "未知" in sw1_names else -1
    unk2 = sw2_names.index("未知") if "未知" in sw2_names else -1
    non_bj = bt != 2

    sw1_amt_sh = np.zeros((T, n1), dtype=np.float32)
    sw1_r1 = np.zeros((T, n1), dtype=np.float32)
    sw2_amt_sh = np.zeros((T, n2), dtype=np.float32)
    sw2_r1 = np.zeros((T, n2), dtype=np.float32)
    sw2_n_liq = np.zeros((T, n2), dtype=np.int16)
    sw2_pct_ab20 = np.zeros((T, n2), dtype=np.float32)

    for ti in range(T):
        ok = non_bj & (~st_mm[ti]) & (dl_mm[ti] >= 60) & np.isfinite(r1_mm[ti])
        if not np.any(ok):
            continue
        amt_t = np.where(ok, np.maximum(amt_mm[ti], 0.0), 0.0).astype(np.float64)
        tot_amt = float(np.sum(amt_t))
        r1_t = np.where(ok, r1_mm[ti], 0.0).astype(np.float64)
        s1_t = sw1_mm[ti]
        s2_t = sw2_mm[ti]
        m1 = ok & (s1_t >= 0) & (s1_t < n1) & (s1_t != unk1)
        if np.any(m1) and tot_amt > 1.0:
            a1 = np.bincount(s1_t[m1], weights=amt_t[m1], minlength=n1)
            sw1_amt_sh[ti] = (a1 / tot_amt).astype(np.float32)
            c1 = np.bincount(s1_t[m1], minlength=n1)
            sr1 = np.bincount(s1_t[m1], weights=r1_t[m1], minlength=n1)
            sw1_r1[ti] = np.where(c1 > 0, sr1 / np.maximum(c1, 1), 0.0).astype(np.float32)
        m2 = ok & (s2_t >= 0) & (s2_t < n2) & (s2_t != unk2)
        if np.any(m2) and tot_amt > 1.0:
            a2 = np.bincount(s2_t[m2], weights=amt_t[m2], minlength=n2)
            sw2_amt_sh[ti] = (a2 / tot_amt).astype(np.float32)
            c2 = np.bincount(s2_t[m2], minlength=n2)
            sr2 = np.bincount(s2_t[m2], weights=r1_t[m2], minlength=n2)
            sw2_r1[ti] = np.where(c2 > 0, sr2 / np.maximum(c2, 1), 0.0).astype(np.float32)
            ab20 = np.isfinite(ma20_mm[ti]) & (ac_mm[ti] > ma20_mm[ti])
            sa2 = np.bincount(s2_t[m2], weights=ab20[m2].astype(np.float64), minlength=n2)
            sw2_pct_ab20[ti] = np.where(c2 > 0, sa2 / np.maximum(c2, 1), 0.0).astype(np.float32)
            m2_liq = m2 & (amt20_mm[ti] >= 2.0)
            if np.any(m2_liq):
                sw2_n_liq[ti] = np.bincount(s2_t[m2_liq], minlength=n2).astype(np.int16)

    def _comp_cum(r1_m: np.ndarray, w: int) -> np.ndarray:
        lg = np.log1p(np.clip(r1_m.astype(np.float64), -0.3, 0.3))
        cs = np.vstack([np.zeros((1, lg.shape[1]), dtype=np.float64), np.cumsum(lg, axis=0)])
        lo = np.maximum(0, np.arange(1, T + 1) - w)
        return np.expm1(cs[1:] - cs[lo]).astype(np.float32)

    sw1_r5 = _comp_cum(sw1_r1, 5)
    sw2_r5 = _comp_cum(sw2_r1, 5)
    sw2_r20 = _comp_cum(sw2_r1, 20)

    for nm, arr in [
        ("sw1_amt_sh", sw1_amt_sh), ("sw1_r1", sw1_r1), ("sw1_r5", sw1_r5),
        ("sw2_amt_sh", sw2_amt_sh), ("sw2_r1", sw2_r1), ("sw2_r5", sw2_r5), ("sw2_r20", sw2_r20),
        ("sw2_n_liq", sw2_n_liq), ("sw2_pct_ab20", sw2_pct_ab20),
    ]:
        np.save(extra_cdir / f"{nm}.npy", arr)
    for m in (sw1_mm, sw2_mm, amt_mm, amt20_mm, r1_mm, st_mm, dl_mm, ac_mm, ma20_mm):
        ncb._close_mm(m)

    # 4. US basket r20 mapped causally by SW1/SW2
    us_d = _compute_us_basket_r20(dates_ev, eff_cut)
    us_names = list(US_BASKETS.keys())
    us_to_k = {b: i for i, b in enumerate(us_names)}
    us_tbl = np.column_stack([us_d[bn] for bn in us_names]).astype(np.float32)
    us_idx_sw1 = np.array([us_to_k[SW1_US.get(nm, "US_BROAD")] for nm in sw1_names], dtype=np.int16)
    us_idx_sw2 = np.array([us_to_k[SW2_US[nm]] if nm in SW2_US else -1 for nm in sw2_names], dtype=np.int16)
    np.save(extra_cdir / "us_tbl_r20.npy", us_tbl)
    np.save(extra_cdir / "us_idx_sw1.npy", us_idx_sw1)
    np.save(extra_cdir / "us_idx_sw2.npy", us_idx_sw2)

    # 5. Policy LLM daily sector signals from policy_llm_source.json (w1b_daily_pit_panel_2016_2026.parquet, strictly <= eff_cut)
    pol_cols = [
        "date",
        "llm_ns_semi_ai_tech_10d", "llm_sc_tech_innovation_support_10d", "llm_hl_TECH_BOARD_REFORM_10d",
        "llm_ns_broker_fintech_10d", "llm_sc_brokerage_investment_bank_10d",
        "llm_ns_new_energy_bio_10d", "llm_ns_soe_div_bank_10d",
        "llm_ns_ma_restruct_20d", "llm_ns_cons_re_10d", "llm_ns_micro_neg_10d",
    ]
    w1b_df = pd.read_parquet(W1B_PARQ, columns=pol_cols)
    w1b_df = w1b_df[w1b_df["date"] <= eff_cut].copy()
    pol_m = pd.DataFrame({"date": dates_ev}).merge(w1b_df, on="date", how="left").fillna(0.0)
    # Precompute SW2 & SW1 static cohort masks for policy direction matching
    sw2_semi = np.array([nm in {"半导体", "元件", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "电子化学品Ⅱ", "军工电子Ⅱ", "航天装备Ⅱ", "自动化设备"} for nm in sw2_names], dtype=bool)
    sw2_brk = np.array([nm in {"证券Ⅱ", "多元金融"} for nm in sw2_names], dtype=bool)
    sw2_neb = np.array([nm in {"电池", "光伏设备", "风电设备", "电网设备", "化学制药", "生物制品", "医疗器械", "医疗服务", "乘用车", "汽车零部件"} for nm in sw2_names], dtype=bool)
    sw1_soe = np.array([nm in {"银行", "公用事业", "煤炭", "石油石化", "交通运输", "建筑装饰"} for nm in sw1_names], dtype=bool)
    sw1_re = np.array([nm in {"房地产", "建筑材料", "建筑装饰", "食品饮料", "家用电器", "商贸零售", "社会服务"} for nm in sw1_names], dtype=bool)
    pol_tbl = np.column_stack([
        (pol_m["llm_ns_semi_ai_tech_10d"] + 0.5 * pol_m["llm_sc_tech_innovation_support_10d"] + pol_m["llm_hl_TECH_BOARD_REFORM_10d"]).to_numpy(np.float32),
        (pol_m["llm_ns_broker_fintech_10d"] + 0.5 * pol_m["llm_sc_brokerage_investment_bank_10d"]).to_numpy(np.float32),
        pol_m["llm_ns_new_energy_bio_10d"].to_numpy(np.float32),
        pol_m["llm_ns_soe_div_bank_10d"].to_numpy(np.float32),
        pol_m["llm_ns_cons_re_10d"].to_numpy(np.float32),
        pol_m["llm_ns_micro_neg_10d"].to_numpy(np.float32),
    ]).astype(np.float32)
    np.save(extra_cdir / "pol_tbl.npy", pol_tbl)
    np.save(extra_cdir / "sw2_semi.npy", sw2_semi)
    np.save(extra_cdir / "sw2_brk.npy", sw2_brk)
    np.save(extra_cdir / "sw2_neb.npy", sw2_neb)
    np.save(extra_cdir / "sw1_soe.npy", sw1_soe)
    np.save(extra_cdir / "sw1_re.npy", sw1_re)
    del w1b_df, pol_m

    out_meta = {
        "cutoff_date": eff_cut,
        "T_ev": T,
        "N": N,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (extra_cdir / "_extra_meta.json").write_text(json.dumps(out_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[CardExtraCache] cutoff={eff_cut} shape=({T},{N}) RSS={out_meta['peak_rss_mb']} MB in {out_meta['elapsed_sec']}s")
    return out_meta


class S1CardEnv:
    """Self-contained zero-financial environment wrapping base _cache_nofin + _cache_card_extra."""

    def __init__(self, base_cdir: Path = BASE_CACHE_DIR, extra_cdir: Path = EXTRA_CACHE_DIR):
        self.base_cdir = Path(base_cdir)
        self.extra_cdir = Path(extra_cdir)
        self.meta = json.loads((self.base_cdir / "_meta.json").read_text(encoding="utf-8"))
        self.cutoff_date = str(self.meta["cutoff_date"])
        self.T = int(self.meta["T_ev"])
        self.N = int(self.meta["N"])
        self.dates_ev = np.array(self.meta["dates_ev"], dtype="<U10")
        self.codes = np.array(self.meta["codes"], dtype="<U6")
        self.tickers = np.array(self.meta["tickers"], dtype="<U12")
        self.names = np.array(self.meta["names"], dtype=object)
        self.bt = np.array(self.meta["bt"], dtype=np.int8)
        self.non_bj = self.bt != 2
        self.is_20cm = np.array([str(t).startswith(("300", "301", "688", "689")) for t in self.tickers], dtype=bool)
        self.sw1_names: list[str] = list(self.meta["sw1_names"])
        self.sw2_names: list[str] = list(self.meta["sw2_names"])

        base_keys = [
            "raw_close", "adj_open", "adj_c_ff", "ret_1d", "ret_20d", "ret_40d",
            "ma30", "ma60", "dd60", "dd120", "mr40", "amt20_yi", "amount_yi", "amt_spk",
            "beta_c300_120", "beta_dn_star50_120",
            "float_mv_yi", "buyable_open", "sellable_open", "is_st", "days_listed", "last_trade_idx",
            "sw_l1", "sw_l2", "sw2_ret60", "sw2_inst_lead3_t1", "sw2_br_fc_sh_t1", "sw2_br_z60_t1",
            "sw2_gold_20d_t1", "sw2_flash_avail_t1", "sw2_ret_pct_t1", "ind_rep_p95",
            "pm_n_hold", "pm_new_or_add", "pm_weight_chg_pp", "fund_cnt",
            "zt_150yi_trap_5d", "xq_cnt_5d", "xq_surge_5v60", "gb_euph_ratio_5d", "gb_surge_1v60",
        ]
        extra_keys = [
            "adj_high", "adj_low", "ma5", "ma10", "ma20", "ma20_slope_5d", "ret_5d", "ret_10d",
            "pos_120d", "pos_250d", "clv", "upper_shadow_pct", "zt_cnt_250d", "pm_max4q",
            "sw1_amt_sh", "sw1_r1", "sw1_r5", "sw2_amt_sh", "sw2_r1", "sw2_r5", "sw2_r20",
            "sw2_n_liq", "sw2_pct_ab20", "us_tbl_r20", "us_idx_sw1", "us_idx_sw2",
            "pol_tbl", "sw2_semi", "sw2_brk", "sw2_neb", "sw1_soe", "sw1_re",
        ]
        self.mm = {k: np.load(self.base_cdir / f"{k}.npy", mmap_mode="r") for k in base_keys}
        for k in extra_keys:
            self.mm[k] = np.load(self.extra_cdir / f"{k}.npy", mmap_mode="r")
        self.last_idx = np.asarray(self.mm["last_trade_idx"])
        self.macro = v51.build_macro_schedule(self.dates_ev, self.cutoff_date)
        self.gov_map = v51.load_gov_events(self.dates_ev, self.codes, self.cutoff_date)
        self.gov_by_j: dict[int, list[tuple[int, list[str]]]] = {}
        for (ti, j), tags in self.gov_map.items():
            self.gov_by_j.setdefault(j, []).append((ti, tags))
        for j in self.gov_by_j:
            self.gov_by_j[j].sort()

    def close(self) -> None:
        for m in self.mm.values():
            ncb._close_mm(m)
        self.mm.clear()

    def is_gov_blocked(self, ti: int, j: int, win: int = 20) -> list[str]:
        evs = self.gov_by_j.get(j)
        if not evs:
            return []
        tags: list[str] = []
        for eti, etags in evs:
            if ti - win <= eti <= ti:
                tags.extend(etags)
        return sorted(set(tags))

    def get_us_r20_row(self, t: int, sw1_id: np.ndarray, sw2_id: np.ndarray) -> np.ndarray:
        s1_c = np.clip(sw1_id, 0, len(self.sw1_names) - 1)
        s2_c = np.clip(sw2_id, 0, len(self.sw2_names) - 1)
        u_s2 = np.asarray(self.mm["us_idx_sw2"])[s2_c]
        u_s1 = np.asarray(self.mm["us_idx_sw1"])[s1_c]
        pick = np.where(u_s2 >= 0, u_s2, u_s1)
        row_tbl = np.asarray(self.mm["us_tbl_r20"][t])
        return row_tbl[pick]

    def get_pol_match_row(self, t: int, sw1_id: np.ndarray, sw2_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (pol_match_score, pol_micro_neg) at day t strictly from policy_llm_source."""
        p_row = np.asarray(self.mm["pol_tbl"][t], dtype=np.float64)
        s1_c = np.clip(sw1_id, 0, len(self.sw1_names) - 1)
        s2_c = np.clip(sw2_id, 0, len(self.sw2_names) - 1)
        sc = (
            p_row[0] * np.asarray(self.mm["sw2_semi"])[s2_c]
            + p_row[1] * np.asarray(self.mm["sw2_brk"])[s2_c]
            + p_row[2] * np.asarray(self.mm["sw2_neb"])[s2_c]
            + p_row[3] * np.asarray(self.mm["sw1_soe"])[s1_c]
            + p_row[4] * np.asarray(self.mm["sw1_re"])[s1_c]
        )
        mneg = np.full(len(sw1_id), p_row[5], dtype=np.float64)
        return sc, mneg


if __name__ == "__main__":
    build_extra_cache(BASE_CACHE_DIR, EXTRA_CACHE_DIR, cutoff_date=None)

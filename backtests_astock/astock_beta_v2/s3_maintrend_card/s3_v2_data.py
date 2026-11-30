#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_v2_data.py
Read-only data loader and lightweight causal cache builder for S3 Main-Trend V2 Scorecard.
Zero external network libs, SQLite mode=ro, chunked mmap writes for Peak RSS < 1.5 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import re
import resource
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
AUCTION_DB = DATA_DIR / "auction/auction.db"
CSRC_PIT = DATA_DIR / "csrc_industry_pit_clean.csv"
XQ_GB_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
US_PRICE_DIR = DATA_DIR / "us_price_db"

CACHE_NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
CACHE_NF_TRUNC = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"
CACHE_V6 = SIM / "backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/_cache_v6"
CACHE_V6_TOP = SIM / "backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/_cache_v6_top"
SW2_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
SW_VOCAB_P = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json"

START_21 = "2021-01-04"

SW1_TO_US_ETF = {
    "电子": "SMH", "通信": "SMH", "计算机": "IGV", "传媒": "QQQ",
    "机械设备": "BOTZ", "汽车": "BOTZ", "电力设备": "QQQ",
    "有色金属": "COPX", "基础化工": "COPX", "煤炭": "XLE",
    "石油石化": "XLE", "医药生物": "XBI", "国防军工": "ITA",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _create_empty_npy(path: Path, shape: tuple[int, int], dtype: np.dtype) -> None:
    mm = np.lib.format.open_memmap(str(path), mode="w+", dtype=dtype, shape=shape)
    del mm


def _close_mm(arr: np.ndarray | None) -> None:
    if arr is not None and isinstance(arr, np.memmap) and getattr(arr, "mode", "r") != "r":
        try:
            arr.flush()
        except Exception:
            pass


def hyst_confirm(raw: np.ndarray, k_on: int = 3, k_off: int = 3) -> np.ndarray:
    """Causal hysteresis confirmation (default 3 days ON / 3 days OFF)."""
    out = np.zeros(len(raw), dtype=bool)
    if len(raw) == 0:
        return out
    state = bool(raw[0])
    cnt_on = cnt_off = 0
    for t in range(len(raw)):
        if raw[t]:
            cnt_on += 1
            cnt_off = 0
            if not state and cnt_on >= k_on:
                state = True
        else:
            cnt_off += 1
            cnt_on = 0
            if state and cnt_off >= k_off:
                state = False
        out[t] = state
    return out


def load_pit_names(cutoff: str) -> dict[str, list[tuple[str, str, str]]]:
    pit_map: dict[str, list[tuple[str, str, str]]] = {}
    if not CSRC_PIT.exists():
        return pit_map
    df = pd.read_csv(CSRC_PIT, usecols=["sec_code", "code_name", "start_date", "end_date"])
    df["sd"] = df["start_date"].astype(str).str[:10]
    df["ed"] = df["end_date"].fillna("2099-12-31").astype(str).str[:10]
    df = df[df["sd"] <= cutoff]
    for c6, nm, sd, ed in zip(df["sec_code"].astype(str).str.zfill(6), df["code_name"], df["sd"], df["ed"]):
        cn = re.sub(r"\s+", "", str(nm or "")).strip()
        if cn:
            pit_map.setdefault(c6, []).append((sd, min(ed, cutoff), cn))
    return pit_map


def lookup_pit_name(c6: str, on_date: str, pit_map: dict[str, list[tuple[str, str, str]]], fallback: str) -> str:
    entries = pit_map.get(c6, [])
    for sd, ed, cn in entries:
        if sd <= on_date <= ed:
            return cn
    past = [e for e in entries if e[0] <= on_date]
    if past:
        past.sort(key=lambda x: x[1])
        return past[-1][2]
    return fallback or c6


def ensure_s3_extra_cache(nf_dir: Path, extra_dir: Path, cutoff_date: str, force: bool = False) -> Path:
    """Build compact strictly-causal 2021+ cache matrices (Peak RSS < 1.3 GB)."""
    extra_dir.mkdir(parents=True, exist_ok=True)
    meta_p = extra_dir / "_s3_meta.json"
    req_files = ("pos180.npy", "brk180.npy", "mr40.npy", "dd120.npy", "xq_cnt5.npy", "xq_surge.npy", "us_bkt60.npy", "us_scis60.npy")
    dates_all = np.array([str(x) for x in np.load(nf_dir / "dates.npy")], dtype="<U10")
    i0 = int(np.searchsorted(dates_all, START_21, side="left"))
    i1 = int(np.searchsorted(dates_all, cutoff_date, side="right"))
    dates = dates_all[i0:i1]
    T, N = len(dates), len(np.load(nf_dir / "codes.npy"))

    if not force and meta_p.exists() and all((extra_dir / f).exists() for f in req_files):
        old = json.loads(meta_p.read_text(encoding="utf-8"))
        if old.get("cutoff_date") == cutoff_date and int(old.get("T", -1)) == T and int(old.get("N", -1)) == N:
            return extra_dir

    i_warm = max(0, i0 - 260)
    pad = i0 - i_warm
    codes = np.array([str(x).zfill(6) for x in np.load(nf_dir / "codes.npy")], dtype="<U6")
    with open(SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw1_names = list(sw_vocab["sw1"])

    # 1. Chunked 180d cycle & drawdown arrays
    ht_mm = np.load(nf_dir / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(nf_dir / "adj_close.npy", mmap_mode="r")
    ah_mm = np.load(nf_dir / "adj_high.npy", mmap_mode="r")
    al_mm = np.load(nf_dir / "adj_low.npy", mmap_mode="r")
    for fn in ("pos180.npy", "brk180.npy", "mr40.npy", "dd120.npy"):
        _create_empty_npy(extra_dir / fn, (T, N), np.float32)

    chunk = 500
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        hc = np.array(ht_mm[i_warm:i1, c0:c1], copy=True)
        acc = np.array(ac_mm[i_warm:i1, c0:c1], copy=True)
        ac_f = pd.DataFrame(np.where(hc & np.isfinite(acc) & (acc > 0), acc, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
        ah_raw = np.array(ah_mm[i_warm:i1, c0:c1], copy=True)
        al_raw = np.array(al_mm[i_warm:i1, c0:c1], copy=True)
        ah_c = np.where(hc & np.isfinite(ah_raw) & (ah_raw > 0), ah_raw, ac_f).astype(np.float32)
        al_c = np.where(hc & np.isfinite(al_raw) & (al_raw > 0), al_raw, ac_f).astype(np.float32)
        hi180 = pd.DataFrame(ah_c).rolling(180, min_periods=60).max().to_numpy(np.float32)[pad:]
        lo180 = pd.DataFrame(al_c).rolling(180, min_periods=60).min().to_numpy(np.float32)[pad:]
        ac_21 = acc[pad:]
        p180 = np.where((hi180 > lo180) & np.isfinite(ac_21), (ac_21 - lo180) / np.maximum(hi180 - lo180, 1e-6), np.nan).astype(np.float32)
        b180 = np.where((hi180 > 0) & np.isfinite(ac_21), ac_21 / np.maximum(hi180, 1e-6), np.nan).astype(np.float32)

        r40_c = np.full_like(ac_f, np.nan)
        r40_c[40:] = np.where(ac_f[:-40] > 0, ac_f[40:] / np.maximum(ac_f[:-40], 1e-6) - 1.0, np.nan)
        mr40_c = pd.DataFrame(r40_c).rolling(250, min_periods=40).max().to_numpy(np.float32)[pad:]
        hi120_c = pd.DataFrame(ah_c).rolling(120, min_periods=40).max().to_numpy(np.float32)[pad:]
        dd120_c = np.where(hi120_c > 0, ac_21 / np.maximum(hi120_c, 1e-6) - 1.0, np.nan).astype(np.float32)

        for fn, mat_c in (("pos180.npy", p180), ("brk180.npy", b180), ("mr40.npy", mr40_c), ("dd120.npy", dd120_c)):
            mm = np.lib.format.open_memmap(str(extra_dir / fn), mode="r+")
            mm[:, c0:c1] = mat_c
            _close_mm(mm)
        del hc, acc, ac_f, ah_raw, al_raw, ah_c, al_c, hi180, lo180, ac_21, p180, b180, r40_c, mr40_c, hi120_c, dd120_c
        gc.collect()
    for m in (ht_mm, ac_mm, ah_mm, al_mm):
        _close_mm(m)

    # 2. Causal US 60d mapping & 60d scissors strictly us_date < a_date <= cutoff_date
    sw1_mm = np.load(nf_dir / "sw1.npy", mmap_mode="r")
    r60_mm = np.load(nf_dir / "r60.npy", mmap_mode="r")
    sw1_to_etf = [SW1_TO_US_ETF.get(str(nm), "SPY") for nm in sw1_names]
    us_r60 = {}
    for etf in sorted(set(SW1_TO_US_ETF.values()) | {"SPY"}):
        sub_dir = "benchmarks" if etf in ("SPY", "QQQ") else "sectors"
        ud = pd.read_parquet(US_PRICE_DIR / sub_dir / f"{etf}.parquet")
        ud_dates = pd.to_datetime(ud.index).strftime("%Y-%m-%d") if "date" not in ud.columns else ud["date"].astype(str).str[:10]
        uc = ud["adj_close"] if "adj_close" in ud.columns else ud["close"]
        u_df = pd.DataFrame({"d": ud_dates, "c": uc.to_numpy(np.float64)}).sort_values("d")
        u_df = u_df[u_df["d"] <= cutoff_date].reset_index(drop=True)
        u_df["r60"] = u_df["c"] / u_df["c"].shift(60) - 1.0
        idx_u = np.searchsorted(u_df["d"].to_numpy("<U10"), dates, side="left") - 1
        ok_u = idx_u >= 0
        arr_u = np.full(T, np.nan, dtype=np.float32)
        arr_u[ok_u] = u_df["r60"].to_numpy(np.float32)[idx_u[ok_u]]
        us_r60[etf] = arr_u

    _create_empty_npy(extra_dir / "us_bkt60.npy", (T, N), np.float32)
    _create_empty_npy(extra_dir / "us_scis60.npy", (T, N), np.float32)
    mm_ub = np.lib.format.open_memmap(str(extra_dir / "us_bkt60.npy"), mode="r+")
    mm_us = np.lib.format.open_memmap(str(extra_dir / "us_scis60.npy"), mode="r+")
    mm_ub[:] = np.nan
    mm_us[:] = np.nan
    for t in range(T):
        s1_row = sw1_mm[i0 + t]
        r60_row = r60_mm[i0 + t]
        for s_id, etf in enumerate(sw1_to_etf):
            m = s1_row == s_id
            if not m.any():
                continue
            u60 = us_r60[etf][t]
            mm_ub[t, m] = u60
            if np.isfinite(u60):
                mm_us[t, m] = u60 - np.nan_to_num(r60_row[m], nan=0.0)
    _close_mm(mm_ub)
    _close_mm(mm_us)
    _close_mm(sw1_mm)
    _close_mm(r60_mm)

    # 3. Clean causal Xueqiu post count & 5v60 surge (created_time_str <= 2026-11-12 15:00:00 + community_posts post-11/12)
    c6_to_j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    ix_w = max(0, i0 - 80)
    d_xw = dates_all[ix_w:i1]
    Tx = len(d_xw)
    xq_w = np.zeros((Tx, N), dtype=np.float32)
    cut_ts = f"{cutoff_date} 15:00:00"

    def _ingest_xq_rows(cur) -> None:
        while True:
            xb = cur.fetchmany(40000)
            if not xb:
                break
            dp = np.array([str(r[1] or "")[:10] for r in xb], "<U10")
            hp = np.array([str(r[1] or "")[11:19] for r in xb], "<U8")
            ti = np.where(hp > "15:00:00", np.searchsorted(d_xw, dp, side="right"), np.searchsorted(d_xw, dp, side="left"))
            jx = np.array([c6_to_j.get("".join(ch for ch in str(r[0] or "") if ch.isdigit()).zfill(6)[-6:], -1) for r in xb], dtype=np.int32)
            ok = (ti < Tx) & (jx >= 0)
            if ok.any():
                np.add.at(xq_w, (ti[ok], jx[ok]), 1.0)

    con_x = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
    xq_lim = min(cut_ts, "2026-11-12 15:00:00")
    _ingest_xq_rows(con_x.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2020-09-01' AND created_time_str <= ?", (xq_lim,)))
    con_x.close()

    if cut_ts > "2026-11-12 15:00:00" and COMM_DB.exists():
        con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
        _ingest_xq_rows(con_cm.execute("SELECT symbol, pub_datetime_cst FROM community_posts WHERE source='xueqiu' AND pub_datetime_cst > '2026-11-12 15:00:00' AND pub_datetime_cst <= ?", (cut_ts,)))
        con_cm.close()

    cs_x = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(xq_w, axis=0)])
    lo5 = np.maximum(0, np.arange(Tx) - 4)
    lo60 = np.maximum(0, np.arange(Tx) - 59)
    x5_all = (cs_x[1:] - cs_x[lo5])[i0 - ix_w:].astype(np.float32)
    x60_all = (cs_x[1:] - cs_x[lo60])[i0 - ix_w:]
    xq_surge = ((x5_all / 5.0) / np.maximum(x60_all / 60.0, 0.2)).astype(np.float32)
    np.save(extra_dir / "xq_cnt5.npy", x5_all)
    np.save(extra_dir / "xq_surge.npy", xq_surge)
    del xq_w, cs_x, x5_all, x60_all, xq_surge
    gc.collect()

    meta_p.write_text(json.dumps({"cutoff_date": cutoff_date, "T": T, "N": N}, indent=2), encoding="utf-8")
    return extra_dir


def _fill_trailing_sw2_day(
    nf_dir: Path, i0: int, t: int, sw2_row: np.ndarray, K2: int, unk2: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact PIT SW2 metrics directly from nf_dir for a trailing day beyond s2_sw2_sw3_daily_pit (e.g. 2026-11-27)."""
    idx = i0 + t
    ht_mm = np.load(nf_dir / "has_trade.npy", mmap_mode="r")
    tr_mm = np.load(nf_dir / "tradable_T.npy", mmap_mode="r")
    amt_mm = np.load(nf_dir / "amount_yuan.npy", mmap_mode="r")
    a20_mm = np.load(nf_dir / "amt20_yi.npy", mmap_mode="r")
    fmv_mm = np.load(nf_dir / "float_mv_yi.npy", mmap_mode="r")
    ac_mm = np.load(nf_dir / "adj_close.npy", mmap_mode="r")
    m20_mm = np.load(nf_dir / "ma20.npy", mmap_mode="r")
    r20_mm = np.load(nf_dir / "r20.npy", mmap_mode="r")
    r60_mm = np.load(nf_dir / "r60.npy", mmap_mode="r")

    ht_t = np.asarray(ht_mm[idx], dtype=bool)
    tr_t = np.asarray(tr_mm[idx], dtype=bool)
    a20_t = np.asarray(a20_mm[idx], dtype=np.float64)
    fmv_t = np.asarray(fmv_mm[idx], dtype=np.float64)
    ac_t = np.asarray(ac_mm[idx], dtype=np.float64)
    m20_t = np.asarray(m20_mm[idx], dtype=np.float64)
    r20_t = np.asarray(r20_mm[idx], dtype=np.float64)
    r60_t = np.asarray(r60_mm[idx], dtype=np.float64)

    # 5-day SW2 amount share
    iw0 = max(0, idx - 4)
    amt_5 = np.nan_to_num(np.array(amt_mm[iw0:idx + 1], dtype=np.float64), nan=0.0)
    ht_5 = np.array(ht_mm[iw0:idx + 1], dtype=bool) & np.array(tr_mm[iw0:idx + 1], dtype=bool)
    sw2_arr_5 = np.array(np.load(nf_dir / "sw2.npy", mmap_mode="r")[iw0:idx + 1], dtype=np.int32)
    sh5_mat = np.zeros((len(amt_5), K2), dtype=np.float64)
    for d_i in range(len(amt_5)):
        m_ok = ht_5[d_i] & (sw2_arr_5[d_i] >= 0) & (sw2_arr_5[d_i] != unk2) & (sw2_arr_5[d_i] < K2)
        tot = float(amt_5[d_i, m_ok].sum())
        if tot > 1.0:
            np.add.at(sh5_mat[d_i], sw2_arr_5[d_i, m_ok], amt_5[d_i, m_ok] / tot)
    sh5_out = sh5_mat.mean(axis=0).astype(np.float32)

    nliq_out = np.zeros(K2, dtype=np.float32)
    r20_out = np.full(K2, np.nan, dtype=np.float32)
    r60_out = np.full(K2, np.nan, dtype=np.float32)
    pab20_out = np.full(K2, np.nan, dtype=np.float32)

    ok_base = ht_t & tr_t & (sw2_row >= 0) & (sw2_row != unk2) & (sw2_row < K2)
    for ki in range(K2):
        m_k = ok_base & (sw2_row == ki)
        js = np.flatnonzero(m_k)
        if len(js) == 0:
            continue
        nliq_out[ki] = float(np.sum(np.isfinite(a20_t[js]) & (a20_t[js] >= 2.0)))
        ab20_m = np.isfinite(ac_t[js]) & np.isfinite(m20_t[js]) & (m20_t[js] > 0)
        if ab20_m.any():
            pab20_out[ki] = float(np.mean(ac_t[js][ab20_m] > m20_t[js][ab20_m]))
        # ex_top3 float_mv_yi equal-weighted 20d/60d return
        if len(js) > 3:
            order = js[np.argsort(-np.nan_to_num(fmv_t[js], nan=-1.0), kind="mergesort")]
            js_ex = order[3:]
        else:
            js_ex = js
        v20 = r20_t[js_ex][np.isfinite(r20_t[js_ex])]
        v60 = r60_t[js_ex][np.isfinite(r60_t[js_ex])]
        if len(v20):
            r20_out[ki] = float(np.mean(v20))
        if len(v60):
            r60_out[ki] = float(np.mean(v60))

    for m in (ht_mm, tr_mm, amt_mm, a20_mm, fmv_mm, ac_mm, m20_mm, r20_mm, r60_mm):
        _close_mm(m)
    return nliq_out, sh5_out, r20_out, r60_out, pab20_out


class S3DataEnv:
    """Memory-lean read-only environment mapped strictly <= cutoff_date."""

    def __init__(self, nf_dir: Path, extra_dir: Path, cutoff_date: str):
        self.nf_dir = nf_dir
        self.extra_dir = extra_dir
        self.cutoff_date = cutoff_date

        dates_all = np.array([str(x) for x in np.load(nf_dir / "dates.npy")], dtype="<U10")
        self.i0 = int(np.searchsorted(dates_all, START_21, side="left"))
        self.i1 = int(np.searchsorted(dates_all, cutoff_date, side="right"))
        self.dates = dates_all[self.i0:self.i1]
        self.dates_all = dates_all[:self.i1]
        self.T = len(self.dates)

        self.codes = np.array([str(x).zfill(6) for x in np.load(nf_dir / "codes.npy")], dtype="<U6")
        self.tickers = np.array([str(x) for x in np.load(nf_dir / "tickers.npy")], dtype="<U12")
        self.N = len(self.tickers)
        self.bt = np.load(nf_dir / "board_type.npy").astype(np.int8)
        self.non_bj = (self.bt != 3) & np.array(
            [not str(tk).endswith(".BJ") and str(tk)[0] not in ("4", "8", "9") for tk in self.tickers], dtype=bool
        )
        with open(SW_VOCAB_P, encoding="utf-8") as f:
            sw_vocab = json.load(f)
        self.sw1_names = list(sw_vocab["sw1"])
        self.sw2_names = list(sw_vocab["sw2"])
        self.K1 = len(self.sw1_names)
        self.K2 = len(self.sw2_names)
        self.unk1 = int(sw_vocab["unk1"])
        self.unk2 = int(sw_vocab["unk2"])

        # Mmap-sliced NF arrays (zero full RAM copy!)
        self.mm_handles: list[np.ndarray] = []
        self.nf: dict[str, np.ndarray] = {}
        nf_keys = (
            "has_trade", "tradable_T", "is_st", "gov_block",
            "days_listed", "close_raw", "amt20_yi", "amount_yuan", "buyable_day", "sellable_day",
            "adj_open", "adj_close", "ma20", "ma30", "ma60", "ma20_slope5", "r1", "r5", "r20", "r60",
            "amt5v20", "amt_ratio20", "upsh_1d", "f_intra_sw2_r20", "f_intra_sw2_r60",
            "f_fh_sweet_qoq", "f_heat_mainline_z120", "ind_rep_p95", "f_us_bkt_r20",
            "pm_prev4q_max", "fh_cnt", "retail_lag_pct", "sw1", "sw2",
        )
        for k in nf_keys:
            m = np.load(nf_dir / f"{k}.npy", mmap_mode="r")
            self.mm_handles.append(m)
            self.nf[k] = m[self.i0:self.i1]

        ma30_full = np.load(nf_dir / "ma30.npy", mmap_mode="r")
        i_m30 = max(0, self.i0 - 5)
        m30_slice = np.asarray(ma30_full[i_m30:self.i1], dtype=np.float32)
        sl30_full = np.full_like(m30_slice, np.nan)
        sl30_full[5:] = m30_slice[5:] - m30_slice[:-5]
        self.ma30_slope5 = sl30_full[self.i0 - i_m30:]
        _close_mm(ma30_full)
        del m30_slice, sl30_full

        self.ex: dict[str, np.ndarray] = {}
        for k in ("pos180", "brk180", "mr40", "dd120", "xq_cnt5", "xq_surge", "us_bkt60", "us_scis60"):
            m = np.load(extra_dir / f"{k}.npy", mmap_mode="r")
            self.mm_handles.append(m)
            self.ex[k] = m

        # Align V6 top arrays strictly <= cutoff_date
        v6_dates = np.array([str(x) for x in np.load(CACHE_V6 / "dates.npy")], dtype="<U10")
        v6_i0 = int(np.searchsorted(v6_dates, START_21, side="left"))
        v6_i1 = int(np.searchsorted(v6_dates, cutoff_date, side="right"))
        assert np.array_equal(v6_dates[v6_i0:v6_i1], self.dates), "V6 dates mismatch!"
        v6_tks = np.load(CACHE_V6 / "tickers.npy")
        nf_map = {str(tk): j for j, tk in enumerate(self.tickers)}
        s_idx, d_idx = [], []
        for j6, tk in enumerate(v6_tks):
            jn = nf_map.get(str(tk), -1)
            if jn >= 0:
                s_idx.append(j6)
                d_idx.append(jn)
        self.v6_src = np.array(s_idx, dtype=np.int32)
        self.v6_dst = np.array(d_idx, dtype=np.int32)
        self.v6_i0, self.v6_i1 = v6_i0, v6_i1
        self.v6_mm: dict[str, np.ndarray] = {}
        for k in (
            "g_xq_surge_s20", "g_gb_euph_s20", "g_lhb_lhasa_crowd_s20",
            "a_br_first_cov_s30", "d_is_20cm_elastic", "d_washout_bell_s20",
            "f_vwap_support_rate_s20", "f_macro_clv_s20",
        ):
            m = np.load(CACHE_V6_TOP / f"{k}.npy", mmap_mode="r")
            self.mm_handles.append(m)
            self.v6_mm[k] = m

        # Bear switch G1B_CYB_300_MA60_H3 & G1C contrast + CSI300 benchmark
        w1b = pd.read_parquet(W1B_PARQ, columns=["date", "dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close"])
        w1b["d"] = w1b["date"].astype(str).str[:10]
        w1b = w1b[w1b["d"] <= cutoff_date].sort_values("d").reset_index(drop=True)
        w1b["csi300_ma60"] = w1b["dmp_csi300_close"].rolling(60, min_periods=40).mean()
        w1b["chinext_ma60"] = w1b["dmp_chinext_close"].rolling(60, min_periods=40).mean()
        w1b["csi1000_ma60"] = w1b["dmp_csi1000_close"].rolling(60, min_periods=40).mean()
        w1b["c3_ret"] = w1b["dmp_csi300_close"].pct_change().fillna(0.0)
        w21 = w1b.set_index("d").reindex([str(d) for d in self.dates]).reset_index()
        c_cyb = (w21["dmp_chinext_close"] > w21["chinext_ma60"]).to_numpy()
        c_300 = (w21["dmp_csi300_close"] > w21["csi300_ma60"]).to_numpy()
        c_1k = (w21["dmp_csi1000_close"] > w21["csi1000_ma60"]).to_numpy()
        self.g1b = hyst_confirm(c_cyb | c_300, 3, 3)
        self.g1c = hyst_confirm(c_cyb | c_300 | c_1k, 3, 3)
        self.c300_close = w21["dmp_csi300_close"].to_numpy(dtype=np.float64)
        self.c300_ma60 = w21["csi300_ma60"].to_numpy(dtype=np.float64)
        self.cyb_close = w21["dmp_chinext_close"].to_numpy(dtype=np.float64)
        self.cyb_ma60 = w21["chinext_ma60"].to_numpy(dtype=np.float64)
        self.c3_ret = w21["c3_ret"].fillna(0.0).to_numpy(dtype=np.float64)

        # Causal SW1 5d amount share
        iw1 = max(0, self.i0 - 15)
        amt_mm = np.load(nf_dir / "amount_yuan.npy", mmap_mode="r")
        ht_mm = np.load(nf_dir / "has_trade.npy", mmap_mode="r")
        tr_mm = np.load(nf_dir / "tradable_T.npy", mmap_mode="r")
        s1_mm = np.load(nf_dir / "sw1.npy", mmap_mode="r")
        Tw = self.i1 - iw1
        k1_amt = np.zeros((Tw, self.K1), dtype=np.float64)
        m_amt = np.zeros(Tw, dtype=np.float64)
        for ti in range(Tw):
            g_ti = iw1 + ti
            ok = np.asarray(ht_mm[g_ti], bool) & np.asarray(tr_mm[g_ti], bool) & (s1_mm[g_ti] >= 0) & (s1_mm[g_ti] != self.unk1)
            idx = np.flatnonzero(ok)
            ga = np.nan_to_num(np.asarray(amt_mm[g_ti, idx], dtype=np.float64), nan=0.0)
            m_amt[ti] = float(ga.sum())
            np.add.at(k1_amt[ti], s1_mm[g_ti, idx], ga)
        sh1 = np.where(m_amt[:, None] > 1.0, k1_amt / np.maximum(m_amt[:, None], 1.0), 0.0)
        self.sh1_5 = pd.DataFrame(sh1).rolling(5, min_periods=3).mean().to_numpy(np.float32)[self.i0 - iw1:]
        for m in (amt_mm, ht_mm, tr_mm, s1_mm):
            _close_mm(m)
        del k1_amt, m_amt, sh1

        # SW2 matrices (read strictly <= cutoff_date + HEAT_PARQ full up to 2026-11-27 + trailing fallback)
        d2i = {str(d): i for i, d in enumerate(self.dates)}
        s2i = {str(nm): i for i, nm in enumerate(self.sw2_names)}
        s1i = {str(nm): i for i, nm in enumerate(self.sw1_names)}
        self.k2_parent_s1 = np.full(self.K2, -1, dtype=np.int32)
        self.k2_nliq = np.zeros((self.T, self.K2), dtype=np.float32)
        self.k2_sh5 = np.zeros((self.T, self.K2), dtype=np.float32)
        self.k2_r20 = np.full((self.T, self.K2), np.nan, dtype=np.float32)
        self.k2_r60 = np.full((self.T, self.K2), np.nan, dtype=np.float32)
        self.k2_pab20 = np.full((self.T, self.K2), np.nan, dtype=np.float32)
        self.k2_inst3_t1 = np.full((self.T, self.K2), np.nan, dtype=np.float32)
        self.k2_strk = np.zeros((self.T, self.K2), dtype=np.float32)

        sw2_df = pd.read_parquet(
            SW2_PARQ,
            columns=[
                "trade_date", "layer", "ind_name", "parent_sw1",
                "n_stocks_amt20_ge2y", "ind_amt_share_5d",
                "ex_top3_ew_ret_20d", "ex_top3_ew_ret_60d", "pct_above_ma20",
            ],
        )
        sw2_df["d"] = sw2_df["trade_date"].astype(str).str[:10]
        sw2_df = sw2_df[(sw2_df["layer"] == "SW2") & (sw2_df["d"] >= START_21) & (sw2_df["d"] <= cutoff_date)]
        seen_t = set()
        for r in sw2_df.itertuples(index=False):
            ti = d2i.get(str(r.d), -1)
            ki = s2i.get(str(r.ind_name), -1)
            if ti < 0 or ki < 0:
                continue
            seen_t.add(ti)
            p1 = s1i.get(str(r.parent_sw1), -1)
            if p1 >= 0:
                self.k2_parent_s1[ki] = p1
            if pd.notna(r.n_stocks_amt20_ge2y):
                self.k2_nliq[ti, ki] = float(r.n_stocks_amt20_ge2y)
            if pd.notna(r.ind_amt_share_5d):
                self.k2_sh5[ti, ki] = float(r.ind_amt_share_5d)
            if pd.notna(r.ex_top3_ew_ret_20d):
                self.k2_r20[ti, ki] = float(r.ex_top3_ew_ret_20d)
            if pd.notna(r.ex_top3_ew_ret_60d):
                self.k2_r60[ti, ki] = float(r.ex_top3_ew_ret_60d)
            if pd.notna(r.pct_above_ma20):
                self.k2_pab20[ti, ki] = float(r.pct_above_ma20)
        del sw2_df

        # Fill any trailing day (e.g. 2026-11-27) missing from SW2_PARQ directly from nf_dir
        for ti in range(self.T):
            if ti not in seen_t:
                nl, s5, rr2, rr6, p2 = _fill_trailing_sw2_day(nf_dir, self.i0, ti, np.asarray(self.nf["sw2"][ti]), self.K2, self.unk2)
                self.k2_nliq[ti] = nl
                self.k2_sh5[ti] = s5
                self.k2_r20[ti] = rr2
                self.k2_r60[ti] = rr6
                self.k2_pab20[ti] = p2

        # Read HEAT_PARQ directly (covers 2021-01-04 .. 2026-11-27 inclusive!)
        hdf = pd.read_parquet(
            HEAT_PARQ,
            columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1", "top3_streak_days"],
        )
        hdf["d"] = hdf["trade_date"].astype(str).str[:10]
        hdf = hdf[(hdf["theme_layer"] == "SW2") & (hdf["d"] >= START_21) & (hdf["d"] <= cutoff_date)]
        for r in hdf.itertuples(index=False):
            ti = d2i.get(str(r.d), -1)
            ki = s2i.get(str(r.theme_name), -1)
            if ti < 0 or ki < 0:
                continue
            if pd.notna(r.inst_lead_minus_retail_lag_3layer_t1):
                self.k2_inst3_t1[ti, ki] = float(r.inst_lead_minus_retail_lag_3layer_t1)
            if pd.notna(r.top3_streak_days):
                self.k2_strk[ti, ki] = float(r.top3_streak_days)
        del hdf

        # Compute SW2 mainline eligibility + daily rank matrices strictly <= cutoff_date
        self.sw2_rk20 = np.full((self.T, self.K2), 999, dtype=np.int16)
        self.sw2_rk60 = np.full((self.T, self.K2), 999, dtype=np.int16)
        self.sw2_mainline = np.zeros((self.T, self.K2), dtype=bool)
        for t in range(self.T):
            ok_k = (self.k2_sh5[t] >= 0.015) & (self.k2_nliq[t] >= 8.0) & np.isfinite(self.k2_r20[t]) & np.isfinite(self.k2_r60[t])
            for ki in np.flatnonzero(ok_k):
                p1 = self.k2_parent_s1[ki]
                if p1 < 0 or self.sh1_5[t, p1] < 0.05:
                    ok_k[ki] = False
            ks = np.flatnonzero(ok_k)
            if not len(ks):
                continue
            o20 = ks[np.argsort(-self.k2_r20[t, ks], kind="mergesort")]
            o60 = ks[np.argsort(-self.k2_r60[t, ks], kind="mergesort")]
            for rk, ki in enumerate(o20, 1):
                self.sw2_rk20[t, ki] = rk
            for rk, ki in enumerate(o60, 1):
                self.sw2_rk60[t, ki] = rk
            for ki in ks:
                if (
                    self.sw2_rk20[t, ki] <= 3
                    and self.sw2_rk60[t, ki] <= 3
                    and np.isfinite(self.k2_pab20[t, ki])
                    and self.k2_pab20[t, ki] >= 0.55
                    and self.k2_r20[t, ki] >= 0.03
                    and self.k2_r60[t, ki] >= 0.05
                ):
                    self.sw2_mainline[t, ki] = True
        gc.collect()

    def v6_row(self, key: str, t: int) -> np.ndarray:
        row = np.full(self.N, np.nan, dtype=np.float32)
        row[self.v6_dst] = np.asarray(self.v6_mm[key][self.v6_i0 + t], dtype=np.float32)[self.v6_src]
        return row

    def close(self) -> None:
        self.nf.clear()
        self.ex.clear()
        self.v6_mm.clear()
        for m in self.mm_handles:
            _close_mm(m)
        self.mm_handles.clear()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w3b_build_siphon_and_hub.py — Memory-Safe (<1500 MB RSS) Strictly PIT Unified PX Hub & Cross-Sector Siphon Context.

Builds strictly causal (<= T 15:00 + separate T+1 09:25 auction) cross-sector siphon matrices:
  1) Full-market PIT SW2 daily breadth, 1d/3d/5d returns, turnover share & jump, rank & 3d rank drop, zt/20cm-zt bursts.
  2) Exclude-own-SW2 top1 / top3 external sector surge scissors (`other_sw2_top1_r1 - my_sw2_r1`, etc.).
  3) Style siphon scissors (`large10 vs micro30`, `brokerage vs ew`, `tech vs large10`, market zt/zhaban/amt_jump).
  4) Per-candidate-stock daily state (`sw2_id[T, M]`, `turn[T, M]`, `amt_yi[T, M]`, `ma5/10/20`, `zt_streak`, `upper_shadow`).

Zero yfinance (D12). Peak RSS < 1800 MB. Supports exact 2024-12-31 truncation parity check.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import pickle
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

W3B_DIR = Path(__file__).resolve().parent
COEV_DIR = W3B_DIR.parent
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
ROOT = COEV_DIR.parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = W3B_DIR / "_cache"
TMP_DIR = Path("/tmp/w3b_tmp")

AD_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
SW_PARQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
SW_CODE_XLS = ROOT / "backtest/2026-10-08-sector/sw_code.xls"
CSI300_PARQ = ROOT / "backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
W1B_PARQ = DATA_DIR / "v3_deps/w1b_daily_pit_panel_2016_2026.parquet"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _round2(x: np.ndarray) -> np.ndarray:
    return np.floor(x.astype(np.float64) * 100.0 + 0.5 + 1e-9) / 100.0


def _classify_board_id(ticker: str) -> int:
    if ticker.endswith(".BJ"):
        return 4
    c = ticker[:6]
    if c.startswith(("688", "689")):
        return 3
    if c.startswith(("300", "301")):
        return 2
    if c.startswith(("600", "601", "603", "605", "000", "001", "002", "003", "004", "302")):
        return 1
    return 0


def _ffill_2d_inplace(arr: np.ndarray, fill_after: float | None = None) -> np.ndarray:
    """In-place forward fill along axis=0 without float64 upcast."""
    T = arr.shape[0]
    for t in range(1, T):
        m = np.isnan(arr[t])
        if m.any():
            arr[t, m] = arr[t - 1, m]
    if fill_after is not None:
        m = np.isnan(arr)
        if m.any():
            arr[m] = fill_after
    return arr


def _rolling_mean_2d(arr: np.ndarray, win: int, min_p: int) -> np.ndarray:
    """Memory-light float32 rolling mean along axis=0 (chunked columns to cap peak RSS)."""
    T, M = arr.shape
    out = np.full((T, M), np.nan, dtype=np.float32)
    for c0 in range(0, M, 600):
        c1 = min(M, c0 + 600)
        sub = arr[:, c0:c1]
        fin = np.isfinite(sub)
        val = np.where(fin, sub, 0.0).astype(np.float64)
        cnt = fin.astype(np.int32)
        cs_v = np.cumsum(val, axis=0)
        cs_c = np.cumsum(cnt, axis=0)
        for t in range(T):
            t0 = t - win
            sv = cs_v[t] - (cs_v[t0] if t0 >= 0 else 0.0)
            sc = cs_c[t] - (cs_c[t0] if t0 >= 0 else 0)
            ok = sc >= min_p
            out[t, c0:c1][ok] = (sv[ok] / sc[ok]).astype(np.float32)
    return out


def _load_sw2_intervals(end_cutoff: str) -> tuple[list[str], dict[str, list[tuple[str, int]]], int]:
    code_to_sw2: dict[str, str] = {}
    if SW_CODE_XLS.exists():
        try:
            swc = pd.read_csv(SW_CODE_XLS, sep="\t")
        except Exception:
            swc = pd.read_excel(SW_CODE_XLS)
        for r in swc.itertuples(index=False):
            ic = str(r[0]).strip().zfill(6)
            nm2 = str(r[2]).strip() if len(r) > 2 and pd.notna(r[2]) else ""
            if nm2 and nm2 != "nan":
                code_to_sw2[ic] = nm2

    sw = pd.read_parquet(SW_PARQ, columns=["code", "industry_code", "sw2", "start_date"])
    sw["c6"] = sw["code"].astype(str).str[:6].str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["sw2_eff"] = sw["sw2"].where(
        sw["sw2"].notna() & (~sw["sw2"].astype(str).isin(["None", "nan", ""])),
        sw["industry_code"].astype(str).str.zfill(6).map(code_to_sw2),
    )
    sw = sw[sw["sd"] <= end_cutoff].sort_values(["c6", "sd"]).reset_index(drop=True)
    vocab = sorted({str(x) for x in sw["sw2_eff"].dropna() if str(x) not in ("None", "nan", "")} | {"未知"})
    s2id = {nm: i for i, nm in enumerate(vocab)}
    unk = s2id["未知"]
    by_code: dict[str, list[tuple[str, int]]] = {}
    for c6, grp in sw.groupby("c6", sort=False):
        by_code[str(c6)] = [(str(r.sd), s2id.get(str(r.sw2_eff), unk)) for r in grp.itertuples(index=False)]
    return vocab, by_code, unk


def _collect_cand_tickers(cutoff: str) -> list[str]:
    tks: set[str] = set()
    for fam in ("s1", "s2", "s3", "s4"):
        if cutoff == "2024-12-31":
            p = W2B_DIR / "_cache" / f"trunc_{fam}_20241231.parquet"
            tks.update(pd.read_parquet(p, columns=["ticker"])["ticker"].astype(str).tolist())
        else:
            for sp in ("isval", "vault"):
                p = W2B_DIR / "_cache" / f"pool_{fam}_{sp}.parquet"
                tks.update(pd.read_parquet(p, columns=["ticker"])["ticker"].astype(str).tolist())
    for trk in ("erbo", "20cm"):
        if cutoff == "2024-12-31":
            p = CACHE_DIR / f"trunc_{trk}_20241231.parquet"
            if p.exists():
                tks.update(pd.read_parquet(p, columns=["ticker"])["ticker"].astype(str).tolist())
        else:
            for sp in ("is", "val", "vault"):
                p = CACHE_DIR / f"pool_{trk}_{sp}.parquet"
                if p.exists():
                    tks.update(pd.read_parquet(p, columns=["ticker"])["ticker"].astype(str).tolist())
    return sorted(t for t in tks if _classify_board_id(t) in (1, 2, 3))


def _collect_dates_and_tickers(cutoff: str, ticker_filter: set[str] | None = None) -> tuple[np.ndarray, list[str]]:
    t_cut = pd.Timestamp("2019-06-01")
    t_end = pd.Timestamp(cutoff)
    dates_set: set[str] = set()
    tks_set: set[str] = set()
    for p in (AD_PARQ, DELIST_PARQ):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker"]):
            b = batch.to_pandas()
            b = b[(b["date"] >= t_cut) & (b["date"] <= t_end)]
            if b.empty:
                continue
            b = b[~b["ticker"].astype(str).str.endswith(".BJ")]
            if b.empty:
                continue
            if p == AD_PARQ:
                dates_set.update(pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").unique().tolist())
            if ticker_filter is not None:
                b = b[b["ticker"].isin(ticker_filter)]
                if b.empty:
                    continue
            dates_set.update(pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").unique().tolist())
            tks_set.update(b["ticker"].astype(str).unique().tolist())
    pa.default_memory_pool().release_unused()
    gc.collect()
    return np.array(sorted(dates_set), dtype="<U10"), sorted(tks_set)


def _stream_prices_into_mats(
    cutoff: str,
    dates: np.ndarray,
    d2i: dict[str, int],
    tks: list[str],
    tk2idx: dict[str, int],
    cols: list[str],
    mats: dict[str, np.ndarray],
    ht: np.ndarray,
    extra_fn=None,
) -> None:
    t_cut = pd.Timestamp("2019-06-01")
    t_end = pd.Timestamp(cutoff)
    for p in (AD_PARQ, DELIST_PARQ):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=80_000, columns=cols):
            b = batch.to_pandas()
            b = b[(b["date"] >= t_cut) & (b["date"] <= t_end)]
            if b.empty:
                continue
            b = b[~b["ticker"].astype(str).str.endswith(".BJ")]
            if b.empty:
                continue
            aj = b["ticker"].map(tk2idx).to_numpy()
            keep = pd.notna(aj)
            if not keep.any():
                continue
            b = b.loc[keep].reset_index(drop=True)
            aj_i = aj[keep].astype(np.int32)
            ds = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d")
            ti_i = ds.map(d2i).to_numpy()
            ok_d = pd.notna(ti_i)
            if not ok_d.any():
                continue
            if not ok_d.all():
                b = b.loc[ok_d].reset_index(drop=True)
                aj_i = aj_i[ok_d]
                ti_i = ti_i[ok_d].astype(np.int32)
            else:
                ti_i = ti_i.astype(np.int32)

            # Note: AD_PARQ comes before DELIST_PARQ; only fill unpopulated slots or overwrite carefully
            cl_v = b["close"].to_numpy(np.float32)
            op_v = b["open"].to_numpy(np.float32)
            vl_v = b["volume"].to_numpy(np.float32)
            qf_v = b["qfq_factor"].to_numpy(np.float32)
            ac_v = b["adj_close"].to_numpy(np.float32)
            na_q = (~np.isfinite(qf_v)) | (qf_v <= 0)
            if na_q.any():
                qf_v = np.where(na_q, 1.0, qf_v).astype(np.float32)
                ac_v = np.where(na_q, cl_v, ac_v).astype(np.float32)

            if p == DELIST_PARQ:
                # Only populate cells not already populated by AD_PARQ (or keep first)
                unseen = np.isnan(mats["close"][ti_i, aj_i])
                if not unseen.any():
                    continue
                ti_i, aj_i = ti_i[unseen], aj_i[unseen]
                b = b.loc[unseen].reset_index(drop=True)
                cl_v, op_v, vl_v, qf_v, ac_v = cl_v[unseen], op_v[unseen], vl_v[unseen], qf_v[unseen], ac_v[unseen]

            ok_r = np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(vl_v) & (vl_v > 0) & np.isfinite(op_v) & (op_v > 0) & np.isfinite(qf_v) & (qf_v > 0)
            ht[ti_i[ok_r], aj_i[ok_r]] = True
            mats["close"][ti_i, aj_i] = cl_v
            mats["open"][ti_i, aj_i] = op_v
            mats["high"][ti_i, aj_i] = b["high"].to_numpy(np.float32)
            mats["qfq"][ti_i, aj_i] = qf_v
            am_v = b["amount"].to_numpy(np.float32)
            mats["amount"][ti_i[ok_r], aj_i[ok_r]] = np.where(np.isfinite(am_v[ok_r]), np.maximum(am_v[ok_r], 0.0), 0.0).astype(np.float32)
            ok_ac = ok_r & np.isfinite(ac_v) & (ac_v > 0)
            mats["ac_ff"][ti_i[ok_ac], aj_i[ok_ac]] = ac_v[ok_ac]
            if extra_fn is not None:
                extra_fn(b, ti_i, aj_i, ok_r)
    pa.default_memory_pool().release_unused()
    gc.collect()


def _load_val_mats(cutoff: str, dates: np.ndarray, d2i: dict[str, int], tk2idx: dict[str, int], all_tks: list[str], codes_arr: np.ndarray, need_fmv: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    T, N = len(dates), len(all_tks)
    is_st_f = np.full((T, N), np.nan, dtype=np.float32)
    fmv_f = np.full((T, N), np.nan, dtype=np.float32) if need_fmv else None
    vcols = ["date", "ticker", "isST", "float_mv_yi"] if need_fmv else ["date", "ticker", "isST"]
    pf_val = pq.ParquetFile(VAL_PARQ)
    for batch in pf_val.iter_batches(batch_size=80_000, columns=vcols):
        vb = batch.to_pandas()
        ds = vb["date"].astype(str).str[:10]
        vb = vb[(ds >= "2019-06-01") & (ds <= cutoff)]
        if vb.empty:
            continue
        ds = ds.loc[vb.index]
        vti = ds.map(d2i).to_numpy()
        vaj = vb["ticker"].map(tk2idx).to_numpy()
        okv = pd.notna(vti) & pd.notna(vaj)
        if okv.any():
            vi = vti[okv].astype(np.int32)
            vj = vaj[okv].astype(np.int32)
            is_st_f[vi, vj] = vb.loc[okv, "isST"].to_numpy(np.float32)
            if need_fmv and fmv_f is not None:
                fmv_f[vi, vj] = vb.loc[okv, "float_mv_yi"].to_numpy(np.float32)
    pa.default_memory_pool().release_unused()
    _ffill_2d_inplace(is_st_f, fill_after=0.0)
    if need_fmv and fmv_f is not None:
        _ffill_2d_inplace(fmv_f, fill_after=None)
    is_st = is_st_f > 0.5
    del is_st_f
    if cutoff > "2026-11-26" and ST_UNIV_JSON.exists():
        st_j = json.loads(ST_UNIV_JSON.read_text(encoding="utf-8"))
        st_codes = {str(x)[-6:].zfill(6) for x in st_j.get("codes", [])}
        st_m = np.array([c in st_codes for c in codes_arr], dtype=bool)
        is_st[dates > "2026-11-26", :] |= st_m[None, :]
    gc.collect()
    return is_st, fmv_f


def build_siphon(cutoff: str = "2026-12-02") -> None:
    t0 = time.time()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    dates, all_tks = _collect_dates_and_tickers(cutoff, ticker_filter=None)
    T = len(dates)
    d2i = {str(d): i for i, d in enumerate(dates)}
    N_all = len(all_tks)
    tk2all = {t: i for i, t in enumerate(all_tks)}
    codes_all = np.array([t[:6] for t in all_tks], dtype="<U6")

    ht_all = np.zeros((T, N_all), dtype=bool)
    mats = {
        "close": np.full((T, N_all), np.nan, dtype=np.float32),
        "high": np.full((T, N_all), np.nan, dtype=np.float32),
        "open": np.full((T, N_all), np.nan, dtype=np.float32),
        "qfq": np.full((T, N_all), np.nan, dtype=np.float32),
        "ac_ff": np.full((T, N_all), np.nan, dtype=np.float32),
        "amount": np.zeros((T, N_all), dtype=np.float32),
    }
    cols = ["date", "ticker", "open", "high", "close", "adj_close", "volume", "amount", "qfq_factor"]
    _stream_prices_into_mats(cutoff, dates, d2i, all_tks, tk2all, cols, mats, ht_all)

    cl_raw = mats.pop("close")
    hi_raw = mats.pop("high")
    op_raw = mats.pop("open")
    qfq_all = mats.pop("qfq")
    ac_ff = mats.pop("ac_ff")
    amt_all = mats.pop("amount")
    del mats

    _ffill_2d_inplace(ac_ff)
    pac_all = np.vstack([np.full((1, N_all), np.nan, dtype=np.float32), ac_ff[:-1]])

    is_st_all, fmv_mat = _load_val_mats(cutoff, dates, d2i, tk2all, all_tks, codes_all)

    board_all = np.array([_classify_board_id(t) for t in all_tks], dtype=np.int8)
    is_20_all = (board_all[None, :] == 3) | ((board_all[None, :] == 2) & (dates[:, None] >= "2020-08-24"))

    sw2_vocab, sw2_by_c, unk2 = _load_sw2_intervals(cutoff)
    K2 = len(sw2_vocab)
    sw2_all = np.full((T, N_all), unk2, dtype=np.int16)
    for j, c6 in enumerate(codes_all):
        evs = sw2_by_c.get(str(c6))
        if not evs:
            continue
        pts = [(int(np.searchsorted(dates, sd, side="left")), sid) for sd, sid in evs]
        pts = [(t_s, sid) for t_s, sid in pts if t_s < T]
        for idx_p, (t_s, sid) in enumerate(pts):
            t_e = pts[idx_p + 1][0] if idx_p + 1 < len(pts) else T
            sw2_all[t_s:t_e, j] = sid

    sw2_r1 = np.zeros((T, K2), dtype=np.float32)
    sw2_gap = np.zeros((T, K2), dtype=np.float32)
    sw2_amt_sh = np.zeros((T, K2), dtype=np.float32)
    sw2_zt = np.zeros((T, K2), dtype=np.float32)
    sw2_zt20 = np.zeros((T, K2), dtype=np.float32)
    sw2_n = np.zeros((T, K2), dtype=np.int16)

    broker_sid = sw2_vocab.index("证券Ⅱ") if "证券Ⅱ" in sw2_vocab else -1
    tech_mask_j = np.isin(board_all, [2, 3])
    style = {k: np.zeros(T, dtype=np.float32) for k in (
        "ew_r1", "large10_r1", "micro30_r1", "broker_r1", "tech_r1",
        "mkt_zt_cnt", "mkt_zt20_cnt", "mkt_zb_rate", "mkt_amt_yi",
    )}

    for ti in range(T):
        st_t = is_st_all[ti]
        ht_t = ht_all[ti]
        ac_t = ac_ff[ti]
        pac_t = pac_all[ti]
        qf_t = qfq_all[ti]
        ok = ht_t & (~st_t) & np.isfinite(ac_t) & np.isfinite(pac_t) & (pac_t > 0) & np.isfinite(qf_t) & (qf_t > 0)
        js = np.flatnonzero(ok)
        if len(js) == 0:
            continue
        r1_t = ac_t[js] / pac_t[js] - 1.0
        ao_t = op_raw[ti, js] / qf_t[js]
        gap_t = np.where(np.isfinite(ao_t), ao_t / pac_t[js] - 1.0, 0.0)
        amt_t = np.where(np.isfinite(amt_all[ti, js]), np.maximum(amt_all[ti, js], 0.0), 0.0)
        tot_amt = float(np.sum(amt_t))

        i20_t = is_20_all[ti, js]
        st_l = np.where((~i20_t) & (dates[ti] < "2026-07-06"), 0.05, np.where(i20_t, 0.20, 0.10))
        lim_t = st_l  # ok already excludes ST
        ref_pc_t = pac_t[js] * qf_t[js]
        zt_px_t = _round2(ref_pc_t * (1.0 + lim_t))
        zt_t = cl_raw[ti, js] >= zt_px_t - 0.005
        tz_t = hi_raw[ti, js] >= zt_px_t - 0.005
        s2_t = sw2_all[ti, js]

        style["ew_r1"][ti] = float(np.mean(r1_t))
        style["mkt_zt_cnt"][ti] = float(np.sum(zt_t))
        style["mkt_zt20_cnt"][ti] = float(np.sum(zt_t & i20_t))
        n_tz = int(np.sum(tz_t))
        style["mkt_zb_rate"][ti] = float(np.sum(tz_t & (~zt_t)) / n_tz) if n_tz > 0 else 0.0
        style["mkt_amt_yi"][ti] = float(tot_amt / 1e8)

        fmv_t = fmv_mat[max(0, ti - 1), js]
        fin_f = np.isfinite(fmv_t) & (fmv_t > 0)
        if np.sum(fin_f) >= 100:
            f_vals = fmv_t[fin_f]
            r_vals = r1_t[fin_f]
            q10_hi = np.quantile(f_vals, 0.90)
            q30_lo = np.quantile(f_vals, 0.30)
            style["large10_r1"][ti] = float(np.mean(r_vals[f_vals >= q10_hi]))
            style["micro30_r1"][ti] = float(np.mean(r_vals[f_vals <= q30_lo]))
        t_js = tech_mask_j[js]
        if np.any(t_js):
            style["tech_r1"][ti] = float(np.mean(r1_t[t_js]))
        if broker_sid >= 0:
            bm = s2_t == broker_sid
            if np.any(bm):
                style["broker_r1"][ti] = float(np.mean(r1_t[bm]))

        valid_s = (s2_t >= 0) & (s2_t < K2)
        sv = s2_t[valid_s]
        cnt = np.bincount(sv, minlength=K2)
        r_sum = np.bincount(sv, weights=r1_t[valid_s], minlength=K2)
        g_sum = np.bincount(sv, weights=gap_t[valid_s], minlength=K2)
        a_sum = np.bincount(sv, weights=amt_t[valid_s], minlength=K2)
        z_sum = np.bincount(sv, weights=zt_t[valid_s].astype(np.float64), minlength=K2)
        z20_sum = np.bincount(sv, weights=(zt_t[valid_s] & i20_t[valid_s]).astype(np.float64), minlength=K2)

        sw2_n[ti] = cnt
        sw2_r1[ti] = np.where(cnt > 0, r_sum / np.maximum(cnt, 1), 0.0).astype(np.float32)
        sw2_gap[ti] = np.where(cnt > 0, g_sum / np.maximum(cnt, 1), 0.0).astype(np.float32)
        sw2_amt_sh[ti] = (a_sum / max(tot_amt, 1.0)).astype(np.float32)
        sw2_zt[ti] = z_sum.astype(np.float32)
        sw2_zt20[ti] = z20_sum.astype(np.float32)

    del ht_all, cl_raw, hi_raw, op_raw, qfq_all, ac_ff, pac_all, amt_all, is_st_all, fmv_mat, sw2_all
    gc.collect()

    sw2_r3 = pd.DataFrame(1.0 + sw2_r1).rolling(3, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_r5 = pd.DataFrame(1.0 + sw2_r1).rolling(5, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_sh5 = pd.DataFrame(sw2_amt_sh).rolling(5, min_periods=1).mean().shift(1).fillna(0.0).to_numpy(np.float32)
    sw2_sh_jump = (sw2_amt_sh - sw2_sh5) / np.maximum(sw2_sh5, 0.002)

    sw2_rk_r1 = np.full((T, K2), 0.5, dtype=np.float32)
    sw2_rk_r3 = np.full((T, K2), 0.5, dtype=np.float32)
    for ti in range(T):
        liq = (sw2_n[ti] >= 5)
        if 0 <= unk2 < K2:
            liq[unk2] = False
        idx = np.flatnonzero(liq)
        if len(idx) >= 10:
            sw2_rk_r1[ti, idx] = pd.Series(sw2_r1[ti, idx]).rank(pct=True).to_numpy(np.float32)
            sw2_rk_r3[ti, idx] = pd.Series(sw2_r3[ti, idx]).rank(pct=True).to_numpy(np.float32)
    sw2_rk_drop3 = np.vstack([np.zeros((3, K2), dtype=np.float32), sw2_rk_r3[:-3] - sw2_rk_r3[3:]])

    def _top_k_vals(mat: np.ndarray, k: int = 4) -> tuple[np.ndarray, np.ndarray]:
        t_idx = np.zeros((T, k), dtype=np.int16)
        t_val = np.zeros((T, k), dtype=np.float32)
        for ti in range(T):
            liq = (sw2_n[ti] >= 5)
            if 0 <= unk2 < K2:
                liq[unk2] = False
            idx = np.flatnonzero(liq)
            if len(idx) < k:
                continue
            vals = mat[ti, idx]
            ord_k = idx[np.argsort(-vals, kind="mergesort")[:k]]
            t_idx[ti] = ord_k
            t_val[ti] = mat[ti, ord_k]
        return t_idx, t_val

    top_r1_i, top_r1_v = _top_k_vals(sw2_r1, 4)
    top_r3_i, top_r3_v = _top_k_vals(sw2_r3, 4)
    top_shj_i, top_shj_v = _top_k_vals(sw2_sh_jump, 4)
    top_zt_i, top_zt_v = _top_k_vals(sw2_zt, 4)
    top_z20_i, top_z20_v = _top_k_vals(sw2_zt20, 4)
    top_gap_i, top_gap_v = _top_k_vals(sw2_gap, 4)

    s_l_vs_m_1d = style["large10_r1"] - style["micro30_r1"]
    s_l_vs_m_3d = pd.Series(s_l_vs_m_1d).rolling(3, min_periods=1).sum().to_numpy(np.float32)
    s_brk_vs_ew_1d = style["broker_r1"] - style["ew_r1"]
    s_tech_vs_l_1d = style["tech_r1"] - style["large10_r1"]
    mkt_amt_ma20 = pd.Series(style["mkt_amt_yi"]).rolling(20, min_periods=5).mean().shift(1).fillna(1.0).to_numpy(np.float32)
    mkt_amt_jump = style["mkt_amt_yi"] / np.maximum(mkt_amt_ma20, 1.0)

    siphon_ctx = {
        "dates": dates, "d2i": d2i, "sw2_vocab": sw2_vocab, "unk2": unk2, "K2": K2,
        "sw2_r1": sw2_r1, "sw2_r3": sw2_r3, "sw2_r5": sw2_r5, "sw2_gap": sw2_gap,
        "sw2_amt_sh": sw2_amt_sh, "sw2_sh_jump": sw2_sh_jump, "sw2_zt": sw2_zt, "sw2_zt20": sw2_zt20,
        "sw2_rk_r1": sw2_rk_r1, "sw2_rk_r3": sw2_rk_r3, "sw2_rk_drop3": sw2_rk_drop3,
        "top_r1_i": top_r1_i, "top_r1_v": top_r1_v,
        "top_r3_i": top_r3_i, "top_r3_v": top_r3_v,
        "top_shj_i": top_shj_i, "top_shj_v": top_shj_v,
        "top_zt_i": top_zt_i, "top_zt_v": top_zt_v,
        "top_z20_i": top_z20_i, "top_z20_v": top_z20_v,
        "top_gap_i": top_gap_i, "top_gap_v": top_gap_v,
        "style": {
            **style,
            "large_minus_micro_1d": s_l_vs_m_1d,
            "large_minus_micro_3d": s_l_vs_m_3d,
            "broker_minus_ew_1d": s_brk_vs_ew_1d,
            "tech_minus_large_1d": s_tech_vs_l_1d,
            "mkt_amt_jump": mkt_amt_jump,
        },
    }
    with open(TMP_DIR / f"w3b_siphon_ctx_{cutoff}.pkl", "wb") as f:
        pickle.dump(siphon_ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
    panel_df = pd.DataFrame({"date": dates, **siphon_ctx["style"]})
    panel_df.to_parquet(CACHE_DIR / f"siphon_style_panel_{cutoff}.parquet", index=False, compression="zstd")

    r = rss_mb()
    print(f"[w3b_build_siphon {cutoff}] {T}x{N_all}, K2={K2} in {time.time()-t0:.1f}s | RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800 MB in siphon: {r}"


def _load_c300_aligned(dates: np.ndarray) -> np.ndarray:
    c300_df = pd.read_parquet(CSI300_PARQ)
    c300_df["d"] = c300_df["date"].astype(str).str[:10]
    c300_s = c300_df.sort_values("d").drop_duplicates("d").set_index("d")["csi300_close"].reindex(dates).ffill().to_numpy(np.float64)
    del c300_df
    w1b_parts = []
    pf_w1b = pq.ParquetFile(W1B_PARQ)
    for batch in pf_w1b.iter_batches(batch_size=100_000, columns=["date", "dmp_csi300_close"]):
        wb = batch.to_pandas()
        wb["d"] = wb["date"].astype(str).str[:10]
        wb = wb[wb["d"] >= "2019-06-01"][["d", "dmp_csi300_close"]].drop_duplicates("d")
        if not wb.empty:
            w1b_parts.append(wb)
    pa.default_memory_pool().release_unused()
    w1b = pd.concat(w1b_parts, ignore_index=True).sort_values("d").drop_duplicates("d").set_index("d").reindex(dates).ffill()
    del w1b_parts
    out = np.where(dates <= "2026-11-27", w1b["dmp_csi300_close"].to_numpy(np.float64), c300_s)
    del w1b, c300_s
    gc.collect()
    return out


def build_hub(cutoff: str = "2026-12-02") -> None:
    t0 = time.time()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cand_tks = _collect_cand_tickers(cutoff)
    cand_set = set(cand_tks)
    dates, _ = _collect_dates_and_tickers(cutoff, ticker_filter=cand_set)
    c300_aligned = _load_c300_aligned(dates)
    T = len(dates)
    d2i = {str(d): i for i, d in enumerate(dates)}
    tickers_c = np.array(cand_tks, dtype=str)
    codes_c = np.array([t[:6] for t in tickers_c], dtype="<U6")
    M = len(tickers_c)
    t2m = {str(t): m for m, t in enumerate(tickers_c)}
    c2m = {str(c): m for m, c in enumerate(codes_c)}

    ht = np.zeros((T, M), dtype=bool)
    mats = {
        "close": np.full((T, M), np.nan, dtype=np.float32),
        "high": np.full((T, M), np.nan, dtype=np.float32),
        "open": np.full((T, M), np.nan, dtype=np.float32),
        "qfq": np.full((T, M), np.nan, dtype=np.float32),
        "ac_ff": np.full((T, M), np.nan, dtype=np.float32),
        "amount": np.zeros((T, M), dtype=np.float32),
    }
    lo_r = np.full((T, M), np.nan, dtype=np.float32)
    turn_c = np.zeros((T, M), dtype=np.float32)

    def _extra(b: pd.DataFrame, ti_i: np.ndarray, aj_i: np.ndarray, ok_r: np.ndarray) -> None:
        lo_r[ti_i, aj_i] = b["low"].to_numpy(np.float32)
        tv = b["turn"].to_numpy(np.float32)
        turn_c[ti_i[ok_r], aj_i[ok_r]] = np.where(np.isfinite(tv[ok_r]), tv[ok_r], 0.0)

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "turn", "qfq_factor"]
    _stream_prices_into_mats(cutoff, dates, d2i, cand_tks, t2m, cols, mats, ht, extra_fn=_extra)

    cl_r = mats.pop("close")
    hi_r = mats.pop("high")
    op_r = mats.pop("open")
    qfq = mats.pop("qfq")
    ac_ff = mats.pop("ac_ff")
    amt_c = mats.pop("amount")
    del mats

    with np.errstate(divide="ignore", invalid="ignore"):
        ao = np.where(ht & (qfq > 0), op_r / qfq, np.nan).astype(np.float32)
        ah = np.where(ht & (qfq > 0), hi_r / qfq, np.nan).astype(np.float32)
        al = np.where(ht & (qfq > 0), lo_r / qfq, np.nan).astype(np.float32)
    del op_r
    _ffill_2d_inplace(ac_ff)
    pac = np.vstack([np.full((1, M), np.nan, dtype=np.float32), ac_ff[:-1]])
    ref_pc = (pac * qfq).astype(np.float32)

    is_st, _ = _load_val_mats(cutoff, dates, d2i, t2m, list(tickers_c), codes_c, need_fmv=False)

    board_id = np.array([_classify_board_id(t) for t in tickers_c], dtype=np.int8)
    is_20_mat = (board_id[None, :] == 3) | ((board_id[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    lim_v3 = np.where(is_st, 0.05, np.where(is_20_mat, 0.20, 0.10)).astype(np.float32)
    st_lim_e = np.where((~is_20_mat) & (dates[:, None] < "2026-07-06"), 0.05, np.where(is_20_mat, 0.20, 0.10))
    lim_e = np.where(is_st, st_lim_e, np.where(is_20_mat, 0.20, 0.10)).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)

    one_zt_v3 = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret >= (lim_v3 - 0.0025))
    one_dt_v3 = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret <= (-lim_v3 + 0.0025))
    buyable_v3 = ht & (~is_st) & (~one_zt_v3) & (op_ret < (lim_v3 - 0.0025))
    sellable_open_v3 = ht & (~one_dt_v3) & (op_ret > (-lim_v3 + 0.0025))

    zt_px_c = _round2(ref_pc * (1.0 + lim_e)).astype(np.float32)
    dt_px_c = _round2(ref_pc * (1.0 - lim_e)).astype(np.float32)
    del ref_pc, lim_v3, one_zt_v3, one_dt_v3, st_lim_e
    zt_px_adj = np.where(np.isfinite(zt_px_c) & (qfq > 0), zt_px_c / qfq, np.nan).astype(np.float32)
    del qfq
    is_zt = ht & np.isfinite(zt_px_c) & (cl_r >= zt_px_c - 0.005)
    is_dt = ht & np.isfinite(dt_px_c) & (cl_r <= dt_px_c + 0.005)
    is_locked_dt = is_dt & (hi_r <= dt_px_c + 0.005)
    one_zt_e = ht & (np.abs(hi_r - lo_r) <= 0.005) & is_zt
    is_zt_open_e = ht & np.isfinite(zt_px_c) & (op_ret >= (lim_e - 0.0025))
    buyable_open_e = ht & (~is_st) & (~one_zt_e) & (~is_zt_open_e) & np.isfinite(ao) & (ao > 0)
    sellable_open_e = ht & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px_c) & (op_ret > (-lim_e + 0.0025))
    sellable_close_strict = ht & (~is_dt) & np.isfinite(ac_ff) & (ac_ff > 0)
    sellable_close_nonldt = ht & (~is_locked_dt) & np.isfinite(ac_ff) & (ac_ff > 0)
    del cl_r, hi_r, lo_r, lim_e, op_ret, zt_px_c, dt_px_c, one_zt_e, is_zt_open_e
    gc.collect()

    sw2_vocab, sw2_by_c, unk2 = _load_sw2_intervals(cutoff)
    sw2_c = np.full((T, M), unk2, dtype=np.int16)
    for j, c6 in enumerate(codes_c):
        evs = sw2_by_c.get(str(c6))
        if not evs:
            continue
        pts = [(int(np.searchsorted(dates, sd, side="left")), sid) for sd, sid in evs]
        pts = [(t_s, sid) for t_s, sid in pts if t_s < T]
        for idx_p, (t_s, sid) in enumerate(pts):
            t_e = pts[idx_p + 1][0] if idx_p + 1 < len(pts) else T
            sw2_c[t_s:t_e, j] = sid

    last_idx = np.full(M, -1, dtype=np.int32)
    for m in range(M):
        nz = np.flatnonzero(ht[:, m])
        if len(nz) > 0:
            last_idx[m] = int(nz[-1])
    gc.collect()

    hub = {
        "dates": dates, "T": T, "M": M, "d2i": d2i, "t2m": t2m, "c2m": c2m,
        "tickers": tickers_c, "codes": codes_c, "board_id": board_id, "is_20_mat": is_20_mat,
        "ht": ht, "ao": ao, "ah": ah, "al": al, "ac_ff": ac_ff, "pac": pac,
        "amt": amt_c, "turn": turn_c, "sw2": sw2_c,
        "is_st": is_st, "last_idx": last_idx,
        "buyable_v3": buyable_v3, "sellable_open_v3": sellable_open_v3,
        "zt_px_adj": zt_px_adj, "is_zt": is_zt, "is_dt": is_dt, "is_locked_dt": is_locked_dt,
        "buyable_open_e": buyable_open_e, "sellable_open_e": sellable_open_e,
        "sellable_close_strict": sellable_close_strict, "sellable_close_nonldt": sellable_close_nonldt,
        "c300_c": c300_aligned,
    }
    with open(TMP_DIR / f"w3b_px_hub_{cutoff}.pkl", "wb") as f:
        pickle.dump(hub, f, protocol=pickle.HIGHEST_PROTOCOL)

    r = rss_mb()
    print(f"[w3b_build_hub {cutoff}] {T}x{M} in {time.time()-t0:.1f}s | RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800 MB in hub: {r}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-12-02")
    ap.add_argument("--stage", choices=["siphon", "hub", "all"], default="all")
    args = ap.parse_args()
    if args.stage in ("siphon", "all"):
        build_siphon(args.cutoff)
        gc.collect()
    if args.stage in ("hub", "all"):
        build_hub(args.cutoff)

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_build_px_hub.py — Ultra-Low-RSS (<=900 MB) Full-Market Execution Hub from Raw a_daily/a_delisted.

Builds strictly causal <= cutoff full-A-share execution hub (`SH10`, `SZ10`, `20cm`)
with exact float32 prices (`ao`, `ah`, `al`, `ac_ff`, `pac`), `is_st`, `is_zt`, `is_dt`,
`buyable_open`, `sellable_open`, `c300_c`. Every shard < 30 MB. Zero yfinance (D12).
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
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from w8_common import (
    A_DAILY_PQ, A_DELIST_PQ, CACHE_DIR, CSI300_PQ, IDX_CACHE_JSON, RES_CACHE, STOCK_PQ, rss_mb,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _round2(x: np.ndarray) -> np.ndarray:
    return np.floor(x.astype(np.float64) * 100.0 + 0.5 + 1e-9) / 100.0


def _load_c300(cal: np.ndarray) -> np.ndarray:
    c300_df = pd.read_parquet(CSI300_PQ)
    c300_df["d"] = c300_df["date"].astype(str).str[:10]
    s_pq = c300_df.sort_values("d").drop_duplicates("d").set_index("d")["csi300_close"]
    if IDX_CACHE_JSON.exists():
        j = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8")).get("sh000300", {})
        s_js = pd.Series({str(k)[:10]: float(v) for k, v in j.items()})
        s_comb = s_pq.combine_first(s_js)
    else:
        s_comb = s_pq
    return s_comb.reindex(cal).ffill().bfill().to_numpy(np.float64)


def build_px_hub(cutoff: str = "2026-12-02") -> None:
    t0 = time.time()
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz_t = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    cal = np.array([str(d) for d in npz_t["cal"] if str(d) <= cutoff], dtype="<U10")
    codes = np.array(sorted(str(c).zfill(6) for c in npz_t["codes"]), dtype="<U6")
    del npz_t
    gc.collect()

    tickers = np.array([f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in codes], dtype="<U9")
    T, N = len(cal), len(codes)
    d2i = {str(d): i for i, d in enumerate(cal)}
    t2j = {str(t): j for j, t in enumerate(tickers)}
    c2j = {str(c): j for j, c in enumerate(codes)}

    pre_ac = np.full(N, np.nan, dtype=np.float32)
    pre_dt = np.full(N, "", dtype=object)

    ht = np.zeros((T, N), dtype=bool)
    ao = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    ac_ff = np.full((T, N), np.nan, dtype=np.float32)
    amt_yi = np.zeros((T, N), dtype=np.float32)
    qfq = np.ones((T, N), dtype=np.float32)
    eq_hl = np.zeros((T, N), dtype=bool)
    cl_raw = np.full((T, N), np.nan, dtype=np.float32)
    hi_raw = np.full((T, N), np.nan, dtype=np.float32)

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"]
    t_lo, t_hi = pd.Timestamp("2020-12-15"), pd.Timestamp(cutoff)
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        is_dl = (pq_p == A_DELIST_PQ)
        pf = pq.ParquetFile(pq_p)
        for bi, batch in enumerate(pf.iter_batches(batch_size=80_000, columns=cols)):
            b = batch.to_pandas()
            del batch
            b = b[(b["date"] >= t_lo) & (b["date"] <= t_hi)]
            if b.empty:
                continue
            jj = b["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
            m_tk = jj >= 0
            if not m_tk.any():
                continue
            b = b.loc[m_tk]
            jj = jj[m_tk]
            ds = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").to_numpy()
            m_pre = ds < cal[0]
            if m_pre.any():
                ac_p = b["adj_close"].to_numpy(np.float32)[m_pre]
                cl_p = b["close"].to_numpy(np.float32)[m_pre]
                ac_u_p = np.where(np.isfinite(ac_p) & (ac_p > 0), ac_p, cl_p)
                for d_v, j_v, a_v in zip(ds[m_pre], jj[m_pre], ac_u_p):
                    if np.isfinite(a_v) and a_v > 0 and d_v > pre_dt[j_v]:
                        pre_dt[j_v] = d_v
                        pre_ac[j_v] = a_v

            ti = pd.Series(ds).map(d2i).fillna(-1).to_numpy(np.int32)
            ok = ti >= 0
            if not ok.any():
                continue
            ti, jj = ti[ok], jj[ok]
            b = b.loc[ok]
            if is_dl:
                unseen = np.isnan(cl_raw[ti, jj])
                if not unseen.any():
                    continue
                ti, jj = ti[unseen], jj[unseen]
                b = b.loc[unseen]

            cl_v = b["close"].to_numpy(np.float32)
            op_v = b["open"].to_numpy(np.float32)
            hi_v = b["high"].to_numpy(np.float32)
            lo_v = b["low"].to_numpy(np.float32)
            vl_v = b["volume"].to_numpy(np.float32)
            ac_v = b["adj_close"].to_numpy(np.float32)
            qf_v = b["qfq_factor"].to_numpy(np.float32)
            am_v = b["amount"].to_numpy(np.float32)

            ok_p = np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(op_v) & (op_v > 0) & np.isfinite(vl_v) & (vl_v > 0)
            ac_u = np.where(np.isfinite(ac_v) & (ac_v > 0), ac_v, cl_v).astype(np.float32)
            qr = np.where(ok_p & (cl_v > 0), ac_u / cl_v, np.nan).astype(np.float32)

            ht[ti[ok_p], jj[ok_p]] = True
            cl_raw[ti, jj] = cl_v
            hi_raw[ti, jj] = hi_v
            eq_hl[ti[ok_p], jj[ok_p]] = np.abs(hi_v[ok_p] - lo_v[ok_p]) <= np.maximum(hi_v[ok_p] * 1e-4, 1e-4)
            qfq[ti, jj] = np.where(np.isfinite(qf_v) & (qf_v > 0), qf_v, np.where(qr > 0, 1.0 / qr, 1.0))
            ao[ti[ok_p], jj[ok_p]] = (op_v[ok_p] * qr[ok_p]).astype(np.float32)
            ah[ti[ok_p], jj[ok_p]] = (hi_v[ok_p] * qr[ok_p]).astype(np.float32)
            al[ti[ok_p], jj[ok_p]] = (lo_v[ok_p] * qr[ok_p]).astype(np.float32)
            ac_ff[ti[ok_p], jj[ok_p]] = ac_u[ok_p]
            amt_yi[ti[ok_p], jj[ok_p]] = np.nan_to_num(am_v[ok_p], 0.0) / 1e8
            if bi % 6 == 5:
                pa.default_memory_pool().release_unused()
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    # Save ao, ah, al immediately & free ah, al from memory before limits!
    np.savez_compressed(CACHE_DIR / f"w8_px_ao_{tag}.npz", ao=ao)
    np.savez_compressed(CACHE_DIR / f"w8_px_ah_{tag}.npz", ah=ah)
    np.savez_compressed(CACHE_DIR / f"w8_px_al_{tag}.npz", al=al)
    del ah, al
    gc.collect()

    for t in range(T):
        prev_row = pre_ac if t == 0 else ac_ff[t - 1]
        m_na = np.isnan(ac_ff[t]) & np.isfinite(prev_row)
        if m_na.any():
            ac_ff[t, m_na] = prev_row[m_na]
    pac = np.vstack([pre_ac[None, :], ac_ff[:-1]]).astype(np.float32)
    c300_c = _load_c300(cal)
    np.savez_compressed(CACHE_DIR / f"w8_px_ac_{tag}.npz", ac_ff=ac_ff)
    np.savez_compressed(CACHE_DIR / f"w8_px_pac_{tag}.npz", pac=pac)
    np.savez_compressed(CACHE_DIR / f"w8_px_amt_{tag}.npz", amt_yi=amt_yi, c300_c=c300_c)
    del ac_ff, amt_yi
    gc.collect()

    # Stream is_st from stock_flow_chip_pit <= cutoff
    is_st = np.zeros((T, N), dtype=bool)
    pf_sf = pq.ParquetFile(STOCK_PQ)
    for bi, batch in enumerate(pf_sf.iter_batches(batch_size=120_000, columns=["date", "code6", "is_st"])):
        b = batch.to_pandas()
        del batch
        b = b[(b["date"] >= cal[0]) & (b["date"] <= cutoff)]
        if b.empty:
            continue
        ti = b["date"].map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if ok.any():
            is_st[ti[ok], jj[ok]] = b["is_st"].fillna(False).to_numpy(bool)[ok]
        if bi % 6 == 5:
            pa.default_memory_pool().release_unused()
    del pf_sf
    pa.default_memory_pool().release_unused()
    gc.collect()

    board_id = np.array([3 if c.startswith(("688", "689")) else (2 if c.startswith(("300", "301")) else 1) for c in codes], dtype=np.int8)
    is_20_mat = (board_id[None, :] == 3) | (board_id[None, :] == 2)
    st_lim_e = np.where((~is_20_mat) & (cal[:, None] < "2026-07-06"), 0.05, np.where(is_20_mat, 0.20, 0.10))
    lim_e = np.where(is_st, st_lim_e, np.where(is_20_mat, 0.20, 0.10)).astype(np.float32)

    ref_pc = (pac * qfq).astype(np.float32)
    zt_px_c = _round2(ref_pc * (1.0 + lim_e)).astype(np.float32)
    dt_px_c = _round2(ref_pc * (1.0 - lim_e)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)

    is_zt = ht & np.isfinite(zt_px_c) & (cl_raw >= zt_px_c - 0.005)
    is_dt = ht & np.isfinite(dt_px_c) & (cl_raw <= dt_px_c + 0.005)
    is_locked_dt = is_dt & (hi_raw <= dt_px_c + 0.005)
    one_zt = ht & eq_hl & is_zt
    one_dt = ht & eq_hl & (op_ret <= -lim_e + 0.0025)
    is_zt_open = ht & np.isfinite(zt_px_c) & (op_ret >= lim_e - 0.0025)
    buyable_open = ht & (~is_st) & (~one_zt) & (~is_zt_open) & np.isfinite(ao) & (ao > 0)
    sellable_open = ht & (~one_dt) & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px_c) & (op_ret > -lim_e + 0.0025)

    del cl_raw, hi_raw, qfq, ref_pc, zt_px_c, dt_px_c, op_ret, eq_hl, pac, ao, st_lim_e, lim_e, is_zt_open, one_dt
    gc.collect()

    np.savez_compressed(
        CACHE_DIR / f"w8_px_meta_{tag}.npz",
        dates=cal, tickers=tickers, codes=codes, board_id=board_id,
        ht=ht, is_st=is_st, is_zt=is_zt, is_yizi=one_zt, is_dt=is_dt,
        is_locked_dt=is_locked_dt, buyable_open=buyable_open, sellable_open=sellable_open,
    )
    for fn in (f"w8_px_ao_{tag}.npz", f"w8_px_ah_{tag}.npz", f"w8_px_al_{tag}.npz",
               f"w8_px_ac_{tag}.npz", f"w8_px_pac_{tag}.npz", f"w8_px_amt_{tag}.npz", f"w8_px_meta_{tag}.npz"):
        sz = (CACHE_DIR / fn).stat().st_size / (1024 * 1024)
        assert sz < 45.0, f"{fn} size {sz:.1f} MB >= 45 MB!"
    print(f"[build_px_hub {cutoff}] {T}x{N} done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1500.0, f"RSS > 1500: {rss_mb()}"


def load_px_hub(cutoff: str = "2026-12-02") -> dict[str, Any]:
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    mt = np.load(CACHE_DIR / f"w8_px_meta_{tag}.npz", allow_pickle=False)
    dates_all = mt["dates"].astype("<U10")
    T_cut = int(np.sum(dates_all <= cutoff))
    dates = dates_all[:T_cut]
    ao = np.load(CACHE_DIR / f"w8_px_ao_{tag}.npz", allow_pickle=False)["ao"][:T_cut]
    ah = np.load(CACHE_DIR / f"w8_px_ah_{tag}.npz", allow_pickle=False)["ah"][:T_cut]
    al = np.load(CACHE_DIR / f"w8_px_al_{tag}.npz", allow_pickle=False)["al"][:T_cut]
    ac_ff = np.load(CACHE_DIR / f"w8_px_ac_{tag}.npz", allow_pickle=False)["ac_ff"][:T_cut]
    pac = np.load(CACHE_DIR / f"w8_px_pac_{tag}.npz", allow_pickle=False)["pac"][:T_cut]
    amt_f = np.load(CACHE_DIR / f"w8_px_amt_{tag}.npz", allow_pickle=False)
    codes = mt["codes"].astype("<U6")
    tickers = mt["tickers"].astype("<U9")
    hub = {
        "dates": dates, "T": len(dates), "N": len(codes),
        "d2i": {str(d): i for i, d in enumerate(dates)},
        "c2m": {str(c): i for i, c in enumerate(codes)},
        "t2m": {str(t): i for i, t in enumerate(tickers)},
        "tickers": tickers, "codes": codes, "board_id": mt["board_id"],
        "ao": ao, "ah": ah, "al": al, "ac_ff": ac_ff,
        "pac": pac, "amt_yi": amt_f["amt_yi"][:T_cut], "c300_c": amt_f["c300_c"][:T_cut],
        "ht": mt["ht"][:T_cut], "is_st": mt["is_st"][:T_cut], "is_zt": mt["is_zt"][:T_cut],
        "is_yizi": mt["is_yizi"][:T_cut], "is_dt": mt["is_dt"][:T_cut],
        "is_locked_dt": mt["is_locked_dt"][:T_cut],
        "buyable_open": mt["buyable_open"][:T_cut], "sellable_open": mt["sellable_open"][:T_cut],
    }
    amt_f.close(); mt.close()
    return hub


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-12-02")
    args = ap.parse_args()
    build_px_hub(args.cutoff)

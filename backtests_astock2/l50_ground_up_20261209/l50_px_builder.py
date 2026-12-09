#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l50_px_builder.py — Execution Price Hub (2021-01-04..2026-12-08) + Vectorized Technicals & Forward Outcomes."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
CACHE_DIR = OUT_DIR / "_cache"
W8_CACHE = ROOT / "sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild/_cache"
A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
IDX_CACHE_JSON = ROOT / "sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json"


def _round2(x: np.ndarray) -> np.ndarray:
    return np.floor(x.astype(np.float64) * 100.0 + 0.5 + 1e-9) / 100.0


def calc_fee_rates(rt_bps: float = 30.0) -> tuple[float, float]:
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def build_or_load_l50_px(cutoff: str = "2026-12-08", force: bool = False) -> dict[str, Any]:
    """Load or build compact execution price hub up to `cutoff`, preserving 100% parity with w8_px <=2026-12-02."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_p = CACHE_DIR / "l50_px_meta.npz"
    if meta_p.exists() and not force:
        return load_l50_px(cutoff)
    mt0 = np.load(W8_CACHE / "w8_px_meta_20261202.npz", allow_pickle=False)
    d_base = mt0["dates"].astype("<U10")
    c_base = mt0["codes"].astype("<U6")
    t_base = mt0["tickers"].astype("<U9")
    T0, N0 = len(d_base), len(c_base)

    sf_ext = pd.read_parquet(STOCK_PQ, columns=["date", "code6", "mkt", "is_st"], filters=[("date", ">", str(d_base[-1])), ("date", "<=", "2026-12-08")])
    sf_ext = sf_ext[sf_ext["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    ext_dates = sorted(sf_ext["date"].astype(str).str[:10].unique().tolist())
    base_set = set(c_base.tolist())
    extra_codes = sorted({str(c).zfill(6) for c in sf_ext["code6"].unique() if str(c).zfill(6) not in base_set})

    cal = np.array(list(d_base) + ext_dates, dtype="<U10")
    codes = np.array(list(c_base) + extra_codes, dtype="<U6")
    tickers = np.array(list(t_base) + [f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in extra_codes], dtype="<U9")
    T, N = len(cal), len(codes)
    d2i, c2j, t2j = {str(d): i for i, d in enumerate(cal)}, {str(c): j for j, c in enumerate(codes)}, {str(tk): j for j, tk in enumerate(tickers)}
    board_id = np.array([3 if c.startswith(("688", "689")) else (2 if c.startswith(("300", "301")) else 1) for c in codes], dtype=np.int8)
    board_id[:N0] = mt0["board_id"]

    ht = np.zeros((T, N), dtype=bool)
    is_st = np.zeros((T, N), dtype=bool)
    is_zt = np.zeros((T, N), dtype=bool)
    is_yizi = np.zeros((T, N), dtype=bool)
    is_dt = np.zeros((T, N), dtype=bool)
    is_locked_dt = np.zeros((T, N), dtype=bool)
    buyable_open = np.zeros((T, N), dtype=bool)
    sellable_open = np.zeros((T, N), dtype=bool)
    for dst, key in [(ht, "ht"), (is_st, "is_st"), (is_zt, "is_zt"), (is_yizi, "is_yizi"), (is_dt, "is_dt"),
                     (is_locked_dt, "is_locked_dt"), (buyable_open, "buyable_open"), (sellable_open, "sellable_open")]:
        dst[:T0, :N0] = mt0[key]
    mt0.close()

    ao = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    ac_ff = np.full((T, N), np.nan, dtype=np.float32)
    pac = np.full((T, N), np.nan, dtype=np.float32)
    amt_yi = np.zeros((T, N), dtype=np.float32)
    for dst, fn, key in [(ao, "ao", "ao"), (ah, "ah", "ah"), (al, "al", "al"), (ac_ff, "ac", "ac_ff"), (pac, "pac", "pac"), (amt_yi, "amt", "amt_yi")]:
        z = np.load(W8_CACHE / f"w8_px_{fn}_20261202.npz", allow_pickle=False)
        dst[:T0, :N0] = z[key]
        z.close()
    amt_z = np.load(W8_CACHE / "w8_px_amt_20261202.npz", allow_pickle=False)
    c3_base = amt_z["c300_c"]
    amt_z.close()

    if len(ext_dates) > 0:
        sf_ext["ti"] = sf_ext["date"].astype(str).str[:10].map(d2i).fillna(-1).to_numpy(np.int32)
        sf_ext["jj"] = sf_ext["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
        ok_s = (sf_ext["ti"] >= T0) & (sf_ext["jj"] >= 0)
        is_st[sf_ext.loc[ok_s, "ti"].to_numpy(), sf_ext.loc[ok_s, "jj"].to_numpy()] = sf_ext.loc[ok_s, "is_st"].fillna(False).to_numpy(bool)

        ad = pd.read_parquet(A_DAILY_PQ, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"],
                             filters=[("date", ">", pd.Timestamp(str(d_base[-1]))), ("date", "<=", pd.Timestamp(str(cal[-1])))])
        ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
        ad["ti"] = ad["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
        ad["jj"] = ad["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
        ad = ad[(ad["ti"] >= T0) & (ad["jj"] >= 0)].copy()
        ti, jj = ad["ti"].to_numpy(np.int32), ad["jj"].to_numpy(np.int32)
        cl_v, op_v, hi_v, lo_v = ad["close"].to_numpy(np.float32), ad["open"].to_numpy(np.float32), ad["high"].to_numpy(np.float32), ad["low"].to_numpy(np.float32)
        vl_v, ac_v, qf_v, am_v = ad["volume"].to_numpy(np.float32), ad["adj_close"].to_numpy(np.float32), ad["qfq_factor"].to_numpy(np.float32), ad["amount"].to_numpy(np.float32)
        ok_p = np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(op_v) & (op_v > 0) & np.isfinite(vl_v) & (vl_v > 0)
        ac_u = np.where(np.isfinite(ac_v) & (ac_v > 0), ac_v, cl_v).astype(np.float32)
        qr = np.where(ok_p & (cl_v > 0), ac_u / cl_v, np.nan).astype(np.float32)
        ti_p, jj_p = ti[ok_p], jj[ok_p]
        ht[ti_p, jj_p] = True
        ao[ti_p, jj_p] = (op_v[ok_p] * qr[ok_p]).astype(np.float32)
        ah[ti_p, jj_p] = (hi_v[ok_p] * qr[ok_p]).astype(np.float32)
        al[ti_p, jj_p] = (lo_v[ok_p] * qr[ok_p]).astype(np.float32)
        ac_ff[ti_p, jj_p] = ac_u[ok_p]
        amt_yi[ti_p, jj_p] = np.nan_to_num(am_v[ok_p], 0.0) / 1e8

        for t in range(T0, T):
            m_na = np.isnan(ac_ff[t]) & np.isfinite(ac_ff[t - 1])
            if m_na.any():
                ac_ff[t, m_na] = ac_ff[t - 1, m_na]
        pac[T0:T] = ac_ff[T0 - 1 : T - 1]
        eq_hl_e = np.abs(hi_v[ok_p] - lo_v[ok_p]) <= np.maximum(hi_v[ok_p] * 1e-4, 1e-4)
        qf_e = np.where(np.isfinite(qf_v[ok_p]) & (qf_v[ok_p] > 0), qf_v[ok_p], 1.0 / np.maximum(qr[ok_p], 1e-6))
        is20_e = board_id[jj_p] >= 2
        lim_e = np.where(is_st[ti_p, jj_p], np.where(is20_e, 0.20, np.where(cal[ti_p] < "2026-07-06", 0.05, 0.10)), np.where(is20_e, 0.20, 0.10)).astype(np.float32)
        ref_pc = (pac[ti_p, jj_p] * qf_e).astype(np.float32)
        zt_px, dt_px = _round2(ref_pc * (1.0 + lim_e)).astype(np.float32), _round2(ref_pc * (1.0 - lim_e)).astype(np.float32)
        op_ret = np.where(pac[ti_p, jj_p] > 0, ao[ti_p, jj_p] / pac[ti_p, jj_p] - 1.0, np.nan).astype(np.float32)
        zt_e = np.isfinite(zt_px) & (cl_v[ok_p] >= zt_px - 0.005)
        dt_e = np.isfinite(dt_px) & (cl_v[ok_p] <= dt_px + 0.005)
        yz_e = eq_hl_e & zt_e
        ydt_e = eq_hl_e & (op_ret <= -lim_e + 0.0025)
        zto_e = np.isfinite(zt_px) & (op_ret >= lim_e - 0.0025)
        is_zt[ti_p, jj_p], is_dt[ti_p, jj_p], is_yizi[ti_p, jj_p] = zt_e, dt_e, yz_e
        is_locked_dt[ti_p, jj_p] = dt_e & (hi_v[ok_p] <= dt_px + 0.005)
        buyable_open[ti_p, jj_p] = (~is_st[ti_p, jj_p]) & (~yz_e) & (~zto_e) & np.isfinite(ao[ti_p, jj_p]) & (ao[ti_p, jj_p] > 0)
        sellable_open[ti_p, jj_p] = (~ydt_e) & np.isfinite(ao[ti_p, jj_p]) & (ao[ti_p, jj_p] > 0) & np.isfinite(dt_px) & (op_ret > -lim_e + 0.0025)

    j_c3 = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8")).get("sh000300", {})
    c3_ext = pd.Series({str(k)[:10]: float(v) for k, v in j_c3.items()}).reindex(cal[T0:]).ffill().bfill().to_numpy(np.float64)
    c300_c = np.concatenate([c3_base, c3_ext]) if len(ext_dates) else c3_base
    np.savez_compressed(CACHE_DIR / "l50_px_ao.npz", ao=ao)
    np.savez_compressed(CACHE_DIR / "l50_px_ah.npz", ah=ah)
    np.savez_compressed(CACHE_DIR / "l50_px_al.npz", al=al)
    np.savez_compressed(CACHE_DIR / "l50_px_ac.npz", ac_ff=ac_ff)
    np.savez_compressed(CACHE_DIR / "l50_px_pac.npz", pac=pac)
    np.savez_compressed(CACHE_DIR / "l50_px_amt.npz", amt_yi=amt_yi, c300_c=c300_c)
    np.savez_compressed(
        CACHE_DIR / "l50_px_meta.npz",
        dates=cal, tickers=tickers, codes=codes, board_id=board_id,
        ht=ht, is_st=is_st, is_zt=is_zt, is_yizi=is_yizi, is_dt=is_dt,
        is_locked_dt=is_locked_dt, buyable_open=buyable_open, sellable_open=sellable_open,
    )
    del ao, ah, al, ac_ff, pac, amt_yi, ht, is_st, is_zt, is_yizi, is_dt, is_locked_dt, buyable_open, sellable_open
    gc.collect()
    return load_l50_px(cutoff)


def load_l50_px(cutoff: str = "2026-12-08") -> dict[str, Any]:
    """Load compact execution price hub sliced strictly <= `cutoff`."""
    mt = np.load(CACHE_DIR / "l50_px_meta.npz", allow_pickle=False)
    dates_all = mt["dates"].astype("<U10")
    T_cut = int(np.sum(dates_all <= cutoff))
    dates = dates_all[:T_cut]
    codes, tickers = mt["codes"].astype("<U6"), mt["tickers"].astype("<U9")
    amt_f = np.load(CACHE_DIR / "l50_px_amt.npz", allow_pickle=False)
    hub = {
        "dates": dates, "T": len(dates), "N": len(codes),
        "d2i": {str(d): i for i, d in enumerate(dates)},
        "c2m": {str(c): i for i, c in enumerate(codes)},
        "t2m": {str(t): i for i, t in enumerate(tickers)},
        "tickers": tickers, "codes": codes, "board_id": mt["board_id"],
        "ao": np.load(CACHE_DIR / "l50_px_ao.npz", allow_pickle=False)["ao"][:T_cut],
        "ah": np.load(CACHE_DIR / "l50_px_ah.npz", allow_pickle=False)["ah"][:T_cut],
        "al": np.load(CACHE_DIR / "l50_px_al.npz", allow_pickle=False)["al"][:T_cut],
        "ac_ff": np.load(CACHE_DIR / "l50_px_ac.npz", allow_pickle=False)["ac_ff"][:T_cut],
        "pac": np.load(CACHE_DIR / "l50_px_pac.npz", allow_pickle=False)["pac"][:T_cut],
        "amt_yi": amt_f["amt_yi"][:T_cut], "c300_c": amt_f["c300_c"][:T_cut],
        "ht": mt["ht"][:T_cut], "is_st": mt["is_st"][:T_cut], "is_zt": mt["is_zt"][:T_cut],
        "is_yizi": mt["is_yizi"][:T_cut], "is_dt": mt["is_dt"][:T_cut],
        "is_locked_dt": mt["is_locked_dt"][:T_cut],
        "buyable_open": mt["buyable_open"][:T_cut], "sellable_open": mt["sellable_open"][:T_cut],
    }
    amt_f.close(); mt.close()
    return hub

def _roll_mean_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def _roll_ext_1d(x: np.ndarray, w: int, is_max: bool = True) -> np.ndarray:
    s = pd.Series(x).rolling(w, min_periods=1)
    return (s.max() if is_max else s.min()).to_numpy(np.float32)


def compute_2020_warmed_technicals(px: dict[str, Any], target_ti: np.ndarray, target_jj: np.ndarray) -> dict[str, np.ndarray]:
    """Compute strictly causal 2020-warmed technicals aligned to `(target_ti, target_jj)`."""
    T, N = int(px["T"]), int(px["N"])
    t2j = px["t2m"]
    pre_dts_s: set[str] = set()
    pf0 = pq.ParquetFile(A_DAILY_PQ)
    for b in pf0.iter_batches(batch_size=300_000, columns=["date"]):
        d = b.to_pandas()["date"]
        d = d[(d >= pd.Timestamp("2020-01-01")) & (d <= pd.Timestamp("2020-12-31"))]
        if not d.empty:
            pre_dts_s.update(pd.to_datetime(d).dt.strftime("%Y-%m-%d").unique().tolist())
    del pf0
    pre_dts = sorted(pre_dts_s)
    Tp = len(pre_dts)
    pd2i = {d: i for i, d in enumerate(pre_dts)}

    p_ht = np.zeros((Tp, N), dtype=bool)
    p_ah = np.full((Tp, N), np.nan, dtype=np.float32)
    p_al = np.full((Tp, N), np.nan, dtype=np.float32)
    p_ac = np.full((Tp, N), np.nan, dtype=np.float32)
    p_amt = np.zeros((Tp, N), dtype=np.float32)
    t_lo, t_hi = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31")
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        pf = pq.ParquetFile(pq_p)
        for bi, batch in enumerate(pf.iter_batches(batch_size=100_000, columns=["date", "ticker", "high", "low", "close", "adj_close", "volume", "amount"])):
            b = batch.to_pandas(); del batch
            b = b[(b["date"] >= t_lo) & (b["date"] <= t_hi)]
            if b.empty:
                continue
            jj = b["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
            ti = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").map(pd2i).fillna(-1).to_numpy(np.int32)
            ok = (jj >= 0) & (ti >= 0)
            if not ok.any():
                continue
            b = b.loc[ok]; ti, jj = ti[ok], jj[ok]
            cl, ac, vl = b["close"].to_numpy(np.float32), b["adj_close"].to_numpy(np.float32), b["volume"].to_numpy(np.float32)
            ac_u = np.where(np.isfinite(ac) & (ac > 0), ac, cl)
            ok_p = np.isfinite(cl) & (cl > 0) & np.isfinite(vl) & (vl > 0) & np.isfinite(ac_u) & (ac_u > 0)
            if not ok_p.any():
                continue
            ti_p, jj_p = ti[ok_p], jj[ok_p]
            qr = ac_u[ok_p] / cl[ok_p]
            p_ht[ti_p, jj_p] = True
            p_ah[ti_p, jj_p] = (b["high"].to_numpy(np.float32)[ok_p] * qr).astype(np.float32)
            p_al[ti_p, jj_p] = (b["low"].to_numpy(np.float32)[ok_p] * qr).astype(np.float32)
            p_ac[ti_p, jj_p] = ac_u[ok_p].astype(np.float32)
            p_amt[ti_p, jj_p] = np.nan_to_num(b["amount"].to_numpy(np.float32)[ok_p], 0.0) / 1e8
            if bi % 4 == 3:
                pa.default_memory_pool().release_unused()
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()
    M = len(target_ti)
    out = {
        "ret3": np.zeros(M, dtype=np.float32), "pos60": np.full(M, 0.5, dtype=np.float32),
        "dd60": np.zeros(M, dtype=np.float32), "dd120": np.zeros(M, dtype=np.float32),
        "brk_180d": np.full(M, 0.5, dtype=np.float32), "ma_bull": np.zeros(M, dtype=np.int8),
        "ma20_gt_ma60": np.zeros(M, dtype=np.int8), "hr30": np.ones(M, dtype=np.float32),
        "amp20": np.zeros(M, dtype=np.float32), "clv": np.full(M, 0.5, dtype=np.float32),
        "upper_shadow": np.zeros(M, dtype=np.float32), "amt_vs_ma5": np.ones(M, dtype=np.float32),
        "amt_vs_ma20": np.ones(M, dtype=np.float32), "climax_mine": np.zeros(M, dtype=np.int8),
        "days_since_prev_zt": np.full(M, 999, dtype=np.int16),
    }
    by_j: dict[int, list[int]] = {}
    for ri, jv in enumerate(target_jj):
        by_j.setdefault(int(jv), []).append(ri)

    ht_f, zt_f, ah_f, al_f, ac_f, ao_f, amt_f = px["ht"], px["is_zt"], px["ah"], px["al"], px["ac_ff"], px["ao"], px["amt_yi"]
    for jv, r_list in by_j.items():
        r_idx = np.asarray(r_list, dtype=np.int32)
        ht_s = np.concatenate([p_ht[:, jv], ht_f[:, jv]])
        tr_pos = np.flatnonzero(ht_s)
        if not len(tr_pos):
            continue
        pos_map = np.full(Tp + T, -1, dtype=np.int32)
        pos_map[tr_pos] = np.arange(len(tr_pos), dtype=np.int32)
        k_arr = pos_map[Tp + target_ti[r_idx]]
        ok_k = k_arr >= 0
        if not ok_k.any():
            continue
        r_idx, k_arr = r_idx[ok_k], k_arr[ok_k]

        ac_all = np.concatenate([p_ac[:, jv], ac_f[:, jv]])[tr_pos]
        ah_all = np.concatenate([p_ah[:, jv], ah_f[:, jv]])[tr_pos]
        al_all = np.concatenate([p_al[:, jv], al_f[:, jv]])[tr_pos]
        ao_only = np.concatenate([p_ac[:, jv], ao_f[:, jv]])[tr_pos]
        amt_s = np.concatenate([p_amt[:, jv], amt_f[:, jv]])[tr_pos]
        zt_s = np.concatenate([np.zeros(Tp, dtype=bool), zt_f[:, jv]])[tr_pos]

        pac_s = np.concatenate([[ac_all[0]], ac_all[:-1]])
        amp_s = (ah_all - al_all) / np.maximum(pac_s, 1e-6)
        rng_s = ah_all - al_all
        clv_s = np.where(rng_s > 1e-6, (ac_all - al_all) / np.maximum(rng_s, 1e-6), 0.5)
        ush_s = np.where(rng_s > 1e-6, (ah_all - np.maximum(ao_only, ac_all)) / np.maximum(rng_s, 1e-6), 0.0)
        ma5, ma10, ma20, ma60 = _roll_mean_1d(ac_all, 5), _roll_mean_1d(ac_all, 10), _roll_mean_1d(ac_all, 20), _roll_mean_1d(ac_all, 60)
        hi30, lo30 = _roll_ext_1d(ah_all, 30, True), _roll_ext_1d(al_all, 30, False)
        hi60, lo60 = _roll_ext_1d(ah_all, 60, True), _roll_ext_1d(al_all, 60, False)
        hi120, hi180 = _roll_ext_1d(ah_all, 120, True), _roll_ext_1d(ah_all, 180, True)
        amt5, amt20, amp20 = _roll_mean_1d(amt_s, 5), _roll_mean_1d(amt_s, 20), _roll_mean_1d(amp_s, 20)

        prev_zt = np.full(len(ac_all), -999, dtype=np.int32)
        lz = -999
        for kk in range(len(ac_all)):
            prev_zt[kk] = lz
            if zt_s[kk]:
                lz = kk

        km1 = np.maximum(0, k_arr - 1)
        km3 = np.maximum(0, k_arr - 3)
        out["ret3"][r_idx] = (ac_all[k_arr] / np.maximum(ac_all[km3], 1e-6) - 1.0).astype(np.float32)
        out["pos60"][r_idx] = ((ac_all[km1] - lo60[km1]) / np.maximum(hi60[km1] - lo60[km1], 1e-6)).astype(np.float32)
        out["dd60"][r_idx] = (ac_all[k_arr] / np.maximum(hi60[k_arr], 1e-6) - 1.0).astype(np.float32)
        out["dd120"][r_idx] = (ac_all[k_arr] / np.maximum(hi120[k_arr], 1e-6) - 1.0).astype(np.float32)
        out["brk_180d"][r_idx] = (ac_all[k_arr] / np.maximum(hi180[k_arr], 1e-6)).astype(np.float32)
        out["ma_bull"][r_idx] = ((ma5[k_arr] > ma10[k_arr]) & (ma10[k_arr] > ma20[k_arr]) & (ma20[k_arr] > ma60[k_arr])).astype(np.int8)
        out["ma20_gt_ma60"][r_idx] = (ma20[k_arr] > ma60[k_arr]).astype(np.int8)
        out["hr30"][r_idx] = (hi30[k_arr] / np.maximum(lo30[k_arr], 1e-6)).astype(np.float32)
        out["amp20"][r_idx] = amp20[k_arr]
        out["clv"][r_idx] = clv_s[k_arr].astype(np.float32)
        out["upper_shadow"][r_idx] = np.clip(ush_s[k_arr], 0.0, 1.0).astype(np.float32)
        out["amt_vs_ma5"][r_idx] = (amt_s[k_arr] / np.maximum(amt5[k_arr], 0.05)).astype(np.float32)
        out["amt_vs_ma20"][r_idx] = (amt_s[k_arr] / np.maximum(amt20[k_arr], 0.05)).astype(np.float32)
        out["climax_mine"][r_idx] = ((amt_s[k_arr] >= 2.8 * np.maximum(amt20[k_arr], 0.05)) & (clv_s[k_arr] < 0.35) & (ac_all[k_arr] < ao_only[k_arr])).astype(np.int8)
        pzt = prev_zt[k_arr]
        out["days_since_prev_zt"][r_idx] = np.where(pzt >= 0, np.minimum(999, k_arr - pzt), 999).astype(np.int16)

    del p_ht, p_ah, p_al, p_ac, p_amt
    gc.collect()
    return out

def compute_exact_outcomes(px: dict[str, Any], target_ti: np.ndarray, target_jj: np.ndarray) -> dict[str, np.ndarray]:
    """Compute vectorized T+1 open gross/net30 returns, L4.1 exits, and 10d/15d MAE/MFE."""
    T, N = int(px["T"]), int(px["N"])
    ht, ao, ah, al, ac_ff = px["ht"], px["ao"], px["ah"], px["al"], px["ac_ff"]
    is_zt, buy_o, sell_o = px["is_zt"], px["buyable_open"], px["sellable_open"]
    c_buy, c_sell = calc_fee_rates(30.0)
    M = len(target_ti)

    next_sell_t = np.full((T, N), T - 1, dtype=np.int32)
    next_sell_px = np.nan_to_num(ac_ff[T - 1], nan=0.0)[None, :].repeat(T, axis=0).astype(np.float32)
    can_sell = ht & sell_o & np.isfinite(ao) & (ao > 0)
    for t in range(T - 2, -1, -1):
        m_s = can_sell[t]
        next_sell_t[t] = np.where(m_s, t, next_sell_t[t + 1])
        next_sell_px[t] = np.where(m_s, ao[t], next_sell_px[t + 1])

    ent_t = target_ti + 1
    in_b = ent_t < (T - 1)
    et_s = np.minimum(ent_t, T - 1)
    px_in = np.where(in_b, ao[et_s, target_jj], np.nan).astype(np.float64)
    ok_in = in_b & ht[et_s, target_jj] & buy_o[et_s, target_jj] & np.isfinite(px_in) & (px_in > 0)
    idx_ok = np.flatnonzero(ok_in)
    et_ok, jj_ok, pin_ok = ent_t[idx_ok], target_jj[idx_ok], px_in[idx_ok]

    out: dict[str, np.ndarray] = {}
    for h in (5, 8, 10, 15, 20):
        g_arr, n_arr = np.full(M, np.nan, dtype=np.float32), np.full(M, np.nan, dtype=np.float32)
        m_h = (et_ok + h) < T
        ix, et_h, j_h, p_h = idx_ok[m_h], et_ok[m_h], jj_ok[m_h], pin_ok[m_h]
        xt = np.minimum(et_h + h, T - 1)
        ex_px = next_sell_px[xt, j_h].astype(np.float64)
        valid_ex = np.isfinite(ex_px) & (ex_px > 0)
        g_arr[ix[valid_ex]] = (ex_px[valid_ex] / p_h[valid_ex] - 1.0).astype(np.float32)
        n_arr[ix[valid_ex]] = ((ex_px[valid_ex] * (1.0 - c_sell)) / (p_h[valid_ex] * (1.0 + c_buy)) - 1.0).astype(np.float32)
        out[f"fwd_open_{h}d_gross"] = g_arr
        out[f"fwd_open_{h}d_net30"] = n_arr

    # Exact vectorized L4.1/E0 exit (ZT-Ride 3d + MA5 Harvest 20%/9% + base hold H)
    ac_roll = np.where(ht & np.isfinite(ac_ff) & (ac_ff > 0), ac_ff, np.nan).astype(np.float32)
    ma5_e0 = pd.DataFrame(ac_roll).rolling(5, min_periods=3).mean().to_numpy(np.float32)
    for hb in (8, 10, 15, 20):
        g_arr = np.full(M, np.nan, dtype=np.float32)
        n_arr = np.full(M, np.nan, dtype=np.float32)
        d_arr = np.full(M, -1, dtype=np.int16)
        K = len(idx_ok)
        done = np.zeros(K, dtype=bool)
        pend = np.zeros(K, dtype=bool)
        last_ac = pin_ok.copy()
        pk = np.zeros(K, dtype=np.float64)
        ex_px_k = pin_ok.copy()
        ex_d_k = np.full(K, -1, dtype=np.int16)
        for step in range(hb + 4):
            act = ~done
            if not act.any():
                break
            ia = np.flatnonzero(act)
            t_cur = np.minimum(et_ok[ia] + step, T - 1)
            j_cur = jj_ok[ia]
            sell_hit = pend[ia] & can_sell[t_cur, j_cur]
            if sell_hit.any():
                is_ex = ia[sell_hit]
                ex_px_k[is_ex] = ao[t_cur[sell_hit], j_cur[sell_hit]]
                ex_d_k[is_ex] = np.int16(step)
                done[is_ex] = True
            rem = ia[~sell_hit]
            if not len(rem):
                continue
            t_r, j_r = np.minimum(et_ok[rem] + step, T - 1), jj_ok[rem]
            ht_r = ht[t_r, j_r] & np.isfinite(ac_ff[t_r, j_r]) & (ac_ff[t_r, j_r] > 0)
            last_ac[rem] = np.where(ht_r, ac_ff[t_r, j_r], last_ac[rem])
            eod = (t_r == (T - 1))
            if eod.any():
                ie = rem[eod]
                ex_px_k[ie] = last_ac[ie]
                ex_d_k[ie] = np.int16(step)
                done[ie] = True
            rem2 = rem[~eod]
            if not len(rem2):
                continue
            t2, j2 = np.minimum(et_ok[rem2] + step, T - 1), jj_ok[rem2]
            cr = last_ac[rem2] / pin_ok[rem2] - 1.0
            pk[rem2] = np.maximum(pk[rem2], cr)
            age = step + 1
            zt2 = is_zt[t2, j2]
            m5 = np.where(np.isfinite(ma5_e0[t2, j2]), ma5_e0[t2, j2], last_ac[rem2])
            harv = (~zt2) & (age >= 4) & (pk[rem2] >= 0.20) & (cr < pk[rem2] - 0.09) & (last_ac[rem2] < m5 * 0.998)
            trig = (~pend[rem2]) & (~(zt2 & (age < hb + 3))) & (harv | (age >= hb))
            pend[rem2[trig]] = True
        if (~done).any():
            il = np.flatnonzero(~done)
            tl = np.minimum(et_ok[il] + hb + 3, T - 1)
            ex_px_k[il] = next_sell_px[tl, jj_ok[il]]
            ex_d_k[il] = (next_sell_t[tl, jj_ok[il]] - et_ok[il]).astype(np.int16)
        g_arr[idx_ok] = (ex_px_k / pin_ok - 1.0).astype(np.float32)
        n_arr[idx_ok] = ((ex_px_k * (1.0 - c_sell)) / (pin_ok * (1.0 + c_buy)) - 1.0).astype(np.float32)
        d_arr[idx_ok] = ex_d_k
        out[f"fwd_l41exit_{hb}d_gross"] = g_arr
        out[f"fwd_l41exit_{hb}d_net30"] = n_arr
        out[f"fwd_l41exit_{hb}d_days"] = d_arr

    # Excursions (MAE 10d, MFE 10d, MFE 15d) from T+1 open
    mae10, mfe10, mfe15 = np.full(M, np.nan, dtype=np.float32), np.full(M, np.nan, dtype=np.float32), np.full(M, np.nan, dtype=np.float32)
    al_v = np.where(ht & np.isfinite(al) & (al > 0), al, np.nan).astype(np.float32)
    ah_v = np.where(ht & np.isfinite(ah) & (ah > 0), ah, np.nan).astype(np.float32)
    min10 = pd.DataFrame(al_v).iloc[::-1].rolling(10, min_periods=1).min().iloc[::-1].to_numpy(np.float32)
    max10 = pd.DataFrame(ah_v).iloc[::-1].rolling(10, min_periods=1).max().iloc[::-1].to_numpy(np.float32)
    max15 = pd.DataFrame(ah_v).iloc[::-1].rolling(15, min_periods=1).max().iloc[::-1].to_numpy(np.float32)
    mae10[idx_ok] = (np.where(np.isfinite(min10[et_ok, jj_ok]), min10[et_ok, jj_ok], pin_ok) / pin_ok - 1.0).astype(np.float32)
    mfe10[idx_ok] = (np.where(np.isfinite(max10[et_ok, jj_ok]), max10[et_ok, jj_ok], pin_ok) / pin_ok - 1.0).astype(np.float32)
    mfe15[idx_ok] = (np.where(np.isfinite(max15[et_ok, jj_ok]), max15[et_ok, jj_ok], pin_ok) / pin_ok - 1.0).astype(np.float32)
    out["fwd_mae_10d"], out["fwd_mfe_10d"], out["fwd_mfe_15d"] = mae10, mfe10, mfe15
    return out

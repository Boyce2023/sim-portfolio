#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m_px_hub.py — Causal (T,N) execution prices & warmed technicals (2021-01-04..cutoff)."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest"
CACHE_DIR = OUT_DIR / "_cache"
A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
IDX_S44_JSON = ROOT / "sim-portfolio/scripts/s44_index_klines_cache.json"


def _round2(x: np.ndarray) -> np.ndarray:
    return np.floor(x.astype(np.float64) * 100.0 + 0.5 + 1e-9) / 100.0


def calc_fee_rates(rt_bps: float = 30.0) -> tuple[float, float]:
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def _roll_mean_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def _roll_max_1d(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, min_periods=1).max().to_numpy(np.float32)


def _roll_min_1d(x: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(x).rolling(w, min_periods=1).min().to_numpy(np.float32)


def _roll_sum_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return (cs[hi] - cs[lo]).astype(np.float32)


def build_px_hub(cutoff: str = "2026-12-10", use_cache: bool = True) -> dict[str, Any]:
    """Build or load causal (T,N) execution hub (2021-01-04..cutoff) from a_daily + a_delisted_daily."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = cutoff.replace("-", "")
    meta_p = CACHE_DIR / f"m_px_meta_{tag}.npz"
    if use_cache and meta_p.exists():
        return load_px_hub(cutoff)

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"]
    t_lo, t_hi = pd.Timestamp("2020-01-02"), pd.Timestamp(cutoff)
    sh_sz = pc.ends_with(ds.field("ticker"), ".SH") | pc.ends_with(ds.field("ticker"), ".SZ")
    flt = (ds.field("date") >= t_lo) & (ds.field("date") <= t_hi) & sh_sz

    p_act = ds.dataset(A_DAILY_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
    p_act["dl"] = np.int8(0)
    parts = [p_act]
    if A_DELIST_PQ.exists():
        p_del = ds.dataset(A_DELIST_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
        if not p_del.empty:
            p_del["dl"] = np.int8(1)
            parts.append(p_del)
    raw = pd.concat(parts, ignore_index=True)
    del parts, p_act
    raw["c6"] = raw["ticker"].astype(str).str[:6]
    raw = raw[raw["c6"].str.startswith(("00", "30", "60", "688", "689"))].copy()
    raw["ds"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw["has_vol"] = (pd.to_numeric(raw["volume"], errors="coerce").fillna(0.0) > 0).astype(np.int8)
    raw = raw.sort_values(["ticker", "ds", "has_vol", "dl"], ascending=[True, True, False, True], kind="mergesort")
    raw = raw.drop_duplicates(["ticker", "ds"], keep="first").reset_index(drop=True)

    cal_full = sorted(raw.loc[(raw["ds"] >= "2021-01-04") & (raw["has_vol"] == 1), "ds"].unique().tolist())
    cal_pre = sorted(raw.loc[raw["ds"] < "2021-01-04", "ds"].unique().tolist())
    cal_all = cal_pre + cal_full
    codes = sorted(raw["c6"].unique().tolist())
    tickers = [f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in codes]
    d2i_all = {d: i for i, d in enumerate(cal_all)}
    c2j = {c: j for j, c in enumerate(codes)}
    T_all, N, off = len(cal_all), len(codes), len(cal_pre)

    ti = raw["ds"].map(d2i_all).fillna(-1).to_numpy(np.int32)
    jj = raw["c6"].map(c2j).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (jj >= 0)
    ti, jj = ti[ok], jj[ok]
    op = pd.to_numeric(raw["open"], errors="coerce").to_numpy(np.float64)[ok]
    hi = pd.to_numeric(raw["high"], errors="coerce").to_numpy(np.float64)[ok]
    lo = pd.to_numeric(raw["low"], errors="coerce").to_numpy(np.float64)[ok]
    cl = pd.to_numeric(raw["close"], errors="coerce").to_numpy(np.float64)[ok]
    ac = pd.to_numeric(raw["adj_close"], errors="coerce").to_numpy(np.float64)[ok]
    vl = pd.to_numeric(raw["volume"], errors="coerce").fillna(0.0).to_numpy(np.float64)[ok]
    am = pd.to_numeric(raw["amount"], errors="coerce").fillna(0.0).to_numpy(np.float64)[ok]
    qf = pd.to_numeric(raw["qfq_factor"], errors="coerce").to_numpy(np.float64)[ok]
    del raw

    ht_all = np.zeros((T_all, N), dtype=bool)
    ao_all = np.full((T_all, N), np.nan, dtype=np.float32)
    ah_all = np.full((T_all, N), np.nan, dtype=np.float32)
    al_all = np.full((T_all, N), np.nan, dtype=np.float32)
    ac_all = np.full((T_all, N), np.nan, dtype=np.float32)
    cl_raw_all = np.full((T_all, N), np.nan, dtype=np.float32)
    hi_raw_all = np.full((T_all, N), np.nan, dtype=np.float32)
    lo_raw_all = np.full((T_all, N), np.nan, dtype=np.float32)
    qf_all = np.ones((T_all, N), dtype=np.float32)
    amt_all = np.zeros((T_all, N), dtype=np.float32)

    ok_p = np.isfinite(cl) & (cl > 0) & np.isfinite(op) & (op > 0) & np.isfinite(vl) & (vl > 0)
    ac_u = np.where(np.isfinite(ac) & (ac > 0), ac, cl)
    qr = np.where(ok_p & (cl > 0), ac_u / cl, np.nan)
    tp, jp = ti[ok_p], jj[ok_p]
    ht_all[tp, jp] = True
    ao_all[tp, jp] = (op[ok_p] * qr[ok_p]).astype(np.float32)
    ah_all[tp, jp] = (hi[ok_p] * qr[ok_p]).astype(np.float32)
    al_all[tp, jp] = (lo[ok_p] * qr[ok_p]).astype(np.float32)
    ac_all[tp, jp] = ac_u[ok_p].astype(np.float32)
    cl_raw_all[tp, jp] = cl[ok_p].astype(np.float32)
    hi_raw_all[tp, jp] = hi[ok_p].astype(np.float32)
    lo_raw_all[tp, jp] = lo[ok_p].astype(np.float32)
    qf_all[tp, jp] = np.where(np.isfinite(qf[ok_p]) & (qf[ok_p] > 0), qf[ok_p], 1.0 / np.maximum(qr[ok_p], 1e-6)).astype(np.float32)
    amt_all[tp, jp] = (np.nan_to_num(am[ok_p], 0.0) / 1e8).astype(np.float32)

    ac_ff_all = pd.DataFrame(ac_all).ffill().to_numpy(np.float32)
    pac_all = np.full((T_all, N), np.nan, dtype=np.float32)
    pac_all[1:] = ac_ff_all[:-1]

    sf_st = pd.read_parquet(STOCK_PQ, columns=["date", "code6", "is_st"], filters=[("date", "<=", cutoff)])
    sf_st["ds"] = sf_st["date"].astype(str).str[:10]
    sf_st["c6"] = sf_st["code6"].astype(str).str.zfill(6)
    ti_s = sf_st["ds"].map(d2i_all).fillna(-1).to_numpy(np.int32)
    jj_s = sf_st["c6"].map(c2j).fillna(-1).to_numpy(np.int32)
    ok_s = (ti_s >= 0) & (jj_s >= 0)
    st_mat = np.full((T_all, N), np.nan, dtype=np.float32)
    st_mat[ti_s[ok_s], jj_s[ok_s]] = sf_st.loc[ok_s, "is_st"].fillna(False).to_numpy(np.float32)
    del sf_st
    is_st_all = pd.DataFrame(st_mat).ffill().fillna(0.0).to_numpy(np.float32) > 0.5
    del st_mat

    cal_arr_all = np.array(cal_all, dtype="<U10")
    board_id = np.array([3 if c.startswith(("688", "689")) else (2 if c.startswith(("300", "301")) else 1) for c in codes], dtype=np.int8)
    is_cyb = (board_id == 2)[None, :]
    is_star = (board_id == 3)[None, :]
    is20_all = is_star | (is_cyb & (cal_arr_all >= "2020-08-24")[:, None])
    date_lt_260706 = (cal_arr_all < "2026-07-06")[:, None]
    lim_all = np.where(is_st_all, np.where(is20_all, 0.20, np.where(date_lt_260706, 0.05, 0.10)), np.where(is20_all, 0.20, 0.10)).astype(np.float64)

    ref_pc_all = pac_all.astype(np.float64) * qf_all.astype(np.float64)
    zt_px_all = _round2(ref_pc_all * (1.0 + lim_all))
    dt_px_all = _round2(ref_pc_all * (1.0 - lim_all))
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret_all = np.where(pac_all > 0, ao_all.astype(np.float64) / pac_all.astype(np.float64) - 1.0, np.nan)
    eq_hl_all = np.abs(hi_raw_all.astype(np.float64) - lo_raw_all.astype(np.float64)) <= np.maximum(hi_raw_all.astype(np.float64) * 1e-4, 1e-4)

    is_zt_all = ht_all & np.isfinite(zt_px_all) & (cl_raw_all >= zt_px_all - 0.005)
    is_dt_all = ht_all & np.isfinite(dt_px_all) & (cl_raw_all <= dt_px_all + 0.005)
    is_yizi_all = is_zt_all & eq_hl_all
    is_locked_dt_all = is_dt_all & (hi_raw_all <= dt_px_all + 0.005)
    ydt_open_all = eq_hl_all & (op_ret_all <= -lim_all + 0.0025)
    zto_open_all = np.where(is20_all, op_ret_all >= 0.195, op_ret_all >= 0.095) | (np.isfinite(zt_px_all) & (op_ret_all >= lim_all - 0.0025))
    buyable_open_all = ht_all & (~is_st_all) & (~is_yizi_all) & (~zto_open_all) & np.isfinite(ao_all) & (ao_all > 0)
    sellable_open_all = ht_all & (~ydt_open_all) & np.isfinite(ao_all) & (ao_all > 0) & np.isfinite(dt_px_all) & (op_ret_all > -lim_all + 0.0025)

    cal = cal_arr_all[off:]
    T = len(cal)
    idx_j = json.loads(IDX_S44_JSON.read_text(encoding="utf-8")).get("sh000300", {})
    c300_s = pd.Series({str(k)[:10]: float(v) for k, v in idx_j.items() if str(k)[:10] <= cutoff})
    c300_c = c300_s.reindex(cal_full).ffill().bfill().to_numpy(np.float64)

    # Compute causal 2020-warmed technicals strictly along trading days (ht_all)
    T_slice = T
    tech_keys = (
        "dist_ma5", "dist_ma10", "dist_ma20", "dist_ma60", "ma_bull", "ma20_gt_ma60",
        "dd_20", "dd_60", "dd_120", "brk_120d", "brk_180d", "pos60", "days_since_hi20",
        "amt_vs_ma5", "amt_vs_ma20", "prev_avm20", "amt_vs_pk20", "ret1", "ret3", "ret20", "ret30",
        "max_ret20_in_25d", "zt_cnt_20d", "max_zt20_in_25d", "prev_is_zt", "prev_ret1", "clv", "upper_shadow",
    )
    tech = {k: np.full((T_slice, N), np.nan, dtype=np.float32) for k in tech_keys}
    from numpy.lib.stride_tricks import sliding_window_view

    for j in range(N):
        tr_pos = np.flatnonzero(ht_all[:, j])
        if not len(tr_pos):
            continue
        ac_s = ac_all[tr_pos, j].astype(np.float64)
        ah_s = ah_all[tr_pos, j].astype(np.float64)
        al_s = al_all[tr_pos, j].astype(np.float64)
        ao_s = ao_all[tr_pos, j].astype(np.float64)
        am_s = amt_all[tr_pos, j].astype(np.float64)
        zt_s = is_zt_all[tr_pos, j].astype(np.float64)
        L = len(tr_pos)

        pac_s = np.concatenate([[ac_s[0]], ac_s[:-1]])
        r1_s = ac_s / np.maximum(pac_s, 1e-6) - 1.0
        r1_s[0] = 0.0
        r3_s = np.concatenate([np.zeros(min(3, L)), ac_s[3:] / np.maximum(ac_s[:-3], 1e-6) - 1.0]) if L > 3 else np.zeros(L)
        r20_s = np.concatenate([np.full(min(20, L), np.nan), ac_s[20:] / np.maximum(ac_s[:-20], 1e-6) - 1.0]) if L > 20 else np.full(L, np.nan)
        r30_s = np.concatenate([np.full(min(30, L), np.nan), ac_s[30:] / np.maximum(ac_s[:-30], 1e-6) - 1.0]) if L > 30 else np.full(L, np.nan)

        ma5 = _roll_mean_1d(ac_s, 5)
        ma10 = _roll_mean_1d(ac_s, 10)
        ma20 = _roll_mean_1d(ac_s, 20)
        ma60 = _roll_mean_1d(ac_s, 60)
        hi20 = _roll_max_1d(ah_s, 20)
        hi60 = _roll_max_1d(ah_s, 60)
        lo60 = _roll_min_1d(al_s, 60)
        hi120 = _roll_max_1d(ah_s, 120)
        hi180 = _roll_max_1d(ah_s, 180)
        am5 = np.maximum(_roll_mean_1d(am_s, 5), 0.05)
        am20 = np.maximum(_roll_mean_1d(am_s, 20), 0.05)
        avm5_s = am_s / am5
        avm20_s = am_s / am20
        pavm20_s = np.concatenate([[np.nan], avm20_s[:-1]])
        pr1_s = np.concatenate([[np.nan], r1_s[:-1]])
        pzt_s = np.concatenate([[0.0], zt_s[:-1]])

        # Days since 20d high & prev 20d peak amount
        pad_hi = np.concatenate([np.full(19, -1e9), ah_s])
        win_hi = sliding_window_view(pad_hi, 20)
        d_hi20 = np.argmax(win_hi[:, ::-1], axis=1).astype(np.float32)
        pad_am = np.concatenate([np.zeros(20), am_s[:-1]]) if L > 1 else np.zeros(20)
        am_pk_prev20 = np.maximum(np.max(sliding_window_view(pad_am, 20), axis=1), 0.05) if L > 0 else np.ones(0)
        avpk20_s = am_s / am_pk_prev20

        zt20_s = _roll_sum_1d(zt_s, 20)
        mr20_25 = _roll_max_1d(np.nan_to_num(r20_s, nan=-9.0), 25)
        mzt20_25 = _roll_max_1d(zt20_s, 25)

        rng_s = ah_s - al_s
        clv_s = np.where(rng_s > 1e-6, (ac_s - al_s) / np.maximum(rng_s, 1e-6), 0.5)
        ush_s = np.where(rng_s > 1e-6, (ah_s - np.maximum(ao_s, ac_s)) / np.maximum(rng_s, 1e-6), 0.0)
        ac_lag1 = np.concatenate([[ac_s[0]], ac_s[:-1]])
        hi60_l1 = np.concatenate([[hi60[0]], hi60[:-1]])
        lo60_l1 = np.concatenate([[lo60[0]], lo60[:-1]])
        pos60_s = (ac_lag1 - lo60_l1) / np.maximum(hi60_l1 - lo60_l1, 1e-6)

        m_post = tr_pos >= off
        if not m_post.any():
            continue
        ti_p = tr_pos[m_post] - off
        tech["dist_ma5"][ti_p, j] = (ac_s[m_post] / np.maximum(ma5[m_post], 1e-6) - 1.0).astype(np.float32)
        tech["dist_ma10"][ti_p, j] = (ac_s[m_post] / np.maximum(ma10[m_post], 1e-6) - 1.0).astype(np.float32)
        tech["dist_ma20"][ti_p, j] = (ac_s[m_post] / np.maximum(ma20[m_post], 1e-6) - 1.0).astype(np.float32)
        tech["dist_ma60"][ti_p, j] = (ac_s[m_post] / np.maximum(ma60[m_post], 1e-6) - 1.0).astype(np.float32)
        tech["ma_bull"][ti_p, j] = ((ma5[m_post] > ma10[m_post]) & (ma10[m_post] > ma20[m_post]) & (ma20[m_post] > ma60[m_post])).astype(np.float32)
        tech["ma20_gt_ma60"][ti_p, j] = (ma20[m_post] > ma60[m_post]).astype(np.float32)
        tech["dd_20"][ti_p, j] = (ac_s[m_post] / np.maximum(hi20[m_post], 1e-6) - 1.0).astype(np.float32)
        tech["dd_60"][ti_p, j] = (ac_s[m_post] / np.maximum(hi60[m_post], 1e-6) - 1.0).astype(np.float32)
        tech["dd_120"][ti_p, j] = (ac_s[m_post] / np.maximum(hi120[m_post], 1e-6) - 1.0).astype(np.float32)
        tech["brk_120d"][ti_p, j] = (ac_s[m_post] / np.maximum(hi120[m_post], 1e-6)).astype(np.float32)
        tech["brk_180d"][ti_p, j] = (ac_s[m_post] / np.maximum(hi180[m_post], 1e-6)).astype(np.float32)
        tech["pos60"][ti_p, j] = pos60_s[m_post].astype(np.float32)
        tech["days_since_hi20"][ti_p, j] = d_hi20[m_post]
        tech["amt_vs_ma5"][ti_p, j] = avm5_s[m_post].astype(np.float32)
        tech["amt_vs_ma20"][ti_p, j] = avm20_s[m_post].astype(np.float32)
        tech["prev_avm20"][ti_p, j] = pavm20_s[m_post].astype(np.float32)
        tech["amt_vs_pk20"][ti_p, j] = avpk20_s[m_post].astype(np.float32)
        tech["ret1"][ti_p, j] = r1_s[m_post].astype(np.float32)
        tech["ret3"][ti_p, j] = r3_s[m_post].astype(np.float32)
        tech["ret20"][ti_p, j] = r20_s[m_post].astype(np.float32)
        tech["ret30"][ti_p, j] = r30_s[m_post].astype(np.float32)
        tech["max_ret20_in_25d"][ti_p, j] = np.where(mr20_25[m_post] > -8.0, mr20_25[m_post], np.nan).astype(np.float32)
        tech["zt_cnt_20d"][ti_p, j] = zt20_s[m_post]
        tech["max_zt20_in_25d"][ti_p, j] = mzt20_25[m_post]
        tech["prev_is_zt"][ti_p, j] = pzt_s[m_post].astype(np.float32)
        tech["prev_ret1"][ti_p, j] = pr1_s[m_post].astype(np.float32)
        tech["clv"][ti_p, j] = clv_s[m_post].astype(np.float32)
        tech["upper_shadow"][ti_p, j] = np.clip(ush_s[m_post], 0.0, 1.0).astype(np.float32)

    ht, ao, ah, al = ht_all[off:], ao_all[off:], ah_all[off:], al_all[off:]
    ac_ff, pac, amt_yi = ac_ff_all[off:], pac_all[off:], amt_all[off:]
    is_st, is_zt, is_yizi = is_st_all[off:], is_zt_all[off:], is_yizi_all[off:]
    is_dt, is_locked_dt = is_dt_all[off:], is_locked_dt_all[off:]
    buyable_open, sellable_open = buyable_open_all[off:], sellable_open_all[off:]
    op_ret = op_ret_all[off:].astype(np.float32)

    if use_cache:
        np.savez_compressed(CACHE_DIR / f"m_px_ao_{tag}.npz", ao=ao, ah=ah, al=al)
        np.savez_compressed(CACHE_DIR / f"m_px_ac_{tag}.npz", ac_ff=ac_ff, pac=pac, amt_yi=amt_yi)
        np.savez_compressed(
            CACHE_DIR / f"m_px_meta_{tag}.npz",
            dates=cal, tickers=np.array(tickers, dtype="<U9"), codes=np.array(codes, dtype="<U6"),
            board_id=board_id, c300_c=c300_c, ht=ht, is_st=is_st,
            is_zt=is_zt, is_yizi=is_yizi, is_dt=is_dt, is_locked_dt=is_locked_dt,
            buyable_open=buyable_open, sellable_open=sellable_open, op_ret=op_ret,
        )
        np.savez_compressed(CACHE_DIR / f"m_px_tech_{tag}.npz", **tech)
    del ht_all, ao_all, ah_all, al_all, ac_all, ac_ff_all, pac_all, amt_all, is_st_all, cl_raw_all, hi_raw_all, lo_raw_all, qf_all
    gc.collect()
    return {
        "dates": cal, "T": T, "N": N,
        "d2i": {str(d): i for i, d in enumerate(cal)}, "c2m": c2j, "t2m": {t: i for i, t in enumerate(tickers)},
        "codes": np.array(codes, dtype="<U6"), "tickers": np.array(tickers, dtype="<U9"),
        "board_id": board_id, "ao": ao, "ah": ah, "al": al, "ac_ff": ac_ff, "pac": pac,
        "amt_yi": amt_yi, "c300_c": c300_c, "ht": ht, "is_st": is_st,
        "is_zt": is_zt, "is_yizi": is_yizi, "is_dt": is_dt, "is_locked_dt": is_locked_dt,
        "buyable_open": buyable_open, "sellable_open": sellable_open, "op_ret": op_ret,
        "tech": tech,
    }


def load_px_hub(cutoff: str = "2026-12-10", with_tech: bool = True) -> dict[str, Any]:
    tag = cutoff.replace("-", "")
    mt = np.load(CACHE_DIR / f"m_px_meta_{tag}.npz", allow_pickle=False)
    ac_f = np.load(CACHE_DIR / f"m_px_ac_{tag}.npz", allow_pickle=False)
    ao_f = np.load(CACHE_DIR / f"m_px_ao_{tag}.npz", allow_pickle=False)
    dates, codes, tickers = mt["dates"].astype("<U10"), mt["codes"].astype("<U6"), mt["tickers"].astype("<U9")
    out: dict[str, Any] = {
        "dates": dates, "T": len(dates), "N": len(codes),
        "d2i": {str(d): i for i, d in enumerate(dates)},
        "c2m": {str(c): i for i, c in enumerate(codes)},
        "t2m": {str(t): i for i, t in enumerate(tickers)},
        "codes": codes, "tickers": tickers, "board_id": mt["board_id"],
        "ao": ao_f["ao"], "ah": ao_f["ah"], "al": ao_f["al"],
        "ac_ff": ac_f["ac_ff"], "pac": ac_f["pac"], "amt_yi": ac_f["amt_yi"],
        "c300_c": mt["c300_c"], "ht": mt["ht"], "is_st": mt["is_st"],
        "is_zt": mt["is_zt"], "is_yizi": mt["is_yizi"], "is_dt": mt["is_dt"],
        "is_locked_dt": mt["is_locked_dt"], "buyable_open": mt["buyable_open"],
        "sellable_open": mt["sellable_open"], "op_ret": mt["op_ret"],
    }
    mt.close(); ac_f.close(); ao_f.close()
    if with_tech:
        tf = np.load(CACHE_DIR / f"m_px_tech_{tag}.npz", allow_pickle=False)
        out["tech"] = {k: tf[k] for k in tf.files}
        tf.close()
    return out

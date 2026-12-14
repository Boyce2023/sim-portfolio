#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD067 L6_INST: Ground-Up Institutional-Priced Track Engine."""
from __future__ import annotations

import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
sys.dont_write_bytecode = True

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FS_DIR = DATA_DIR / "feature_store"
MM_DIR = DATA_DIR / "mainline_master"
RD064_DIR = ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = ROOT / "sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
for _p in (str(L50_DIR), str(RD064_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
from l50_px_builder import _round2, calc_fee_rates  # noqa: E402

IS_LO = "2021-01-04"
TRUNC_CUT = "2024-12-31"
DEV_CUT = "2025-12-31"
FULL_END = "2026-12-11"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
WINDOWS = [
    ("DEV25", IS_LO, DEV_CUT),
    ("NEAR3Y", "2023-12-01", FULL_END),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("26_07", "2026-07-01", "2026-07-31"),
    ("26_0812", "2026-08-01", FULL_END),
    ("OOS26", "2026-01-01", FULL_END),
    ("FULL", IS_LO, FULL_END),
]
FORBIDDEN_COLS = {
    "pe", "ps", "pb", "roe", "roa", "gross_margin", "net_margin",
    "pe_ttm", "fwd_pe", "fwd_ps", "pb_mrq", "target_price", "rating",
    "eps_pred", "pe_pred", "dividend_yield", "valuation", "low_vol",
    "vol_20d", "volatility_20d", "beta", "ev_ebitda", "peg", "fund_cnt_qoq",
}
BENCH_5 = [
    ("688361", "中科飞测"), ("688629", "华丰科技"),
    ("002916", "深南电路"), ("300502", "新易盛"), ("000426", "兴业银锡"),
]


def _is_bj(code: Any) -> bool:
    s = str(code).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def _to_days(vals: Any) -> np.ndarray:
    s = pd.to_datetime(pd.Series(vals).astype(str).str[:10], errors="coerce")
    ns = s.to_numpy(dtype="datetime64[ns]").view("int64")
    return np.where(s.isna().to_numpy(), -999999, ns // 86_400_000_000_000).astype(np.int32)


def load_px_causal(cutoff: str = FULL_END) -> dict[str, Any]:
    """Load active+delisted execution px strictly <= cutoff (extending past 2026-12-08 if needed)."""
    px = ref._get_px(min(cutoff, "2026-12-08"))
    if cutoff <= str(px["dates"][-1]):
        assert not any(_is_bj(t) for t in px["tickers"]), "ZERO .BJ VIOLATION"
        return px
    last_d = str(px["dates"][-1])
    ad = pd.read_parquet(
        DATA_DIR / "cn_hk_price_db/a_daily.parquet",
        columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"],
        filters=[("date", ">", pd.Timestamp(last_d)), ("date", "<=", pd.Timestamp(cutoff))],
    )
    ad = ad[~ad["ticker"].astype(str).map(_is_bj)].copy()
    if ad.empty:
        return px
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ext_dates = sorted(ad["ds"].unique().tolist())
    sf = pd.read_parquet(
        FS_DIR / "stock_flow_chip_pit.parquet",
        columns=["date", "code6", "is_st", "mkt"],
        filters=[("date", ">", last_d), ("date", "<=", cutoff)],
    )
    sf = sf[sf["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    sf["ds"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    T0, N0, Te = int(px["T"]), int(px["N"]), len(ext_dates)
    T = T0 + Te
    cal = np.array(list(px["dates"]) + ext_dates, dtype="<U10")
    base_codes = set(px["codes"].tolist())
    extra_c = sorted({c for c in sf["code6"].unique() if c not in base_codes and not _is_bj(c)})
    codes = np.array(list(px["codes"]) + extra_c, dtype="<U6")
    tickers = np.array(list(px["tickers"]) + [f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in extra_c], dtype="<U9")
    N = len(codes)
    d2i, c2m, t2m = {str(d): i for i, d in enumerate(cal)}, {str(c): j for j, c in enumerate(codes)}, {str(tk): j for j, tk in enumerate(tickers)}
    board_id = np.array([3 if c.startswith(("688", "689")) else (2 if c.startswith(("300", "301")) else 1) for c in codes], dtype=np.int8)
    board_id[:N0] = px["board_id"]
    out: dict[str, Any] = {"dates": cal, "T": T, "N": N, "d2i": d2i, "c2m": c2m, "t2m": t2m, "tickers": tickers, "codes": codes, "board_id": board_id}
    for k, fill in [("ao", np.nan), ("ah", np.nan), ("al", np.nan), ("ac_ff", np.nan), ("pac", np.nan), ("amt_yi", 0.0)]:
        arr = np.full((T, N), fill, dtype=np.float32)
        arr[:T0, :N0] = px[k]
        out[k] = arr
    for k in ("ht", "is_st", "is_zt", "is_yizi", "is_dt", "is_locked_dt", "buyable_open", "sellable_open"):
        arr = np.zeros((T, N), dtype=bool)
        arr[:T0, :N0] = px[k]
        out[k] = arr
    sf["ti"], sf["jj"] = sf["ds"].map(d2i).fillna(-1).to_numpy(np.int32), sf["code6"].map(c2m).fillna(-1).to_numpy(np.int32)
    ok_s = (sf["ti"] >= T0) & (sf["jj"] >= 0)
    out["is_st"][sf.loc[ok_s, "ti"].to_numpy(), sf.loc[ok_s, "jj"].to_numpy()] = sf.loc[ok_s, "is_st"].fillna(False).to_numpy(bool)
    ad["ti"], ad["jj"] = ad["ds"].map(d2i).fillna(-1).to_numpy(np.int32), ad["ticker"].astype(str).map(t2m).fillna(-1).to_numpy(np.int32)
    ad = ad[(ad["ti"] >= T0) & (ad["jj"] >= 0)]
    ti, jj = ad["ti"].to_numpy(np.int32), ad["jj"].to_numpy(np.int32)
    cl_v, op_v, hi_v, lo_v = ad["close"].to_numpy(np.float32), ad["open"].to_numpy(np.float32), ad["high"].to_numpy(np.float32), ad["low"].to_numpy(np.float32)
    vl_v, ac_v, qf_v, am_v = ad["volume"].to_numpy(np.float32), ad["adj_close"].to_numpy(np.float32), ad["qfq_factor"].to_numpy(np.float32), ad["amount"].to_numpy(np.float32)
    ok_p = np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(op_v) & (op_v > 0) & np.isfinite(vl_v) & (vl_v > 0)
    ac_u = np.where(np.isfinite(ac_v) & (ac_v > 0), ac_v, cl_v).astype(np.float32)
    qr = np.where(ok_p & (cl_v > 0), ac_u / cl_v, np.nan).astype(np.float32)
    ti_p, jj_p = ti[ok_p], jj[ok_p]
    out["ht"][ti_p, jj_p] = True
    out["ao"][ti_p, jj_p], out["ah"][ti_p, jj_p], out["al"][ti_p, jj_p] = (op_v[ok_p] * qr[ok_p]).astype(np.float32), (hi_v[ok_p] * qr[ok_p]).astype(np.float32), (lo_v[ok_p] * qr[ok_p]).astype(np.float32)
    out["ac_ff"][ti_p, jj_p], out["amt_yi"][ti_p, jj_p] = ac_u[ok_p], np.nan_to_num(am_v[ok_p], 0.0) / 1e8
    for t in range(T0, T):
        m_na = np.isnan(out["ac_ff"][t]) & np.isfinite(out["ac_ff"][t - 1])
        if m_na.any():
            out["ac_ff"][t, m_na] = out["ac_ff"][t - 1, m_na]
    out["pac"][T0:T] = out["ac_ff"][T0 - 1 : T - 1]
    eq_hl = np.abs(hi_v[ok_p] - lo_v[ok_p]) <= np.maximum(hi_v[ok_p] * 1e-4, 1e-4)
    qf_e = np.where(np.isfinite(qf_v[ok_p]) & (qf_v[ok_p] > 0), qf_v[ok_p], 1.0 / np.maximum(qr[ok_p], 1e-6))
    lim_e = np.where(board_id[jj_p] >= 2, 0.20, 0.10).astype(np.float32)
    ref_pc = (out["pac"][ti_p, jj_p] * qf_e).astype(np.float32)
    zt_px, dt_px = _round2(ref_pc * (1.0 + lim_e)).astype(np.float32), _round2(ref_pc * (1.0 - lim_e)).astype(np.float32)
    op_ret = np.where(out["pac"][ti_p, jj_p] > 0, out["ao"][ti_p, jj_p] / out["pac"][ti_p, jj_p] - 1.0, np.nan).astype(np.float32)
    zt_e, dt_e = np.isfinite(zt_px) & (cl_v[ok_p] >= zt_px - 0.005), np.isfinite(dt_px) & (cl_v[ok_p] <= dt_px + 0.005)
    yz_e, ydt_e, zto_e = eq_hl & zt_e, eq_hl & (op_ret <= -lim_e + 0.0025), np.isfinite(zt_px) & (op_ret >= lim_e - 0.0025)
    out["is_zt"][ti_p, jj_p], out["is_dt"][ti_p, jj_p], out["is_yizi"][ti_p, jj_p] = zt_e, dt_e, yz_e
    out["is_locked_dt"][ti_p, jj_p] = dt_e & (hi_v[ok_p] <= dt_px + 0.005)
    out["buyable_open"][ti_p, jj_p] = (~out["is_st"][ti_p, jj_p]) & (~yz_e) & (~zto_e) & np.isfinite(out["ao"][ti_p, jj_p]) & (out["ao"][ti_p, jj_p] > 0)
    out["sellable_open"][ti_p, jj_p] = (~ydt_e) & np.isfinite(out["ao"][ti_p, jj_p]) & (out["ao"][ti_p, jj_p] > 0) & np.isfinite(dt_px) & (op_ret > -lim_e + 0.0025)
    j_c3 = json.loads((DATA_DIR / "rd049_index_kline_cache.json").read_text(encoding="utf-8")).get("sh000300", {})
    out["c300_c"] = np.concatenate([px["c300_c"], pd.Series({str(k)[:10]: float(v) for k, v in j_c3.items()}).reindex(cal[T0:]).ffill().bfill().to_numpy(np.float64)])
    assert not any(_is_bj(t) for t in out["tickers"]), "ZERO .BJ VIOLATION"
    return out


def compute_causal_mkt_context(px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Compute strictly causal market turnover, ew_r5, ew_dd20, ew_abv20 from px[:i1+1]."""
    cal = px["dates"]
    i1 = int(np.searchsorted(cal, cutoff, side="right")) - 1
    ht = px["ht"][: i1 + 1]
    is_st = px["is_st"][: i1 + 1]
    ac = np.where(ht & (px["ac_ff"][: i1 + 1] > 0), px["ac_ff"][: i1 + 1].astype(np.float64), np.nan)
    pac = np.where(ht & (px["pac"][: i1 + 1] > 0), px["pac"][: i1 + 1].astype(np.float64), np.nan)
    ret1 = np.where(ht & np.isfinite(ac) & np.isfinite(pac) & (pac > 0), ac / pac - 1.0, np.nan)
    valid_r = (~is_st) & np.isfinite(ret1)
    cnt_r = np.sum(valid_r, axis=1)
    ew_r1 = np.where(cnt_r > 0, np.nansum(np.where(valid_r, ret1, 0.0), axis=1) / np.maximum(cnt_r, 1), 0.0)
    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_r5 = np.zeros(len(ew_r1), dtype=np.float64)
    ew_r5[5:] = ew_idx[5:] / ew_idx[:-5] - 1.0
    ew_pk20 = pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy(np.float64)
    ew_dd20 = ew_idx / np.maximum(ew_pk20, 1e-9) - 1.0

    T, M = ac.shape
    act = ht & (px["ac_ff"][: i1 + 1] > 0)
    cs = np.cumsum(np.where(act, ac, 0.0), axis=0)
    cnt = np.cumsum(act.astype(np.int32), axis=0)
    cs_p = np.vstack([np.zeros((1, M), dtype=np.float64), cs[:-20]])
    cnt_p = np.vstack([np.zeros((1, M), dtype=np.int32), cnt[:-20]])
    w_cnt = cnt[19:] - cnt_p
    ma20 = np.full((T, M), np.nan, dtype=np.float64)
    ma20[19:] = np.where((w_cnt >= 15) & act[19:], (cs[19:] - cs_p) / np.maximum(w_cnt, 1), np.nan)
    vm = np.isfinite(ma20) & (~is_st)
    ew_abv20 = np.where(np.sum(vm, axis=1) > 0, np.sum(np.where(vm & (ac > ma20), 1.0, 0.0), axis=1) / np.maximum(np.sum(vm, axis=1), 1), 0.5)

    mr = pd.read_parquet(
        FS_DIR / "mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"],
        filters=[("trade_date", "<=", cutoff)],
    ).drop_duplicates("trade_date")
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    mr_map = dict(zip(mr["trade_date"], pd.to_numeric(mr["mkt_amt_yi"], errors="coerce")))
    px_amt = np.where(ht & (~is_st), px["amt_yi"][: i1 + 1], 0.0).sum(axis=1, dtype=np.float64)
    mkt_amt = np.array([mr_map.get(str(d), float(px_amt[i])) if np.isfinite(mr_map.get(str(d), np.nan)) else float(px_amt[i]) for i, d in enumerate(cal[: i1 + 1])], dtype=np.float64)
    return {"i1_cut": i1, "mkt_amt": mkt_amt, "mkt_map": dict(zip(cal[: i1 + 1], mkt_amt)), "ew_r5": ew_r5, "ew_dd20": ew_dd20, "ew_abv20": ew_abv20}


def load_base_universe_pit(cutoff: str, px: dict[str, Any], mkt_ctx: dict[str, Any]) -> pd.DataFrame:
    """Stream full-market active+delisted stock-days >=3yi strictly <= cutoff."""
    sf_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "ret", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5",
        "dist_ma20", "dist_ma60", "amt_yi", "amt_20d_mean", "turn_pct", "turn_20d_mean",
        "lock_top10_pct", "real_free_mcap_yi", "float_mv_yi", "is_zt", "is_yizi", "is_dt",
        "streak", "zt_cnt_20d", "zt_cnt_60d", "lhb_inst_net_yi", "lhb_lasa_buy_pct",
        "reg_risk_10d", "halt_10d", "tox_90d",
    ]
    d2i, c2j = px["d2i"], px["c2m"]
    T_cut = mkt_ctx["i1_cut"] + 1
    amt_m = np.where(px["ht"][:T_cut], px["amt_yi"][:T_cut], np.nan).astype(np.float64)
    cs_a = np.cumsum(np.where(px["ht"][:T_cut], amt_m, 0.0), axis=0)
    cnt_a = np.cumsum(px["ht"][:T_cut].astype(np.int32), axis=0)
    avm20_mat = np.ones((T_cut, px["N"]), dtype=np.float32)
    for t in range(T_cut):
        lo = max(0, t - 19)
        s_w = cs_a[t] - (cs_a[lo - 1] if lo > 0 else 0.0)
        c_w = cnt_a[t] - (cnt_a[lo - 1] if lo > 0 else 0)
        ma = np.where(c_w > 0, s_w / np.maximum(c_w, 1), 0.0)
        avm20_mat[t] = np.where(px["ht"][t] & (ma > 0.05), px["amt_yi"][t] / np.maximum(ma, 0.05), 1.0)
    avm20_prev_mat = np.vstack([np.ones((1, px["N"]), dtype=np.float32), avm20_mat[:-1]])
    chunks: list[pd.DataFrame] = []
    pf = pq.ParquetFile(FS_DIR / "stock_flow_chip_pit.parquet")
    for rg_i in range(pf.num_row_groups):
        b = pf.read_row_group(rg_i, columns=sf_cols, use_threads=False).to_pandas()
        b["date"] = b["date"].astype(str).str[:10]
        b = b[(b["date"] >= IS_LO) & (b["date"] <= cutoff) & b["mkt"].isin(["SH10", "SZ10", "20cm"])]
        if b.empty:
            continue
        b["code6"] = b["code6"].astype(str).str.zfill(6)
        b = b[(~b["code6"].map(_is_bj)) & (~b["is_st"].fillna(True)) & (b["listed_days"].fillna(0) >= 20) & (b["amt_yi"].fillna(0.0) >= 3.0)]
        if b.empty:
            continue
        ti = b["date"].map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0) & (ti < T_cut)
        if not ok.any():
            continue
        b, ti, jj = b.loc[ok].copy(), ti[ok], jj[ok]
        ok_ht = px["ht"][ti, jj]
        b, ti, jj = b.loc[ok_ht].copy(), ti[ok_ht], jj[ok_ht]
        b["sig_ti"], b["j"], b["ent_ti"] = ti, jj, ti + 1
        chunks.append(b.drop(columns=["mkt", "is_st"]))
        pa.default_memory_pool().release_unused()
    del pf
    df = pd.concat(chunks, ignore_index=True).sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del chunks
    gc.collect()
    return _enrich_px_tech_cols(df, px, mkt_ctx, avm20_mat, avm20_prev_mat)


def _enrich_px_tech_cols(
    df: pd.DataFrame, px: dict[str, Any], mkt_ctx: dict[str, Any],
    avm20_mat: np.ndarray, avm20_prev_mat: np.ndarray,
) -> pd.DataFrame:
    """Attach strictly causal T+1 open buyability, gap, CLV, real_turn, and market context."""
    ti = df["sig_ti"].to_numpy(np.int32)
    et = df["ent_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    T_cut = mkt_ctx["i1_cut"] + 1
    in_b = et < T_cut
    et_s = np.minimum(et, T_cut - 1)
    ao_t1 = np.where(in_b, px["ao"][et_s, jj], np.nan).astype(np.float64)
    ac_t0 = px["ac_ff"][ti, jj].astype(np.float64)
    buy_ok = in_b & px["ht"][et_s, jj] & px["buyable_open"][et_s, jj] & (~px["is_st"][et_s, jj]) & (~px["is_yizi"][et_s, jj]) & np.isfinite(ao_t1) & (ao_t1 > 0)
    gap = np.where(in_b & (ac_t0 > 0) & np.isfinite(ao_t1), (ao_t1 / ac_t0 - 1.0) * 100.0, np.nan)
    df["buyable_t1o"] = buy_ok.astype(np.int8)
    df["t1_open_gap_pct"] = gap.astype(np.float32)

    hi, lo, cl = df["high"].to_numpy(np.float64), df["low"].to_numpy(np.float64), df["close"].to_numpy(np.float64)
    rng = hi - lo
    df["clv"] = np.where(rng > 1e-6, (cl - lo) / np.maximum(rng, 1e-6), 0.5).astype(np.float32)
    df["amt_vs_ma20"] = avm20_mat[ti, jj].astype(np.float32)
    df["amt_vs_ma20_prev"] = avm20_prev_mat[ti, jj].astype(np.float32)
    df["amt_vs_ma5"] = (df["amt_yi"].to_numpy(np.float64) / np.maximum(df["amt_20d_mean"].fillna(df["amt_yi"]).to_numpy(np.float64), 0.05)).astype(np.float32)
    lp = np.clip(df["lock_top10_pct"].fillna(0.0).to_numpy(np.float64), 0.0, 92.0)
    scale_l = np.maximum(0.08, 1.0 - lp / 100.0)
    df["real_turn"] = (df["turn_pct"].fillna(0.0).to_numpy(np.float64) / scale_l).astype(np.float32)
    df["real_turn_20d"] = (df["turn_20d_mean"].fillna(0.0).to_numpy(np.float64) / scale_l).astype(np.float32)
    rf, fm = df["real_free_mcap_yi"].to_numpy(np.float64), df["float_mv_yi"].to_numpy(np.float64)
    df["float_mv_yi"] = np.where(np.isfinite(rf) & (rf >= 1.0), rf, fm).astype(np.float32)

    df["mkt_amt_t1_yi"] = mkt_ctx["mkt_amt"][ti].astype(np.float32)
    df["abps"] = (df["amt_yi"].to_numpy(np.float64) / np.maximum(df["mkt_amt_t1_yi"].to_numpy(np.float64), 100.0) * 1e4).astype(np.float32)
    df["ew_dd20"] = mkt_ctx["ew_dd20"][ti].astype(np.float32)
    df["ew_r5"] = mkt_ctx["ew_r5"][ti].astype(np.float32)
    df["ew_abv20"] = mkt_ctx["ew_abv20"][ti].astype(np.float32)
    df["is_20cm"] = df["code6"].astype(str).str.startswith(("300", "301", "688", "689")).astype(np.int8)
    return df.drop(columns=["open", "high", "low", "close", "turn_pct", "turn_20d_mean", "lock_top10_pct", "real_free_mcap_yi"])


def attach_inst_consensus_pit(df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Attach strictly PIT fund holdings (% float & MV), inst survey, broker reports, margin, and ZSXQ."""
    M = len(df)
    dates = df["date"].to_numpy(object)
    c6s = df["code6"].to_numpy(object)
    sd_ord = _to_days(dates)
    by_c = {str(c): idxs.to_numpy(np.int32) for c, idxs in pd.Series(np.arange(M, dtype=np.int32)).groupby(pd.Series(c6s), sort=False)}

    # 1. Anti-whitehorse & financial flag (strictly <= cutoff)
    awh = pd.read_parquet(
        RD064_DIR / "anti_whitehorse_score_pit_5y.parquet",
        columns=["date", "code6", "is_delisted", "is_financial", "fund_full_cnt", "fund_cnt", "margin_net_5d_to_amt", "dd120", "pos60", "lhb_lasa_5d", "archetype_tag", "anti_whitehorse_youzi_score"],
        filters=[("date", "<=", cutoff)],
    )
    awh["date"] = awh["date"].astype(str).str[:10]
    awh["code6"] = awh["code6"].astype(str).str.zfill(6)
    awh = awh[awh["date"] <= cutoff].drop_duplicates(["date", "code6"])
    df = df.merge(awh, on=["date", "code6"], how="left")
    del awh

    # 2. Semi-annual full fund holdings (% float & hold MV yi) strictly pit_avail_date <= sig_date
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "hold_pct_float", "hold_mv", "fund_cnt"],
    )
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rd"] = fh["report_date"].astype(str).str[:10]
    fh = fh[(fh["av"] <= cutoff) & (fh["rd"].str[5:7].isin(["06", "12"]))].sort_values(["c6", "av", "rd"], kind="mergesort")
    fh["av_d"] = _to_days(fh["av"])
    hold_pct_full = np.zeros(M, dtype=np.float32)
    hold_mv_full = np.zeros(M, dtype=np.float32)
    for cs, g in fh.groupby("c6", sort=False):
        r_idx = by_c.get(str(cs))
        if r_idx is None:
            continue
        av_d = g["av_d"].to_numpy(np.int32)
        hp = pd.to_numeric(g["hold_pct_float"], errors="coerce").fillna(0.0).to_numpy(np.float32)
        hm = (pd.to_numeric(g["hold_mv"], errors="coerce").fillna(0.0) / 1e8).to_numpy(np.float32)
        pos = np.searchsorted(av_d, sd_ord[r_idx], side="right") - 1
        ok = pos >= 0
        hold_pct_full[r_idx[ok]] = hp[pos[ok]]
        hold_mv_full[r_idx[ok]] = hm[pos[ok]]
    df["hold_pct_float_full"] = hold_pct_full
    df["hold_mv_full_yi"] = hold_mv_full
    del fh
    return _attach_survey_brok_zsxq_pit(df, by_c, sd_ord, dates, cutoff)


def _attach_survey_brok_zsxq_pit(
    df: pd.DataFrame, by_c: dict[str, np.ndarray], sd_ord: np.ndarray, dates: np.ndarray, cutoff: str,
) -> pd.DataFrame:
    """Attach strictly PIT inst_survey_60d, brok_cnt_90d, zsxq_stock_pit_features & zsxq_unified_ssot_pit 30d."""
    M = len(df)
    sv = pd.read_parquet(DATA_DIR / "attention_pit/inst_survey_pit_2021_2026.parquet", columns=["code6", "pit_avail_date", "survey_date", "org_cnt"])
    sv["c6"] = sv["code6"].astype(str).str[:6].str.zfill(6)
    sv["av"] = sv["pit_avail_date"].astype(str).str[:10]
    sv = sv[sv["av"] <= cutoff].sort_values(["c6", "av", "survey_date"], kind="mergesort")
    sv["av_d"], sv["sd_d"] = _to_days(sv["av"]), _to_days(sv["survey_date"].astype(str).str[:10])
    sv["org"] = pd.to_numeric(sv["org_cnt"], errors="coerce").fillna(0).to_numpy(np.int32)
    inst_sv_60 = np.zeros(M, dtype=np.int16)
    inst_sv_org_60 = np.zeros(M, dtype=np.int32)
    for cs, g in sv.groupby("c6", sort=False):
        r_idx = by_c.get(str(cs))
        if r_idx is None:
            continue
        av_d, sd_d, org = g["av_d"].to_numpy(np.int32), g["sd_d"].to_numpy(np.int32), g["org"].to_numpy(np.int32)
        his = np.searchsorted(av_d, sd_ord[r_idx], side="right")
        for ri_loc, hi in zip(r_idx, his):
            if hi > 0:
                sd_i = int(sd_ord[ri_loc])
                lo = int(np.searchsorted(av_d[:hi], sd_i - 180, side="left"))
                mw = sd_d[lo:hi] >= (sd_i - 59)
                if mw.any():
                    inst_sv_60[ri_loc] = int(mw.sum())
                    inst_sv_org_60[ri_loc] = int(org[lo:hi][mw].sum())
    del sv
    df["inst_survey_60d"] = inst_sv_60
    df["inst_survey_org_60d"] = inst_sv_org_60

    br_parts = [pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code", "org_name", "info_code"])]
    em_p = PROD_DIR / "_live_cache/em_reports_delta.parquet"
    if em_p.exists():
        br_parts.append(pd.read_parquet(em_p, columns=["publish_date", "code", "org_name", "info_code"]))
    br = pd.concat(br_parts, ignore_index=True)
    br["ds"] = br["publish_date"].astype(str).str[:10]
    br = br[br["ds"].str.match(r"^\d{4}-\d{2}-\d{2}$") & (br["ds"] <= cutoff)].copy()
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    ic = br["info_code"].fillna("").astype(str).str.strip()
    br = pd.concat([br[ic != ""].drop_duplicates("info_code", keep="last"), br[ic == ""].drop_duplicates(["ds", "c6", "org_name"], keep="last")], ignore_index=True)
    br["do"] = _to_days(br["ds"])
    br = br.sort_values(["c6", "do"], kind="mergesort")
    brok_cnt90 = np.zeros(M, dtype=np.int16)
    for cs, g in br.groupby("c6", sort=False):
        r_idx = by_c.get(str(cs))
        if r_idx is None:
            continue
        dos = g["do"].to_numpy(np.int32)
        sd = sd_ord[r_idx]
        brok_cnt90[r_idx] = (np.searchsorted(dos, sd, side="right") - np.searchsorted(dos, sd - 90, side="left")).astype(np.int16)
    del br, br_parts
    df["brok_cnt_90d"] = brok_cnt90

    # PIT ZSXQ unified SSOT 30d consensus (>= 2025-02-13) + zsxq_stock_pit_features
    zs_cnt30 = np.full(M, np.nan, dtype=np.float32)
    m_zw = dates >= "2025-02-13"
    if m_zw.any():
        zs_cnt30[m_zw] = 0.0
        z_df = pd.read_parquet(
            DATA_DIR / "zsxq_unified_ssot_pit.parquet",
            columns=["eod_trade_date", "pit_listed_tickers", "n_pit_tickers", "is_empty_or_ad", "is_cluster_head"],
        )
        z_df = z_df[(~z_df["is_empty_or_ad"].fillna(False)) & z_df["is_cluster_head"].fillna(True) & z_df["eod_trade_date"].notna() & (z_df["n_pit_tickers"] >= 1)].copy()
        z_df["eod"] = z_df["eod_trade_date"].astype(str).str[:10]
        z_df = z_df[(z_df["eod"] >= "2025-02-13") & (z_df["eod"] <= cutoff)]
        z_ords = {d: int(_to_days([d])[0]) for d in z_df["eod"].unique()}
        z_any: dict[str, list[int]] = defaultdict(list)
        for eod, tks in zip(z_df["eod"], z_df["pit_listed_tickers"].astype(str)):
            do = z_ords[eod]
            for c in tks.split(","):
                cs = c.strip()[:6].zfill(6)
                if len(cs) == 6 and cs.isdigit():
                    z_any[cs].append(do)
        del z_df
        for cs, r_idx in by_c.items():
            r_z = r_idx[dates[r_idx] >= "2025-02-13"]
            arr_l = z_any.get(cs)
            if len(r_z) and arr_l:
                arr = np.sort(np.asarray(arr_l, dtype=np.int32))
                sd = sd_ord[r_z]
                zs_cnt30[r_z] = (np.searchsorted(arr, sd, side="right") - np.searchsorted(arr, sd - 30, side="left")).astype(np.float32)
    df["zsxq_cnt30"] = zs_cnt30

    zsp = pd.read_parquet(
        FS_DIR / "zsxq_stock_pit_features.parquet",
        columns=["trade_date", "code6", "eod_avail_flag", "eod_indep_cnt", "eod_all_z60", "eod_all_surge60", "risk_alert_5d_cnt"],
        filters=[("trade_date", "<=", cutoff)],
    )
    zsp = zsp[zsp["eod_avail_flag"] == 1].copy()
    zsp["date"] = zsp["trade_date"].astype(str).str[:10]
    zsp["code6"] = zsp["code6"].astype(str).str.zfill(6)
    zsp = zsp[zsp["date"] <= cutoff].drop_duplicates(["date", "code6"]).drop(columns=["trade_date", "eod_avail_flag"])
    return df.merge(zsp, on=["date", "code6"], how="left")


def attach_mainline_elo_pit(df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Attach strictly PIT 82-track mainline, Wave-Elo, and daily L2/L1 ignition <= cutoff."""
    mm_raw = pd.read_parquet(
        MM_DIR / "all_a_mainline_pit_5y.parquet",
        columns=["as_of_date", "code6", "l1_id", "l1_name", "l2_id", "l2_name", "stock_ml_rank", "core_tier", "total_score", "chain_score", "tape_score", "rank_in_l2", "rank_in_l1"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    mm_raw["as_of_date"] = mm_raw["as_of_date"].astype(str).str[:10]
    mm_raw["code6"] = mm_raw["code6"].astype(str).str.zfill(6)
    mm_raw = mm_raw[(mm_raw["as_of_date"] <= cutoff) & (~mm_raw["code6"].map(_is_bj))].copy()
    agg_t = mm_raw.groupby(["as_of_date", "code6"], as_index=False).agg(
        ml_any_t1=("core_tier", lambda s: int(any(str(x).startswith("T1") for x in s))),
        ml_any_t12=("core_tier", lambda s: int(any(str(x)[:2] in ("T1", "T2") for x in s))),
    )
    mm1 = mm_raw[mm_raw["stock_ml_rank"] == 1].drop_duplicates(["as_of_date", "code6"]).merge(agg_t, on=["as_of_date", "code6"], how="left")
    mm1["asof_ns"] = pd.to_datetime(mm1["as_of_date"]).astype("int64")
    mm1 = mm1.sort_values(["asof_ns", "code6"], kind="mergesort").reset_index(drop=True)

    elo = pd.read_parquet(
        RD064_DIR / "stock_wave_elo_pit_5y.parquet",
        columns=["as_of_date", "snapshot_type", "code6", "stock_ml_rank", "wave_elo_score", "wave_elo_pct_in_l2", "lead_cnt", "miss_streak", "defected_flag"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    elo["as_of_date"] = elo["as_of_date"].astype(str).str[:10]
    elo["code6"] = elo["code6"].astype(str).str.zfill(6)
    elo = elo[(elo["as_of_date"] <= cutoff) & (elo["stock_ml_rank"] == 1) & (~elo["code6"].map(_is_bj))].copy()
    elo["asof_ns"] = pd.to_datetime(elo["as_of_date"]).astype("int64")
    elo = elo.sort_values(["asof_ns", "code6", "snapshot_type"], kind="mergesort").drop_duplicates(["asof_ns", "code6"], keep="last").reset_index(drop=True)

    df = df.copy()
    df["_row"] = np.arange(len(df), dtype=np.int32)
    df["dt_ns"] = pd.to_datetime(df["date"]).astype("int64")
    df_s = df.sort_values(["dt_ns", "code6"], kind="mergesort")
    m1 = pd.merge_asof(
        df_s, mm1.drop(columns=["as_of_date", "stock_ml_rank"]),
        left_on="dt_ns", right_on="asof_ns", by="code6", direction="backward",
    )
    m2 = pd.merge_asof(
        df_s[["_row", "dt_ns", "code6"]],
        elo[["asof_ns", "code6", "wave_elo_score", "wave_elo_pct_in_l2", "lead_cnt", "miss_streak", "defected_flag"]],
        left_on="dt_ns", right_on="asof_ns", by="code6", direction="backward",
    ).sort_values("_row", kind="mergesort").reset_index(drop=True)
    m1 = m1.sort_values("_row", kind="mergesort").reset_index(drop=True)
    for c in ("wave_elo_score", "wave_elo_pct_in_l2", "lead_cnt", "miss_streak", "defected_flag"):
        m1[c] = m2[c]
    m1 = m1.drop(columns=["_row", "dt_ns", "asof_ns"], errors="ignore")

    # Daily L2/L1 ignition + causal 20d track return & excess
    ign = pd.read_parquet(RD064_DIR / "daily_l2_ignition_5y_pit.parquet", filters=[("trade_date", "<=", cutoff)])
    ign["date"] = ign["trade_date"].astype(str).str[:10]
    ign = ign[ign["date"] <= cutoff].sort_values(["l2_id", "date"], kind="mergesort").reset_index(drop=True)
    ign["l2_lr1"] = np.log1p(np.clip(ign["daily_l2_r1"].fillna(0.0).to_numpy(np.float64), -0.5, 2.0))
    ign["daily_l2_r20"] = np.expm1(ign.groupby("l2_id", sort=False)["l2_lr1"].transform(lambda s: s.rolling(20, min_periods=5).sum())).astype(np.float32)
    mkt_lr = ign.drop_duplicates("date").set_index("date")["mkt_ew_r1"].sort_index()
    mkt_r20 = np.expm1(np.log1p(np.clip(mkt_lr.fillna(0.0), -0.5, 2.0)).rolling(20, min_periods=5).sum()).to_dict()
    ign["daily_l2_ex20"] = (ign["daily_l2_r20"] - ign["date"].map(mkt_r20).fillna(0.0)).astype(np.float32)
    ign_cols = [
        "date", "l2_id", "daily_l2_r1", "daily_l2_r5", "daily_l2_ex5", "daily_l2_r10", "daily_l2_ex10",
        "daily_l2_r20", "daily_l2_ex20", "daily_l2_amt_surge", "daily_l2_breadth_up",
        "daily_l2_zt_cnt", "daily_l2_r5_rank", "daily_l2_ex5_rank", "daily_l1_r5", "daily_l1_ex5",
    ]
    return m1.merge(ign[ign_cols].drop_duplicates(["date", "l2_id"]), on=["date", "l2_id"], how="left")


def _trace_exit(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int, hb: int, exit_mode: str, cb: float, cs: float,
) -> tuple[int, np.ndarray, float]:
    """Causal execution trace from T+1 open (`ao[ent_t, m]`) for l52_trail / open_n / close_n."""
    px_in = float(px["ao"][ent_t, m])
    if exit_mode == "l52_trail":
        return ref._trace_trade_px(px, m, ent_t, i1_cut, hb, px_in, cb, cs)
    ht, ao, ac_ff, sell_o = px["ht"], px["ao"], px["ac_ff"], px["sellable_open"]
    target_ex = min(ent_t + hb - 1, i1_cut)
    last_ac, prev_eq = px_in, 1.0
    d_list: list[float] = []
    ex_t, ex_px = i1_cut, px_in
    for d in range(ent_t, i1_cut + 1):
        if d >= target_ex and d > ent_t and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + cb))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        if d == i1_cut or (d >= target_ex and exit_mode == "close_n"):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break
    net_r = float((ex_px * (1.0 - cs)) / (px_in * (1.0 + cb)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def _uni_stats(rets_pct: list[float], pfx: str) -> dict[str, Any]:
    if not rets_pct:
        return {f"{pfx}_N": 0, f"{pfx}_WR": np.nan, f"{pfx}_Mean": np.nan, f"{pfx}_Med": np.nan, f"{pfx}_Ex3": np.nan}
    a = np.sort(np.asarray(rets_pct, dtype=np.float64))
    return {
        f"{pfx}_N": int(len(a)),
        f"{pfx}_WR": round(float((a > 0).mean() * 100.0), 1),
        f"{pfx}_Mean": round(float(a.mean()), 2),
        f"{pfx}_Med": round(float(np.median(a)), 2),
        f"{pfx}_Ex3": round(float(a[:-3].mean()), 2) if len(a) > 3 else np.nan,
    }


def eval_l6_d15(
    name: str, group: str, df: pd.DataFrame, mask: np.ndarray, score: np.ndarray,
    px: dict[str, Any], mkt_ctx: dict[str, Any], hold_d: int = 15, exit_mode: str = "l52_trail",
    end_date: str = FULL_END, tier_vec: np.ndarray | None = None,
    l2_dedup_col: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, dict[int, tuple[int, np.ndarray, float, int]]]:
    """Full D15 evaluator (DEV25, NEAR3Y, 26H1, 26_07, 26_0812, OOS26, FULL; 30/80/120bps, Ex3/5, 2S, MC50)."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    ds = df["date"].astype(str).to_numpy()
    ent_ti = df["ent_ti"].to_numpy(np.int32)
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    m_924 = (ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)
    m_ok = mask & np.isfinite(score) & (score > -1e8) & buy_ok & (ent_ti < i1_cut) & (~m_924) & (gap >= -2.0) & (gap <= 4.5) & (ds <= end_date)
    idxs = np.flatnonzero(m_ok)
    if not len(idxs):
        return {"Spec": name, "Group": group, "HoldD": hold_d, "ExitMode": exit_mode, "nDays": 0}, pd.DataFrame(), {}

    tr_v = np.zeros(len(df), dtype=np.int32) if tier_vec is None else np.asarray(tier_vec, dtype=np.int32)
    tie_v = df["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4
    c6_v = df["code6"].astype(str).to_numpy()
    order = np.lexsort((c6_v[idxs], -tie_v[idxs], -score[idxs], -tr_v[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]
    et_s = ent_ti[idxs_s]
    splits = np.flatnonzero(np.diff(et_s)) + 1
    starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [len(idxs_s)]])

    fees = {b: calc_fee_rates(b) for b in (30.0, 80.0, 120.0)}
    Tw = i1_cut + 1
    day_r = {b: [[] for _ in range(Tw)] for b in (30.0, 80.0, 120.0)}
    tr_1s = {b: {} for b in (30.0, 80.0, 120.0)}
    pool_by_ent: dict[int, list[int]] = {}
    ew_recs: list[dict[str, Any]] = []
    dedup_vals = df[l2_dedup_col].astype(str).to_numpy() if l2_dedup_col else None
    for s, e in zip(starts, ends):
        et = int(et_s[s])
        if CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI:
            continue
        rids = idxs_s[s:e].tolist()
        if dedup_vals is not None:
            seen_g: set[str] = set()
            filt_r: list[int] = []
            for r in rids:
                gv = dedup_vals[r]
                if gv not in seen_g:
                    seen_g.add(gv)
                    filt_r.append(r)
            rids = filt_r
        pool_by_ent[et] = rids
        r0 = rids[0]
        m_j, sti = int(jj[r0]), int(sig_ti[r0])
        for b in (30.0, 80.0, 120.0):
            cb, cs = fees[b]
            ex_t, dr_t, net_t = _trace_exit(px, m_j, et, i1_cut, hold_d, exit_mode, cb, cs)
            tr_1s[b][et] = (ex_t, dr_t, net_t, sti)
            for si, rv in enumerate(dr_t):
                if et + si <= i1_cut:
                    day_r[b][et + si].append(float(rv))
            if b == 80.0:
                ew_recs.append({
                    "et": et, "sig_date": str(dates[sti]), "entry_date": str(dates[et]),
                    "exit_date": str(dates[min(ex_t, i1_cut)]), "code6": str(df["code6"].iat[r0]),
                    "name": str(df["name"].iat[r0]), "l2_id": str(df["l2_id"].iat[r0]),
                    "ret": float(net_t), "mkt_yi": float(df["mkt_amt_t1_yi"].iat[r0]),
                })
    return _summarize_d15_metrics(name, group, hold_d, exit_mode, df, px, dates[:Tw], c300[:Tw], i0_full, i1_cut, day_r, tr_1s, ew_recs, pool_by_ent, sig_ti, jj, end_date)


def _summarize_d15_metrics(
    name: str, group: str, hold_d: int, exit_mode: str, df: pd.DataFrame, px: dict[str, Any],
    dates: np.ndarray, c300: np.ndarray, i0_full: int, i1_cut: int,
    day_r: dict[float, list[list[float]]], tr_1s: dict[float, dict[int, Any]],
    ew_recs: list[dict[str, Any]], pool_by_ent: dict[int, list[int]],
    sig_ti: np.ndarray, jj: np.ndarray, end_date: str,
) -> tuple[dict[str, Any], pd.DataFrame, dict[int, tuple[int, np.ndarray, float, int]]]:
    """Compute exact D15 window metrics (EW30/80/120, Ex3/5, 1S, 2S, MC50, Turnover tiers)."""
    tdf = pd.DataFrame(ew_recs)
    hf = np.array([1.0 if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p30 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[30.0]], dtype=np.float64)
    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p120 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[120.0]], dtype=np.float64)
    row: dict[str, Any] = {"Spec": name, "Group": group, "HoldD": hold_d, "ExitMode": exit_mode, "nDays": len(tdf)}
    for wn, lo, hi in WINDOWS:
        if lo > end_date:
            continue
        hi_c = min(hi, end_date)
        m30 = ref._slice_metrics(dates, p30, hf, c300, tdf, lo, hi_c)
        m80 = ref._slice_metrics(dates, p80, hf, c300, tdf, lo, hi_c)
        m120 = ref._slice_metrics(dates, p120, hf, c300, tdf, lo, hi_c)
        a_i0, a_i1 = int(np.searchsorted(dates, lo, side="left")), int(np.searchsorted(dates, hi_c, side="right")) - 1
        s1_80 = ref._replay_single_slot(tr_1s[80.0], dates, c300, a_i0, a_i1, 0) if a_i0 < a_i1 else {"mult": 1.0, "ex3_mult": 1.0, "mdd_pct": 0.0, "wr_pct": 0.0, "ex300_pct": 0.0}
        s1_30 = ref._replay_single_slot(tr_1s[30.0], dates, c300, a_i0, a_i1, 0) if a_i0 < a_i1 else {"mult": 1.0}
        s1_120 = ref._replay_single_slot(tr_1s[120.0], dates, c300, a_i0, a_i1, 0) if a_i0 < a_i1 else {"mult": 1.0}
        row[f"{wn}_n"] = m80["n"]
        row[f"{wn}_EW30"], row[f"{wn}_EW80"], row[f"{wn}_EW120"] = m30["mult"], m80["mult"], m120["mult"]
        row[f"{wn}_Ex300_80"], row[f"{wn}_MDD80"], row[f"{wn}_WR80"] = m80["ex300_pct"], m80["mdd_pct"], m80["wr_pct"]
        row[f"{wn}_Med80"] = round(float(tdf[(tdf["entry_date"] >= lo) & (tdf["entry_date"] <= hi_c)]["ret"].median() * 100.0), 2) if (not tdf.empty and m80["n"] > 0) else np.nan
        row[f"{wn}_1S30"], row[f"{wn}_1S80"], row[f"{wn}_1S120"] = s1_30["mult"], s1_80["mult"], s1_120["mult"]
        row[f"{wn}_1S80_Ex3"], row[f"{wn}_1S80_MDD"], row[f"{wn}_1S80_Ex300"] = s1_80["ex3_mult"], s1_80["mdd_pct"], s1_80["ex300_pct"]

    # FULL EW80 ExTop3 & ExTop5 + 2-Slot + MC50
    for k_ex in (3, 5):
        top_ets = set(tdf.sort_values("ret", ascending=False)["et"].head(k_ex).tolist()) if len(tdf) > k_ex else set()
        d_ex = [[] for _ in range(i1_cut + 1)]
        for et, (_, dr_t, _, _) in tr_1s[80.0].items():
            if et not in top_ets:
                for si, rv in enumerate(dr_t):
                    if et + si <= i1_cut:
                        d_ex[et + si].append(float(rv))
        p_ex = np.array([float(np.mean(x)) if x else 0.0 for x in d_ex], dtype=np.float64)
        row[f"FULL_EW80_Ex{k_ex}"] = ref._slice_metrics(dates, p_ex, hf, c300, pd.DataFrame(), IS_LO, end_date)["mult"]

    if not tdf.empty:
        for tn, lo_y, hi_y in [("LT13T", 0.0, 13000.0), ("13_17T", 13000.0, 17000.0), ("17_20T", 17000.0, 20000.0), ("GE20T", 20000.0, 1e12)]:
            st = _uni_stats((tdf[(tdf["mkt_yi"] >= lo_y) & (tdf["mkt_yi"] < hi_y)]["ret"].to_numpy(np.float64) * 100.0).tolist(), f"TO_{tn}")
            row.update(st)
    if exit_mode == "l52_trail" and len(pool_by_ent) > 0:
        hd_v = np.full(len(df), hold_d, dtype=np.int16)
        s2_80 = rext.eval_k_slot_portfolio(px, df, pool_by_ent, sig_ti, jj, hd_v, None, None, None, i0_full, i1_cut, K=2, rt_bps=80.0)
        row["FULL_2S80"] = s2_80["FULL"]["mult"]
        row["OOS26_2S80"] = s2_80.get("OOS26", {}).get("mult", np.nan)
    else:
        row["FULL_2S80"], row["OOS26_2S80"] = np.nan, np.nan
    mc_fu, _ = rext.eval_mc50_perturb5_window(tr_1s[80.0], dates, c300, i0_full, i1_cut, 0.05, 50, 42, None)
    row["MC50_80_Med"], row["MC50_80_P10"] = mc_fu["Perturb5_Med"], mc_fu["Perturb5_P10"]
    return row, tdf, tr_1s[80.0]


def attach_dna_and_radar_pit(df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Attach strictly PIT track_buyer_dna_pit_5y and market_style_radar_pit_5y <= cutoff."""
    dna = pd.read_parquet(
        RD067_DIR / "track_buyer_dna_pit_5y.parquet",
        columns=[
            "as_of_date", "l2_id", "buyer_dna_tag", "track_inst_dna_score",
            "track_youzi_dna_score", "track_dna_spread", "track_med_hpf_full",
            "track_med_hmv_full", "l1_buyer_dna_tag", "l1_inst_dna_score",
        ],
    )
    dna["as_of_date"] = dna["as_of_date"].astype(str).str[:10]
    dna = dna[dna["as_of_date"] <= cutoff].copy()
    dna["asof_ns"] = pd.to_datetime(dna["as_of_date"]).astype("int64")
    dna = dna.sort_values(["asof_ns", "l2_id"], kind="mergesort").drop_duplicates(["asof_ns", "l2_id"]).reset_index(drop=True)

    df = df.copy()
    df["_row"] = np.arange(len(df), dtype=np.int32)
    df["dt_ns"] = pd.to_datetime(df["date"]).astype("int64")
    has_l2 = df["l2_id"].notna() & (df["l2_id"].astype(str) != "")
    sub_has = df.loc[has_l2].sort_values(["dt_ns", "l2_id"], kind="mergesort")
    m_dna = pd.merge_asof(
        sub_has, dna.drop(columns=["as_of_date"]),
        left_on="dt_ns", right_on="asof_ns", by="l2_id", direction="backward",
    )
    sub_no = df.loc[~has_l2]
    df = pd.concat([m_dna, sub_no], ignore_index=True).sort_values("_row", kind="mergesort").reset_index(drop=True)
    df = df.drop(columns=["_row", "dt_ns", "asof_ns"], errors="ignore")

    rad = pd.read_parquet(
        RD067_DIR / "market_style_radar_pit_5y.parquet",
        columns=[
            "trade_date", "inst_cohort_ret", "youzi_cohort_ret",
            "style_spread_5d", "style_spread_10d", "style_spread_20d",
            "style_spread_10d_pct", "style_spread_20d_pct",
            "mkt_amt_tier", "beta_usable_flag", "pol_deep_crash_flag", "market_style_regime",
        ],
    )
    rad["date"] = rad["trade_date"].astype(str).str[:10]
    rad = rad[rad["date"] <= cutoff].drop(columns=["trade_date"]).drop_duplicates("date")
    return df.merge(rad, on="date", how="left")


def load_all_pit_data(cutoff: str = FULL_END) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load strictly PIT full-market universe, consensus, mainline/WaveElo/L2 ignition, and DNA/radar."""
    px = load_px_causal(cutoff)
    mkt_ctx = compute_causal_mkt_context(px, cutoff)
    df = load_base_universe_pit(cutoff, px, mkt_ctx)
    df = attach_inst_consensus_pit(df, cutoff)
    df = attach_mainline_elo_pit(df, cutoff)
    df = attach_dna_and_radar_pit(df, cutoff)
    assert not any(c.lower() in FORBIDDEN_COLS or c.lower().startswith("fwd_") for c in df.columns), "FORBIDDEN COL"
    assert int(df["code6"].astype(str).map(_is_bj).sum()) == 0, "ZERO .BJ VIOLATION"
    return df, px, mkt_ctx


def _pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.interp(np.where(np.isfinite(x), x, xp[0]), xp, fp)


def compute_inst_components(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute strictly PIT component masks and continuous score atoms for L6_INST."""
    c_t12 = (df["ml_any_t12"].fillna(0).to_numpy() >= 1) | df["core_tier"].isin(["T1_双硬核核心", "T2_中军与新切活票"]).to_numpy()
    c_t1 = (df["ml_any_t1"].fillna(0).to_numpy() >= 1) | (df["core_tier"].astype(str).to_numpy() == "T1_双硬核核心")
    miss_s = df["miss_streak"].fillna(0.0).to_numpy(np.float64)
    defect = df["defected_flag"].astype("boolean").fillna(False).to_numpy(bool)
    lead_c = df["lead_cnt"].fillna(0.0).to_numpy(np.float64)
    w_elo = df["wave_elo_score"].fillna(1000.0).to_numpy(np.float64)
    elo_act = (miss_s < 2.0) & (~defect)

    hpf = df["hold_pct_float_full"].fillna(0.0).to_numpy(np.float64)
    hmv = df["hold_mv_full_yi"].fillna(0.0).to_numpy(np.float64)
    ffc = df["fund_full_cnt"].fillna(0.0).to_numpy(np.float64)
    sv60 = df["inst_survey_60d"].fillna(0.0).to_numpy(np.float64)
    bk90 = df["brok_cnt_90d"].fillna(0.0).to_numpy(np.float64)
    mg5 = df["margin_net_5d_to_amt"].fillna(0.0).to_numpy(np.float64)
    zs30 = df["zsxq_cnt30"].fillna(0.0).to_numpy(np.float64)
    zs_surge = df["eod_all_surge60"].fillna(0.0).to_numpy(np.float64)
    zs_risk = df["risk_alert_5d_cnt"].fillna(0.0).to_numpy(np.float64)

    amt_yi = df["amt_yi"].fillna(0.0).to_numpy(np.float64)
    abps = df["abps"].fillna(0.0).to_numpy(np.float64)
    rt20 = df["real_turn_20d"].fillna(5.0).to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].fillna(1.0).to_numpy(np.float64)
    avm20_p = df["amt_vs_ma20_prev"].fillna(1.0).to_numpy(np.float64)
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    ret1 = df["ret"].fillna(0.0).to_numpy(np.float64)
    ret5 = df["ret_5d"].fillna(0.0).to_numpy(np.float64)
    ret20 = df["ret_20d"].fillna(0.0).to_numpy(np.float64)
    ret60 = df["ret_60d"].fillna(0.0).to_numpy(np.float64)
    dd120 = df["dd120"].fillna(-0.2).to_numpy(np.float64)
    clv = df["clv"].fillna(0.5).to_numpy(np.float64)
    lasa5 = df["lhb_lasa_5d"].fillna(0.0).to_numpy(np.float64)
    is_zt = df["is_zt"].fillna(0).to_numpy() == 1
    ldays = df["listed_days"].fillna(0.0).to_numpy(np.float64)
    nofin = ~(df["is_financial"].astype("boolean").fillna(False).to_numpy(bool))
    hyg = (
        nofin & (ldays >= 60.0) & (~is_zt) & (lasa5 <= 16.0) & (zs_risk == 0)
        & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)
        & (df["tox_90d"].fillna(0).to_numpy() == 0)
        & (df["halt_10d"].fillna(0).to_numpy() == 0)
    )
    c6_spike = (avm20_p < 1.5) & (avm20 >= 1.8)

    dna_tag = df["buyer_dna_tag"].fillna("HYBRID").astype(str).to_numpy()
    dna_inst_sc = df["track_inst_dna_score"].fillna(50.0).to_numpy(np.float64)
    l2_ex5 = df["daily_l2_ex5"].fillna(0.0).to_numpy(np.float64)
    l2_r5 = df["daily_l2_r5"].fillna(0.0).to_numpy(np.float64)
    l2_ex20 = df["daily_l2_ex20"].fillna(0.0).to_numpy(np.float64)
    l1_ex5 = df["daily_l1_ex5"].fillna(0.0).to_numpy(np.float64)
    l2_zt = df["daily_l2_zt_cnt"].fillna(0.0).to_numpy(np.float64)
    l2_as = df["daily_l2_amt_surge"].fillna(1.0).to_numpy(np.float64)
    chain_sc = df["chain_score"].fillna(20.0).to_numpy(np.float64)
    tot_sc = df["total_score"].fillna(40.0).to_numpy(np.float64)
    sp10 = df["style_spread_10d"].fillna(0.0).to_numpy(np.float64)
    ew_dd20 = df["ew_dd20"].fillna(0.0).to_numpy(np.float64)

    # First-principles Institutional Score (20d mainline + chain + RMB conviction + WaveElo + 5d pullback)
    s_track = (
        22.0 * _pwl(l2_ex20, [-0.02, 0.02, 0.08, 0.16], [0.0, 0.35, 0.80, 1.0])
        + 12.0 * _pwl(chain_sc, [15.0, 28.0, 42.0, 55.0], [0.0, 0.40, 0.80, 1.0])
        + 6.0 * _pwl(l2_as, [0.90, 1.15, 1.45], [0.0, 0.6, 1.0])
    )
    s_leader = (
        10.0 * c_t12.astype(float) + 4.0 * c_t1.astype(float)
        + 12.0 * _pwl(w_elo, [980.0, 1020.0, 1080.0, 1150.0], [0.0, 0.35, 0.75, 1.0])
        + 12.0 * _pwl(ret20, [0.0, 0.06, 0.15, 0.30], [0.0, 0.40, 0.80, 1.0])
    )
    s_conv = (
        14.0 * _pwl(hpf, [2.0, 8.0, 18.0, 32.0], [0.0, 0.45, 0.85, 1.0])
        + 8.0 * _pwl(hmv, [5.0, 25.0, 80.0, 220.0, 600.0], [0.0, 0.6, 1.0, 0.85, 0.5])
        + 4.0 * _pwl(sv60, [0.0, 1.0, 3.0], [0.0, 0.5, 1.0])
        + 4.0 * _pwl(bk90, [0.0, 1.0, 4.0, 10.0, 20.0], [0.2, 1.0, 0.7, 0.3, 0.0])
    )
    s_pb = 8.0 * _pwl(-ret5, [-0.06, -0.02, 0.02, 0.08], [0.0, 0.4, 0.85, 1.0]) + 4.0 * _pwl(rt20, [1.5, 4.0, 8.5, 14.0], [0.4, 1.0, 0.8, 0.0])
    ds_arr = df["date"].astype(str).to_numpy()
    s_zs = np.where(ds_arr >= "2025-02-13", 4.0 * _pwl(zs30, [0.0, 1.0, 5.0, 15.0], [0.0, 0.4, 0.8, 1.0]), 0.0)
    sc_base = s_track + s_leader + s_conv + s_pb + s_zs

    # Timing modes grounded in DEV25 empirical edges
    pb_dip = (ret20 >= 0.05) & (ret5 <= 0.03) & (dma20 >= -0.04) & (dma20 <= 0.08) & (avm20 >= 0.45) & (avm20 <= 1.25) & (ret1 >= -0.04) & (ret1 <= 0.035) & (ret60 <= 0.65) & (dd120 >= -0.22) & (~c6_spike)
    pb_tight = (ret20 >= 0.06) & (ret5 <= 0.01) & (dma20 >= -0.03) & (dma20 <= 0.06) & (avm20 >= 0.50) & (avm20 <= 1.15) & (ret1 >= -0.035) & (ret1 <= 0.03) & (ret60 <= 0.55) & (dd120 >= -0.20) & (~c6_spike)
    bo_trend = (ret20 >= 0.05) & (ret5 <= 0.06) & (dma20 >= 0.0) & (dma20 <= 0.12) & (avm20 >= 1.10) & (avm20 <= 2.20) & (ret1 >= 0.015) & (ret1 <= 0.075) & (clv >= 0.55) & (ret60 <= 0.60) & (~c6_spike)
    return {
        "hyg": hyg, "amt5": amt_yi >= 5.0, "amt8": amt_yi >= 8.0, "abps4": abps >= 4.0,
        "u_inst_only": dna_tag == "INST_DOMINANT",
        "u_inst_hyb": np.isin(dna_tag, ["INST_DOMINANT", "HYBRID"]),
        "u_dna55": dna_inst_sc >= 55.0,
        "c_t12": c_t12, "elo_act": elo_act, "lead1": lead_c >= 1.0,
        "conv_core": (hpf >= 5.0) & (hmv >= 10.0),
        "conv_high": (hpf >= 8.0) & (hmv >= 20.0),
        "conv_sweet": (hpf >= 8.0) & (hmv >= 15.0) & (hmv <= 400.0),
        "conv_or_res": ((hpf >= 5.0) & (hmv >= 10.0)) | ((ffc >= 150.0) & ((sv60 >= 1.0) | (bk90 >= 2.0))),
        "tr_ex20_3": (l2_ex20 >= 0.03) & (chain_sc >= 25.0) & (l2_zt <= 2.0),
        "tr_ex20_5": (l2_ex20 >= 0.05) & (chain_sc >= 28.0) & (l2_zt <= 2.0),
        "tr_ex20_ign": (l2_ex20 >= 0.03) & (l2_ex5 >= 0.0) & (l2_as >= 1.0) & (chain_sc >= 25.0),
        "tr_ex5_cool": (l2_ex20 >= 0.03) & (l2_ex5 <= 0.04) & (l2_zt <= 1.0) & (chain_sc >= 25.0),
        "rt12": rt20 <= 12.0, "rt10": rt20 <= 10.0,
        "pb_dip": pb_dip, "pb_tight": pb_tight, "bo_trend": bo_trend, "dual_dip": pb_dip | bo_trend,
        "beta_ok": df["beta_usable_flag"].fillna(True).to_numpy(bool),
        "no_crash": ~(df["pol_deep_crash_flag"].fillna(False).to_numpy(bool)),
        "dd8": ew_dd20 > -0.08,
        "sp10_pos": sp10 > 0.0,
        "sp10_strong": sp10 >= 0.005,
        "style_inst": df["market_style_regime"].fillna("BALANCED").astype(str).to_numpy() == "INST_STYLE",
        "mkt": df["mkt_amt_t1_yi"].fillna(10000.0).to_numpy(np.float64),
        "sc_base": sc_base, "sc_conv_tilted": sc_base + 0.5 * s_conv,
    }


def build_dev25_specs(c: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Build clean first-principles DEV25 ablation grid (ZERO 2026 peeking)."""
    specs: list[dict[str, Any]] = []
    def add(nm: str, grp: str, m: np.ndarray, sc: np.ndarray, hd: int = 15, ex: str = "l52_trail", dedup: str | None = None) -> None:
        specs.append({"name": nm, "group": grp, "mask": m, "score": sc, "hd": hd, "exit": ex, "dedup": dedup})

    sc0, sc_t = c["sc_base"], c["sc_conv_tilted"]
    core_m = c["hyg"] & c["amt5"] & c["u_inst_hyb"] & c["c_t12"] & c["elo_act"] & c["conv_core"] & c["rt12"]

    # 1. Track Trend (20d mainline + chain_score + non-climax) & Timing
    add("I1_PB_TR20_ALL", "1_TRACK_TIMING", core_m & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"], sc0, 15, "l52_trail")
    add("I1_PB_TR20_SP10", "1_TRACK_TIMING", core_m & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & c["sp10_pos"], sc0, 15, "l52_trail")
    add("I1_PB_TR20_STYLE_INST", "1_TRACK_TIMING", core_m & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & c["style_inst"], sc0, 15, "l52_trail")
    add("I1_PB_TIGHT_SP10", "1_TRACK_TIMING", core_m & c["tr_ex20_3"] & c["pb_tight"] & c["no_crash"] & c["sp10_pos"], sc0, 15, "l52_trail")
    add("I1_PB_COOL5_SP10", "1_TRACK_TIMING", core_m & c["tr_ex5_cool"] & c["pb_dip"] & c["no_crash"] & c["sp10_pos"], sc0, 15, "l52_trail")
    add("I1_DUAL_TR20_SP10", "1_TRACK_TIMING", core_m & c["tr_ex20_3"] & c["dual_dip"] & c["no_crash"] & c["sp10_pos"], sc0, 15, "l52_trail")
    add("I1_BO_TR20_SP10", "1_TRACK_TIMING", core_m & c["tr_ex20_3"] & c["bo_trend"] & c["no_crash"] & c["sp10_pos"], sc0, 15, "l52_trail")

    # 2. Universe DNA & Conviction Variants
    add("I2_INST_ONLY_SP10", "2_DNA_CONV", c["hyg"] & c["amt5"] & c["u_inst_only"] & c["c_t12"] & c["elo_act"] & c["conv_core"] & c["rt12"] & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & c["sp10_pos"], sc0, 15, "l52_trail")
    add("I2_CONV_HIGH_SP10", "2_DNA_CONV", core_m & c["conv_high"] & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & c["sp10_pos"], sc_t, 15, "l52_trail")
    add("I2_CONV_SWEET_SP10", "2_DNA_CONV", core_m & c["conv_sweet"] & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & c["sp10_pos"], sc_t, 15, "l52_trail")
    add("I2_CONV_OR_RES_SP10", "2_DNA_CONV", c["hyg"] & c["amt5"] & c["u_inst_hyb"] & c["c_t12"] & c["elo_act"] & c["conv_or_res"] & c["rt12"] & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & c["sp10_pos"], sc0, 15, "l52_trail")
    add("I2_L1_DEDUP_SP10", "2_DNA_CONV", core_m & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & c["sp10_pos"], sc0, 15, "l52_trail", "l1_id")
    add("I2_TR5_SP10", "2_DNA_CONV", core_m & c["tr_ex20_5"] & c["pb_dip"] & c["no_crash"] & c["sp10_pos"], sc0, 15, "l52_trail")

    # 3. Turnover Tiers & Beta Gates
    m_sp = core_m & c["tr_ex20_3"] & c["pb_dip"] & c["sp10_pos"]
    add("I3_SP10_BETA_OK", "3_REGIME", m_sp & c["beta_ok"], sc0, 15, "l52_trail")
    add("I3_SP10_DD8", "3_REGIME", m_sp & c["dd8"], sc0, 15, "l52_trail")
    add("I3_SP10_GE13T_NC", "3_REGIME", m_sp & c["no_crash"] & (c["mkt"] >= 13000.0), sc0, 15, "l52_trail")
    add("I3_SP10_GE13T_BETA", "3_REGIME", m_sp & c["beta_ok"] & (c["mkt"] >= 13000.0), sc0, 15, "l52_trail")
    add("I3_SP10_GE17T_NC", "3_REGIME", m_sp & c["no_crash"] & (c["mkt"] >= 17000.0), sc0, 15, "l52_trail")
    add("I3_SP10_GE20T_NC", "3_REGIME", m_sp & c["no_crash"] & (c["mkt"] >= 20000.0), sc0, 15, "l52_trail")
    add("I3_ALL_GE13T_NC", "3_REGIME", core_m & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & (c["mkt"] >= 13000.0), sc0, 15, "l52_trail")
    add("I3_ALL_GE17T_NC", "3_REGIME", core_m & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & (c["mkt"] >= 17000.0), sc0, 15, "l52_trail")
    add("I3_ALL_GE20T_NC", "3_REGIME", core_m & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & (c["mkt"] >= 20000.0), sc0, 15, "l52_trail")
    add("I3_HYBRID_STYLE_OR_17T", "3_REGIME", core_m & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & (c["sp10_pos"] | (c["mkt"] >= 17000.0)), sc0, 15, "l52_trail")
    add("I3_HYBRID_STYLE_OR_13T", "3_REGIME", core_m & c["tr_ex20_3"] & c["pb_dip"] & c["no_crash"] & (c["sp10_pos"] | (c["mkt"] >= 13000.0)), sc0, 15, "l52_trail")

    # 4. Exit Horizon Grid on top DEV25 structures
    for nm_b, m_b in [("SP10_NC", m_sp & c["no_crash"]), ("GE13T_SP10", m_sp & c["no_crash"] & (c["mkt"] >= 13000.0))]:
        for h_d, ex_m in [(5, "l52_trail"), (10, "l52_trail"), (15, "l52_trail"), (20, "l52_trail"), (10, "close_n"), (15, "close_n"), (20, "close_n")]:
            add(f"I4_{nm_b}_{ex_m[:2].upper()}_{h_d}D", "4_HORIZON", m_b, sc0, h_d, ex_m)
    return specs


def run_dev25_only() -> None:
    """Strictly run DEV25 (<=2025-12-31) discovery with ZERO 2026 OOS peeking."""
    t0 = time.time()
    df_dev, px_dev, mkt_dev = load_all_pit_data(DEV_CUT)
    comp = compute_inst_components(df_dev)
    specs = build_dev25_specs(comp)
    rows = []
    for sp in specs:
        r, _, _ = eval_l6_d15(
            sp["name"], sp["group"], df_dev, sp["mask"], sp["score"],
            px_dev, mkt_dev, hold_d=sp["hd"], exit_mode=sp["exit"],
            end_date=DEV_CUT, l2_dedup_col=sp["dedup"],
        )
        rows.append(r)
    res_df = pd.DataFrame(rows).sort_values(["DEV25_EW80", "DEV25_1S80"], ascending=False)
    cols_show = ["Spec", "Group", "nDays", "DEV25_EW30", "DEV25_EW80", "DEV25_EW120", "FULL_EW80_Ex3", "DEV25_MDD80", "DEV25_WR80", "DEV25_Med80", "DEV25_1S80", "FULL_2S80", "MC50_80_Med", "MC50_80_P10"]
    cols_show = [c for c in cols_show if c in res_df.columns]
    print(f"=== DEV25 Discovery ({len(res_df)} specs, {time.time()-t0:.1f}s) ===")
    print(res_df[cols_show].to_string(index=False))
    res_df.to_csv(RD067_DIR / "l6_inst_dev25_discovery.csv", index=False)


def build_frozen_l6_inst_specs(c: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """5 DEV25-frozen L6_INST specs + 5d/10d/20T diagnostic controls (ZERO 2026 tuning)."""
    sc0 = c["sc_base"]
    core_m = c["hyg"] & c["amt5"] & c["u_inst_hyb"] & c["c_t12"] & c["elo_act"] & c["conv_core"] & c["rt12"] & c["tr_ex20_3"] & c["dual_dip"]
    core_inst = c["hyg"] & c["amt5"] & c["u_inst_only"] & c["c_t12"] & c["elo_act"] & c["conv_core"] & c["rt12"] & c["tr_ex20_3"] & c["dual_dip"]
    return [
        {"name": "L6_INST_DUAL_13T_BETA_15L", "group": "FROZEN_TOP5", "mask": core_m & c["beta_ok"] & (c["mkt"] >= 13000.0), "score": sc0, "hd": 15, "exit": "l52_trail", "dedup": None},
        {"name": "L6_INST_DUAL_13T_NC_15L", "group": "FROZEN_TOP5", "mask": core_m & c["no_crash"] & (c["mkt"] >= 13000.0), "score": sc0, "hd": 15, "exit": "l52_trail", "dedup": None},
        {"name": "L6_INST_ONLY_13T_NC_15L", "group": "FROZEN_TOP5", "mask": core_inst & c["no_crash"] & (c["mkt"] >= 13000.0), "score": sc0, "hd": 15, "exit": "l52_trail", "dedup": None},
        {"name": "L6_INST_DUAL_17T_BETA_15L", "group": "FROZEN_TOP5", "mask": core_m & c["beta_ok"] & (c["mkt"] >= 17000.0), "score": sc0, "hd": 15, "exit": "l52_trail", "dedup": None},
        {"name": "L6_INST_DUAL_13T_BETA_20L", "group": "FROZEN_TOP5", "mask": core_m & c["beta_ok"] & (c["mkt"] >= 13000.0), "score": sc0, "hd": 20, "exit": "l52_trail", "dedup": None},
        {"name": "L6_INST_13T_BETA_10L_CTRL", "group": "HORIZON_CTRL", "mask": core_m & c["beta_ok"] & (c["mkt"] >= 13000.0), "score": sc0, "hd": 10, "exit": "l52_trail", "dedup": None},
        {"name": "L6_INST_13T_BETA_5L_CTRL", "group": "HORIZON_CTRL", "mask": core_m & c["beta_ok"] & (c["mkt"] >= 13000.0), "score": sc0, "hd": 5, "exit": "l52_trail", "dedup": None},
        {"name": "L6_INST_DUAL_20T_BETA_15L", "group": "TIER_CTRL", "mask": core_m & c["beta_ok"] & (c["mkt"] >= 20000.0), "score": sc0, "hd": 15, "exit": "l52_trail", "dedup": None},
    ]


def verify_truncation_2024_full(df_full: pd.DataFrame, comp_full: dict[str, np.ndarray]) -> dict[str, Any]:
    """Verify exact 0.0000000000 drift when physically truncated to 2024-12-31."""
    df_tr, _, _ = load_all_pit_data(TRUNC_CUT)
    c_tr = compute_inst_components(df_tr)
    m_le = df_full["date"].astype(str).to_numpy() <= TRUNC_CUT
    m_lt = df_full["date"].astype(str).to_numpy() < TRUNC_CUT
    m_tr_lt = df_tr["date"].astype(str).to_numpy() < TRUNC_CUT
    assert int(m_le.sum()) == len(df_tr), f"Row mismatch: {m_le.sum()} vs {len(df_tr)}"
    num_cols = [
        "amt_yi", "abps", "amt_vs_ma20", "amt_vs_ma20_prev", "real_turn_20d",
        "hold_pct_float_full", "hold_mv_full_yi", "fund_full_cnt", "inst_survey_60d",
        "brok_cnt_90d", "wave_elo_score", "miss_streak", "daily_l2_ex5", "daily_l2_ex20",
        "track_inst_dna_score", "style_spread_10d", "mkt_amt_t1_yi",
    ]
    max_d = 0.0
    bad = []
    for col in num_cols:
        a = pd.to_numeric(df_full.loc[m_le, col], errors="coerce").fillna(-999.0).to_numpy(np.float64)
        b = pd.to_numeric(df_tr[col], errors="coerce").fillna(-999.0).to_numpy(np.float64)
        d = float(np.max(np.abs(a - b)))
        max_d = max(max_d, d)
        if d > 0.0:
            bad.append((col, d))
    # T+1 buyability/gap checked strictly < TRUNC_CUT (since 2024-12-31's T+1=2025-01-02 doesn't exist in truncated px)
    for col in ("buyable_t1o", "t1_open_gap_pct"):
        a = pd.to_numeric(df_full.loc[m_lt, col], errors="coerce").fillna(-999.0).to_numpy(np.float64)
        b = pd.to_numeric(df_tr.loc[m_tr_lt, col], errors="coerce").fillna(-999.0).to_numpy(np.float64)
        d = float(np.max(np.abs(a - b)))
        max_d = max(max_d, d)
        if d > 0.0:
            bad.append((col, d))
    sp_f = {s["name"]: (s["mask"], s["score"]) for s in build_frozen_l6_inst_specs(comp_full)}
    sp_t = {s["name"]: (s["mask"], s["score"]) for s in build_frozen_l6_inst_specs(c_tr)}
    flips = int(np.sum(sp_f["L6_INST_ONLY_13T_NC_15L"][0][m_le] != sp_t["L6_INST_ONLY_13T_NC_15L"][0]))
    sc_d = float(np.max(np.abs(sp_f["L6_INST_ONLY_13T_NC_15L"][1][m_le] - sp_t["L6_INST_ONLY_13T_NC_15L"][1])))
    res = {"pass": (max_d == 0.0 and flips == 0 and sc_d == 0.0), "rows_checked": int(len(df_tr)), "max_abs_diff": max_d, "mask_flips": flips, "score_diff": sc_d, "bad": bad}
    (RD067_DIR / "l6_inst_trunc24_verify.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    assert res["pass"], f"TRUNC_2024 FAILED: {res}"
    print(f"[TRUNC_2024_ZERO_DRIFT_PASS] rows={len(df_tr)} max_abs_diff={max_d:.1e} flips={flips} sc_diff={sc_d:.1e}")
    return res


def run_joint_plateau_50x(
    df: pd.DataFrame, px: dict[str, Any], mkt_ctx: dict[str, Any], hold_d: int = 15, end_date: str = FULL_END,
) -> dict[str, Any]:
    """50x +-10% simultaneous perturbation plateau check on frozen L6_INST_DUAL_13T_BETA_15L."""
    c = compute_inst_components(df)
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    cb80, cs80 = calc_fee_rates(80.0)
    rng = np.random.default_rng(20261214)

    hpf = df["hold_pct_float_full"].fillna(0.0).to_numpy(np.float64)
    hmv = df["hold_mv_full_yi"].fillna(0.0).to_numpy(np.float64)
    rt20 = df["real_turn_20d"].fillna(5.0).to_numpy(np.float64)
    l2_ex20 = df["daily_l2_ex20"].fillna(0.0).to_numpy(np.float64)
    chain_sc = df["chain_score"].fillna(20.0).to_numpy(np.float64)
    ret20 = df["ret_20d"].fillna(0.0).to_numpy(np.float64)
    ret5 = df["ret_5d"].fillna(0.0).to_numpy(np.float64)
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].fillna(1.0).to_numpy(np.float64)
    ret1 = df["ret"].fillna(0.0).to_numpy(np.float64)
    clv = df["clv"].fillna(0.5).to_numpy(np.float64)
    ret60 = df["ret_60d"].fillna(0.0).to_numpy(np.float64)
    dd120 = df["dd120"].fillna(-0.2).to_numpy(np.float64)
    l2_zt = df["daily_l2_zt_cnt"].fillna(0.0).to_numpy(np.float64)
    avm20_p = df["amt_vs_ma20_prev"].fillna(1.0).to_numpy(np.float64)
    c6_spike = (avm20_p < 1.5) & (avm20 >= 1.8)
    no_crash = ~(df["pol_deep_crash_flag"].fillna(False).to_numpy(bool))
    base_h = c["hyg"] & c["amt5"] & c["u_inst_only"] & c["c_t12"] & c["elo_act"] & no_crash & (l2_zt <= 2.0) & (~c6_spike) & (df["buyable_t1o"].to_numpy() == 1) & (df["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy())
    ent_ti, sig_ti, jj = df["ent_ti"].to_numpy(np.int32), df["sig_ti"].to_numpy(np.int32), df["j"].to_numpy(np.int32)
    ds, c6_v, tie_v, sc0 = df["date"].astype(str).to_numpy(), df["code6"].astype(str).to_numpy(), df["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4, c["sc_base"]
    m_924 = (ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)
    tr_cache: dict[tuple[int, int], tuple[int, np.ndarray, float]] = {}

    ew_f, s1_f, ew_26, s1_26 = [], [], [], []
    for _ in range(50):
        u = lambda lo, hi: float(rng.uniform(lo, hi))
        mk = (
            base_h & (c["mkt"] >= 13000.0 * u(0.9, 1.1))
            & (hpf >= 5.0 * u(0.9, 1.1)) & (hmv >= 10.0 * u(0.9, 1.1))
            & (rt20 <= 12.0 * u(0.9, 1.1)) & (l2_ex20 >= 0.03 * u(0.9, 1.1))
            & (chain_sc >= 25.0 * u(0.9, 1.1)) & (ret20 >= 0.05 * u(0.9, 1.1))
            & (
                ((ret5 <= 0.03 * u(0.9, 1.1)) & (dma20 >= -0.04 * u(0.9, 1.1)) & (dma20 <= 0.08 * u(0.9, 1.1)) & (avm20 >= 0.45 * u(0.9, 1.1)) & (avm20 <= 1.25 * u(0.9, 1.1)) & (ret1 >= -0.04) & (ret1 <= 0.035) & (ret60 <= 0.65) & (dd120 >= -0.22))
                | ((ret5 <= 0.06 * u(0.9, 1.1)) & (dma20 >= 0.0) & (dma20 <= 0.12 * u(0.9, 1.1)) & (avm20 >= 1.10 * u(0.9, 1.1)) & (avm20 <= 2.20 * u(0.9, 1.1)) & (ret1 >= 0.015) & (ret1 <= 0.075) & (clv >= 0.55) & (ret60 <= 0.60))
            )
            & (~m_924) & (ent_ti < i1_cut)
        )
        idxs = np.flatnonzero(mk)
        order = np.lexsort((c6_v[idxs], -tie_v[idxs], -sc0[idxs], ent_ti[idxs]))
        idxs_s = idxs[order]
        et_s = ent_ti[idxs_s]
        sp = np.flatnonzero(np.diff(et_s)) + 1
        d_r: list[list[float]] = [[] for _ in range(i1_cut + 1)]
        tr80: dict[int, tuple[int, np.ndarray, float, int]] = {}
        for s_i in np.concatenate([[0], sp]):
            r0 = int(idxs_s[s_i])
            et = int(et_s[s_i])
            if CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI:
                continue
            k = (et, int(jj[r0]))
            if k not in tr_cache:
                tr_cache[k] = ref._trace_trade_px(px, int(jj[r0]), et, i1_cut, hold_d, float(px["ao"][et, int(jj[r0])]), cb80, cs80)
            ex_t, dr_t, net_t = tr_cache[k]
            tr80[et] = (ex_t, dr_t, net_t, int(sig_ti[r0]))
            for si, rv in enumerate(dr_t):
                if et + si <= i1_cut:
                    d_r[et + si].append(float(rv))
        p80 = np.array([float(np.mean(x)) if x else 0.0 for x in d_r], dtype=np.float64)
        ew_f.append(float(np.prod(1.0 + p80[i0_full:])))
        ew_26.append(float(np.prod(1.0 + p80[i0_o26:])))
        s1_f.append(ref._replay_single_slot(tr80, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_full, i1_cut, 0)["mult"])
        s1_26.append(ref._replay_single_slot(tr80, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_o26, i1_cut, 0)["mult"])
    return {
        "Joint50_EW80_Med": round(float(np.median(ew_f)), 2), "Joint50_EW80_P10": round(float(np.percentile(ew_f, 10)), 2),
        "Joint50_1S80_Med": round(float(np.median(s1_f)), 2), "Joint50_1S80_P10": round(float(np.percentile(s1_f, 10)), 2),
        "Joint50_OOS26_EW80_Med": round(float(np.median(ew_26)), 2), "Joint50_OOS26_1S80_Med": round(float(np.median(s1_26)), 2),
    }


def export_candidates_parquet(
    df: pd.DataFrame, px: dict[str, Any], sp: dict[str, Any], top_k: int = 10,
) -> pd.DataFrame:
    """Export strictly PIT daily scored & top-ranked L6_INST candidates (zero fwd_* / forbidden cols)."""
    dates = px["dates"]
    i1_cut = len(dates) - 1
    ds = df["date"].astype(str).to_numpy()
    ent_ti = df["ent_ti"].to_numpy(np.int32)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    m_924 = (ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)
    m_ok = sp["mask"] & buy_ok & (ent_ti <= i1_cut) & (~m_924) & (gap >= -2.0) & (gap <= 4.5)
    sub = df.loc[m_ok].copy()
    sub["score"] = sp["score"][m_ok].astype(np.float64)
    sub["sig_date"] = sub["date"].astype(str)
    sub["ent_date"] = np.array([str(dates[i]) for i in sub["ent_ti"].to_numpy(np.int32)], dtype=object)
    sub["hold_days"] = int(sp["hd"])
    sub["exit_mode"] = str(sp["exit"])
    sub["spec_name"] = str(sp["name"])
    sub = sub.sort_values(["sig_date", "score", "abps", "code6"], ascending=[True, False, False, True]).reset_index(drop=True)
    sub["rank_in_day"] = sub.groupby("sig_date").cumcount() + 1
    sub = sub[sub["rank_in_day"] <= top_k].reset_index(drop=True)

    keep_cols = [
        "sig_date", "ent_date", "sig_ti", "ent_ti", "j", "code6", "name",
        "l1_id", "l1_name", "l2_id", "l2_name", "buyer_dna_tag", "core_tier",
        "wave_elo_score", "miss_streak", "hold_pct_float_full", "hold_mv_full_yi",
        "fund_full_cnt", "amt_yi", "abps", "float_mv_yi", "real_turn_20d",
        "mkt_amt_t1_yi", "market_style_regime", "beta_usable_flag",
        "t1_open_gap_pct", "buyable_t1o", "score", "rank_in_day",
        "hold_days", "exit_mode", "spec_name",
    ]
    out = sub[keep_cols].copy()
    assert not any(c.lower() in FORBIDDEN_COLS or c.lower().startswith("fwd_") for c in out.columns)
    assert int(out["code6"].astype(str).map(_is_bj).sum()) == 0
    out_p = RD067_DIR / "l6_inst_candidates_pit_5y.parquet"
    tmp_p = out_p.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), tmp_p, compression="zstd")
    tmp_p.replace(out_p)
    print(f"[EXPORT] {out_p.name}: rows={len(out)}, days={out['sig_date'].nunique()}, rank1={int((out['rank_in_day']==1).sum())}")
    return out


def audit_bench5_leaders(df: pd.DataFrame, cand_df: pd.DataFrame, tdf: pd.DataFrame) -> dict[str, Any]:
    """Audit capture of 中科飞测/华丰科技/深南电路/新易盛/兴业银锡 in pool, candidates, and Top-1 trades."""
    out: dict[str, Any] = {}
    for c6, nm in BENCH_5:
        c26 = cand_df[(cand_df["code6"] == c6) & (cand_df["sig_date"] >= "2026-01-01")]
        tr_all = tdf[tdf["code6"] == c6]
        tr_26 = tr_all[tr_all["sig_date"] >= "2026-01-01"]
        out[f"{c6}_{nm}"] = {
            "cand_5y_days": int((cand_df["code6"] == c6).sum()),
            "cand_2026_days": int(len(c26)),
            "cand_2026_rank1": int((c26["rank_in_day"] == 1).sum()),
            "top1_trades_5y": int(len(tr_all)),
            "top1_trades_2026": int(len(tr_26)),
            "top1_2026_rets_pct": [round(float(x * 100.0), 2) for x in tr_26["ret"].tolist()],
            "top1_2026_dates": tr_26["sig_date"].tolist(),
            "top1_5y_mean_pct": round(float(tr_all["ret"].mean() * 100.0), 2) if len(tr_all) else None,
        }
    return out


def run_full_unbox() -> None:
    """Verify 2024-12-31 zero-drift, run SINGLE blind 2026 OOS unboxing on frozen specs, and export."""
    t0 = time.time()
    df_full, px_full, mkt_full = load_all_pit_data(FULL_END)
    comp_full = compute_inst_components(df_full)
    trunc_res = verify_truncation_2024_full(df_full, comp_full)

    specs = build_frozen_l6_inst_specs(comp_full)
    rows: list[dict[str, Any]] = []
    tdfs: dict[str, pd.DataFrame] = {}
    for sp in specs:
        r, tdf, _ = eval_l6_d15(
            sp["name"], sp["group"], df_full, sp["mask"], sp["score"],
            px_full, mkt_full, hold_d=sp["hd"], exit_mode=sp["exit"],
            end_date=FULL_END, l2_dedup_col=sp["dedup"],
        )
        rows.append(r)
        tdfs[sp["name"]] = tdf
    res_df = pd.DataFrame(rows)
    res_df.to_csv(RD067_DIR / "l6_inst_results.csv", index=False)

    # Export primary frozen winner (highest DEV25 & OOS26 winner: L6_INST_ONLY_13T_NC_15L)
    primary_sp = specs[2]
    cand_df = export_candidates_parquet(df_full, px_full, primary_sp, top_k=10)
    jp = run_joint_plateau_50x(df_full, px_full, mkt_full, hold_d=primary_sp["hd"], end_date=FULL_END)
    b5 = audit_bench5_leaders(df_full, cand_df, tdfs[primary_sp["name"]])
    summary = {"trunc24": trunc_res, "joint_plateau_50x": jp, "bench5": b5, "elapsed_sec": round(time.time() - t0, 1)}
    (RD067_DIR / "l6_inst_audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    cols_p = ["Spec", "nDays", "DEV25_EW80", "26H1_EW80", "26_07_EW80", "26_0812_EW80", "OOS26_EW80", "FULL_EW80", "FULL_EW80_Ex3", "FULL_1S80", "OOS26_1S80", "FULL_2S80", "MC50_80_Med", "MC50_80_P10"]
    print("=== SINGLE BLIND 2026 OOS UNBOXING ===")
    print(res_df[[c for c in cols_p if c in res_df.columns]].to_string(index=False))
    print("Joint50:", jp)
    print("Bench5:", json.dumps(b5, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full", choices=["dev25", "full"])
    args = ap.parse_args()
    if args.mode == "dev25":
        run_dev25_only()
    else:
        run_full_unbox()

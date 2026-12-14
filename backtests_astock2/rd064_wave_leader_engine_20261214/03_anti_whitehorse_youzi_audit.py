#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_anti_whitehorse_youzi_audit.py — 5Y Full-Market Anti-White-Horse Youzi Mid-Cap Audit & PIT Feature Builder."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
DEFAULT_OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
FORBIDDEN_COLS = {
    "pe", "ps", "pb", "roe", "roa", "gross_margin", "net_margin",
    "pe_ttm", "fwd_pe", "fwd_ps", "pb_mrq", "target_price", "rating",
    "eps_pred", "pe_pred", "dividend_yield", "valuation", "low_vol",
    "vol_20d", "volatility_20d", "beta", "ev_ebitda", "peg",
}


def _round2(x: np.ndarray) -> np.ndarray:
    return np.floor(x.astype(np.float64) * 100.0 + 0.5 + 1e-9) / 100.0


def _is_bj(code: Any) -> bool:
    s = str(code).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def compute_anti_whitehorse_score(
    fund_full_cnt: np.ndarray,
    float_mv_yi: np.ndarray,
    amt_yi: np.ndarray,
    real_turn_20d: np.ndarray,
    zt_cnt_60d: np.ndarray,
    dd120: np.ndarray,
    pos60: np.ndarray,
    lhb_lasa_5d: np.ndarray,
) -> np.ndarray:
    """Strictly DEV25-frozen 0..100 score favoring mid-cap active youzi dragons over crowded white horses & shells."""
    ffc = np.nan_to_num(fund_full_cnt.astype(np.float64), nan=0.0)
    mv = np.nan_to_num(float_mv_yi.astype(np.float64), nan=0.0)
    am = np.nan_to_num(amt_yi.astype(np.float64), nan=0.0)
    rt = np.nan_to_num(real_turn_20d.astype(np.float64), nan=0.0)
    zt = np.nan_to_num(zt_cnt_60d.astype(np.float64), nan=0.0)
    dd = np.nan_to_num(dd120.astype(np.float64), nan=0.0)
    p60 = np.nan_to_num(pos60.astype(np.float64), nan=0.5)
    la = np.nan_to_num(lhb_lasa_5d.astype(np.float64), nan=0.0)

    s_fund = np.where(ffc < 10.0, 5.0 + 0.7 * ffc,
             np.where(ffc < 50.0, 12.0 + 18.0 * (ffc - 10.0) / 40.0,
             np.where(ffc <= 200.0, 30.0,
             np.where(ffc <= 300.0, 30.0 - 18.0 * (ffc - 200.0) / 100.0,
             np.maximum(0.0, 12.0 - 12.0 * np.minimum(1.0, (ffc - 300.0) / 200.0))))))
    s_mv = np.where(mv < 40.0, 8.0 * np.clip(mv / 40.0, 0.0, 1.0),
           np.where(mv < 60.0, 8.0 + 12.0 * (mv - 40.0) / 20.0,
           np.where(mv <= 160.0, 20.0,
           np.where(mv <= 300.0, 20.0 - 16.0 * (mv - 160.0) / 140.0,
           np.maximum(0.0, 4.0 - 4.0 * np.minimum(1.0, (mv - 300.0) / 300.0))))))
    s_liq = 5.0 * np.clip((am - 2.0) / 6.0, 0.0, 1.0)
    s_rt = np.where(rt < 1.5, 6.0,
           np.where(rt < 4.0, 6.0 + 14.0 * (rt - 1.5) / 2.5,
           np.where(rt <= 8.5, 20.0,
           np.where(rt <= 16.0, 20.0 - 16.0 * (rt - 8.5) / 7.5,
           np.maximum(0.0, 4.0 - 4.0 * np.minimum(1.0, (rt - 16.0) / 10.0))))))
    s_zt = np.where(zt == 0, 3.0, np.where(zt <= 2, 5.0, np.where(zt == 3, 2.5, 0.0)))
    s_dd = 12.0 * np.clip((-dd - 0.05) / 0.35, 0.0, 1.0)
    s_p60 = 4.0 * np.clip((0.90 - p60) / 0.55, 0.0, 1.0)
    s_la = 4.0 * (1.0 - np.clip((la - 5.0) / 20.0, 0.0, 1.0))
    return np.clip(s_fund + s_mv + s_liq + s_rt + s_zt + s_dd + s_p60 + s_la, 0.0, 100.0).astype(np.float32)


def classify_archetype(
    fund_full_cnt: np.ndarray,
    float_mv_yi: np.ndarray,
    amt_yi: np.ndarray,
    zt_cnt_60d: np.ndarray,
    real_turn_20d: np.ndarray,
    is_financial: np.ndarray,
) -> np.ndarray:
    """MECE 4 Non-Financial Archetypes + F_金融权重 tag."""
    cond_a = (fund_full_cnt >= 300.0) | (float_mv_yi >= 300.0)
    cond_d = (~cond_a) & ((float_mv_yi < 40.0) | (amt_yi < 3.0))
    cond_b = (
        (~cond_a)
        & (~cond_d)
        & (float_mv_yi >= 40.0)
        & (float_mv_yi < 250.0)
        & (fund_full_cnt < 250.0)
        & (amt_yi >= 5.0)
        & ((zt_cnt_60d >= 2.0) | (real_turn_20d >= 6.0))
    )
    tag = np.select(
        [is_financial, cond_a, cond_b, cond_d],
        ["F_金融权重", "A_公募重仓老白马", "B_游资中腰活龙", "D_缩量微盘壳"],
        default="C_沉闷低公募中腰",
    )
    return tag.astype(object)


def load_price_hub(cutoff: str) -> dict[str, Any]:
    """Load 2020-warmed non-BJ active + delisted daily bars strictly <= cutoff."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"]
    flt = [("date", ">=", pd.Timestamp("2020-01-01")), ("date", "<=", pd.Timestamp(cutoff))]
    dfs: list[pd.DataFrame] = []
    delisted_codes: set[str] = set()
    for fn, is_del in (("a_daily.parquet", False), ("a_delisted_daily.parquet", True)):
        p = DATA_DIR / "cn_hk_price_db" / fn
        if not p.exists():
            continue
        df = pq.read_table(p, columns=cols, filters=flt).to_pandas()
        df["ticker"] = df["ticker"].astype(str)
        df = df[~df["ticker"].str.upper().str.endswith(".BJ")].copy()
        df["code6"] = df["ticker"].str[:6].str.zfill(6)
        df = df[~df["code6"].str.startswith(("4", "8", "92"))].copy()
        if is_del:
            delisted_codes.update(df["code6"].unique().tolist())
        dfs.append(df)
    px_df = pd.concat(dfs, ignore_index=True)
    px_df["ds"] = pd.to_datetime(px_df["date"]).dt.strftime("%Y-%m-%d")
    px_df = px_df.sort_values(["code6", "ds"]).drop_duplicates(["code6", "ds"], keep="last").reset_index(drop=True)
    del dfs

    all_dates = np.array(sorted(px_df["ds"].unique()), dtype="<U10")
    all_codes = np.array(sorted(px_df["code6"].unique()), dtype="<U6")
    d2i = {str(d): i for i, d in enumerate(all_dates)}
    c2j = {str(c): j for j, c in enumerate(all_codes)}
    T, N = len(all_dates), len(all_codes)

    ao = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    rc = np.full((T, N), np.nan, dtype=np.float32)
    rh = np.full((T, N), np.nan, dtype=np.float32)
    rl = np.full((T, N), np.nan, dtype=np.float32)
    qf = np.full((T, N), np.nan, dtype=np.float32)
    amt = np.zeros((T, N), dtype=np.float32)
    ht = np.zeros((T, N), dtype=bool)

    ti = px_df["ds"].map(d2i).to_numpy(np.int32)
    jj = px_df["code6"].map(c2j).to_numpy(np.int32)
    cl_v = px_df["close"].to_numpy(np.float32)
    op_v = px_df["open"].to_numpy(np.float32)
    hi_v = px_df["high"].to_numpy(np.float32)
    lo_v = px_df["low"].to_numpy(np.float32)
    vl_v = px_df["volume"].to_numpy(np.float32)
    ac_v = px_df["adj_close"].to_numpy(np.float32)
    qf_v = px_df["qfq_factor"].to_numpy(np.float32)
    am_v = px_df["amount"].to_numpy(np.float32)
    ok = np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(op_v) & (op_v > 0) & np.isfinite(vl_v) & (vl_v > 0)
    ac_u = np.where(np.isfinite(ac_v) & (ac_v > 0), ac_v, cl_v).astype(np.float32)
    qr = np.where(ok & (cl_v > 0), ac_u / cl_v, np.nan).astype(np.float32)
    tp, jp = ti[ok], jj[ok]
    ht[tp, jp] = True
    ao[tp, jp] = (op_v[ok] * qr[ok]).astype(np.float32)
    ah[tp, jp] = (hi_v[ok] * qr[ok]).astype(np.float32)
    al[tp, jp] = (lo_v[ok] * qr[ok]).astype(np.float32)
    ac[tp, jp] = ac_u[ok]
    rc[tp, jp], rh[tp, jp], rl[tp, jp] = cl_v[ok], hi_v[ok], lo_v[ok]
    qf[tp, jp] = np.where(np.isfinite(qf_v[ok]) & (qf_v[ok] > 0), qf_v[ok], 1.0 / np.maximum(qr[ok], 1e-6))
    amt[tp, jp] = np.nan_to_num(am_v[ok], 0.0) / 1e8
    del px_df
    gc.collect()

    ac_ff = ac.copy()
    for t in range(1, T):
        m = np.isnan(ac_ff[t]) & np.isfinite(ac_ff[t - 1])
        if m.any():
            ac_ff[t, m] = ac_ff[t - 1, m]
    pac = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])
    ret1 = np.where(ht & np.isfinite(pac) & (pac > 0), ac / pac - 1.0, np.nan).astype(np.float32)
    hi120 = pd.DataFrame(ah).rolling(120, min_periods=20).max().to_numpy(np.float32)
    hi60 = pd.DataFrame(ah).rolling(60, min_periods=20).max().to_numpy(np.float32)
    lo60 = pd.DataFrame(al).rolling(60, min_periods=20).min().to_numpy(np.float32)
    dd120 = (ac / np.maximum(hi120, 1e-6) - 1.0).astype(np.float32)
    pos60 = ((ac - lo60) / np.maximum(hi60 - lo60, 1e-6)).astype(np.float32)
    return {
        "dates": all_dates, "codes": all_codes, "d2i": d2i, "c2j": c2j, "T": T, "N": N,
        "delisted_codes": delisted_codes, "ao": ao, "ac": ac, "ac_ff": ac_ff, "pac": pac,
        "rc": rc, "rh": rh, "rl": rl, "qf": qf, "amt": amt, "ht": ht,
        "ret1": ret1, "dd120": dd120, "pos60": pos60,
    }


def attach_pit_features(px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Attach strictly PIT flow/chip, semi-annual fund_full_cnt, execution masks, and mkt_amt_yi <= cutoff."""
    T, N = int(px["T"]), int(px["N"])
    all_dates, all_codes, d2i, c2j = px["dates"], px["codes"], px["d2i"], px["c2j"]
    ht, ao, ac_ff, pac = px["ht"], px["ao"], px["ac_ff"], px["pac"]
    rc, rh, rl, qf, amt = px["rc"], px["rh"], px["rl"], px["qf"], px["amt"]

    sfc_cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "turn_20d_mean", "lock_top10_pct",
        "real_free_mcap_yi", "float_mv_yi", "zt_cnt_60d", "lhb_lasa_buy_pct", "lhb_youzi_net_yi", "rzjme_yi",
    ]
    sfc = pd.read_parquet(DATA_DIR / "feature_store/stock_flow_chip_pit.parquet", columns=sfc_cols, filters=[("date", "<=", cutoff)])
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    sfc["ds"] = sfc["date"].astype(str).str[:10]
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    s_ti = sfc["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
    s_jj = sfc["c6"].map(c2j).fillna(-1).to_numpy(np.int32)
    sok = (s_ti >= 0) & (s_jj >= 0)
    s_ti, s_jj, sfc = s_ti[sok], s_jj[sok], sfc.loc[sok]

    is_st = np.zeros((T, N), dtype=bool)
    ld_m = np.zeros((T, N), dtype=np.float32)
    fmv_m = np.full((T, N), np.nan, dtype=np.float32)
    rt20_m = np.full((T, N), np.nan, dtype=np.float32)
    zt60_m = np.zeros((T, N), dtype=np.float32)
    lasa_m = np.zeros((T, N), dtype=np.float32)
    yz_m = np.zeros((T, N), dtype=np.float32)
    rz_m = np.zeros((T, N), dtype=np.float32)

    is_st[s_ti, s_jj] = sfc["is_st"].fillna(False).to_numpy(bool)
    ld_m[s_ti, s_jj] = sfc["listed_days"].fillna(0.0).to_numpy(np.float32)
    rf, fm = sfc["real_free_mcap_yi"].to_numpy(np.float32), sfc["float_mv_yi"].to_numpy(np.float32)
    fmv_m[s_ti, s_jj] = np.where(np.isfinite(rf) & (rf >= 1.0), rf, fm)
    lp = np.clip(sfc["lock_top10_pct"].fillna(0.0).to_numpy(np.float32), 0.0, 92.0)
    rt20_m[s_ti, s_jj] = (sfc["turn_20d_mean"].fillna(0.0).to_numpy(np.float32) / np.maximum(0.08, 1.0 - lp / 100.0)).astype(np.float32)
    zt60_m[s_ti, s_jj] = sfc["zt_cnt_60d"].fillna(0.0).to_numpy(np.float32)
    lasa_m[s_ti, s_jj] = sfc["lhb_lasa_buy_pct"].fillna(0.0).to_numpy(np.float32)
    yz_m[s_ti, s_jj] = sfc["lhb_youzi_net_yi"].fillna(0.0).to_numpy(np.float32)
    rz_m[s_ti, s_jj] = sfc["rzjme_yi"].fillna(0.0).to_numpy(np.float32)
    del sfc
    gc.collect()

    lasa_5d = pd.DataFrame(lasa_m).rolling(5, min_periods=1).max().to_numpy(np.float32)
    yz_5d = pd.DataFrame(yz_m).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    amt_5d = pd.DataFrame(amt).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    rz_5d = pd.DataFrame(rz_m).rolling(5, min_periods=1).sum().to_numpy(np.float32)
    margin_5d_to_amt = (rz_5d / np.maximum(amt_5d, 0.5)).astype(np.float32)

    is20 = np.array([str(c).startswith(("300", "301", "688", "689")) for c in all_codes], dtype=bool)
    lim = np.where(is_st, np.where(is20[None, :], 0.20, np.where(all_dates[:, None] < "2026-07-06", 0.05, 0.10)), np.where(is20[None, :], 0.20, 0.10)).astype(np.float32)
    ref_pc = pac * qf
    zt_px = _round2(ref_pc * (1.0 + lim)).astype(np.float32)
    dt_px = _round2(ref_pc * (1.0 - lim)).astype(np.float32)
    eq_hl = np.abs(rh - rl) <= np.maximum(rh * 1e-4, 1e-4)
    op_ret = np.where(pac > 0, ao / pac - 1.0, np.nan).astype(np.float32)
    yizi = eq_hl & (np.isfinite(zt_px) & (rc >= zt_px - 0.005))
    zto = np.isfinite(zt_px) & (op_ret >= lim - 0.0025)
    ydt = eq_hl & (op_ret <= -lim + 0.0025)
    buyable_o = ht & (~is_st) & (~yizi) & (~zto) & np.isfinite(ao) & (ao > 0)
    sellable_o = ht & (~ydt) & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (op_ret > -lim + 0.0025)
    next_sell_px = np.nan_to_num(ac_ff[T - 1], nan=0.0)[None, :].repeat(T, axis=0).astype(np.float32)
    for t in range(T - 2, -1, -1):
        next_sell_px[t] = np.where(sellable_o[t], ao[t], next_sell_px[t + 1])

    fh = pd.read_parquet(DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", columns=["code", "report_date", "pit_avail_date", "fund_cnt"])
    fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rd"] = fh["report_date"].astype(str).str[:10]
    fh["j"] = fh["code"].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    fh = fh[(fh["av"] <= cutoff) & (fh["j"] >= 0)].sort_values(["j", "av", "rd"])
    fund_cnt_m = np.zeros((T, N), dtype=np.float32)
    fund_full_m = np.zeros((T, N), dtype=np.float32)
    for jv, grp in fh.groupby("j", sort=False):
        ji = int(jv)
        for g_sub, out_m in ((grp, fund_cnt_m), (grp[grp["rd"].str[5:7].isin(["06", "12"])], fund_full_m)):
            if g_sub.empty:
                continue
            avs = g_sub["av"].to_numpy("<U10")
            idxs = np.searchsorted(all_dates, avs, side="left")
            vals = np.nan_to_num(g_sub["fund_cnt"].to_numpy(np.float32), nan=0.0)
            for k in range(len(idxs)):
                s_i, e_i = int(idxs[k]), (int(idxs[k + 1]) if k + 1 < len(idxs) else T)
                if s_i < T and e_i > s_i:
                    out_m[s_i:e_i, ji] = vals[k]
            pre = avs <= str(all_dates[0])
            if pre.any() and (int(idxs[0]) if len(idxs) else T) > 0:
                out_m[: (int(idxs[0]) if len(idxs) else T), ji] = vals[int(np.flatnonzero(pre)[-1])]
    del fh

    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    fin_c6 = set(tm[tm["sw1"].isin(["银行", "非银金融"])]["code6"].astype(str).str.zfill(6))
    is_fin = np.array([str(c) in fin_c6 for c in all_codes], dtype=bool)
    mr = pd.read_parquet(DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date", "mkt_amt_yi"], filters=[("trade_date", "<=", cutoff)]).drop_duplicates("trade_date")
    mkt_amt_map = dict(zip(mr["trade_date"].astype(str).str[:10], mr["mkt_amt_yi"].astype(float)))
    return {
        "is_st": is_st, "ld_m": ld_m, "fmv_m": fmv_m, "rt20_m": rt20_m, "zt60_m": zt60_m,
        "lasa_5d": lasa_5d, "yz_5d": yz_5d, "margin_5d": margin_5d_to_amt, "is20": is20,
        "buyable_o": buyable_o, "next_sell_px": next_sell_px,
        "fund_cnt_m": fund_cnt_m, "fund_full_m": fund_full_m,
        "is_fin": is_fin, "mkt_amt_map": mkt_amt_map,
    }
def build_and_save_feature_parquet(px: dict[str, Any], feat: dict[str, Any], out_path: Path) -> pd.DataFrame:
    """Build strictly-PIT daily anti_whitehorse_score_pit_5y.parquet (2021-01-04..cutoff) with atomic write."""
    all_dates, all_codes, ht = px["dates"], px["codes"], px["ht"]
    t0_idx = int(np.searchsorted(all_dates, "2021-01-04"))
    ti_nz, jj_nz = np.nonzero(ht[t0_idx:])
    ti_nz = (ti_nz + t0_idx).astype(np.int32)
    jj_nz = jj_nz.astype(np.int32)

    fmv = feat["fmv_m"][ti_nz, jj_nz].astype(np.float32)
    ffc = feat["fund_full_m"][ti_nz, jj_nz].astype(np.int32)
    fc = feat["fund_cnt_m"][ti_nz, jj_nz].astype(np.int32)
    amt_y = px["amt"][ti_nz, jj_nz].astype(np.float32)
    zt60 = feat["zt60_m"][ti_nz, jj_nz].astype(np.int16)
    rt20 = feat["rt20_m"][ti_nz, jj_nz].astype(np.float32)
    dd120 = px["dd120"][ti_nz, jj_nz].astype(np.float32)
    pos60 = px["pos60"][ti_nz, jj_nz].astype(np.float32)
    la5 = feat["lasa_5d"][ti_nz, jj_nz].astype(np.float32)
    yz5 = feat["yz_5d"][ti_nz, jj_nz].astype(np.float32)
    mg5 = feat["margin_5d"][ti_nz, jj_nz].astype(np.float32)
    is_fin = feat["is_fin"][jj_nz]
    is_st = feat["is_st"][ti_nz, jj_nz]
    is_20 = feat["is20"][jj_nz].astype(np.int8)
    delist_mask = np.array([str(c) in px["delisted_codes"] for c in all_codes], dtype=bool)[jj_nz]

    arch = classify_archetype(ffc.astype(np.float64), fmv.astype(np.float64), amt_y.astype(np.float64),
                              zt60.astype(np.float64), rt20.astype(np.float64), is_fin)
    score = compute_anti_whitehorse_score(ffc, fmv, amt_y, rt20, zt60, dd120, pos60, la5)

    out_df = pd.DataFrame({
        "date": all_dates[ti_nz],
        "code6": all_codes[jj_nz],
        "is_delisted": delist_mask,
        "is_st": is_st,
        "is_financial": is_fin,
        "is_20cm": is_20,
        "float_mv_yi": fmv,
        "fund_full_cnt": ffc,
        "fund_cnt": fc,
        "amt_yi": amt_y,
        "zt_cnt_60d": zt60,
        "real_turn_20d": rt20,
        "dd120": dd120,
        "pos60": pos60,
        "lhb_lasa_5d": la5,
        "youzi_net_5d": yz5,
        "margin_net_5d_to_amt": mg5,
        "archetype_tag": arch,
        "anti_whitehorse_youzi_score": score,
    })
    assert not any(c.lower() in FORBIDDEN_COLS or c.lower().startswith("fwd_") for c in out_df.columns)
    assert int(out_df["code6"].map(_is_bj).sum()) == 0
    tmp_p = out_path.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), tmp_p, compression="zstd")
    tmp_p.replace(out_path)
    return out_df


def _summ_group(g: pd.DataFrame) -> dict[str, Any]:
    r5 = g["r5"].dropna().to_numpy(np.float64)
    r10 = g["r10"].dropna().to_numpy(np.float64)
    r20 = g["r20"].dropna().to_numpy(np.float64)
    if len(r10) == 0:
        return {"n": 0}
    top3 = np.argsort(r10)[-3:] if len(r10) > 3 else np.array([], dtype=int)
    r10_ex3 = np.delete(r10, top3) if len(r10) > 3 else r10
    return {
        "n": int(len(g)),
        "r5_mean_pct": round(float(np.mean(r5) * 100.0), 3) if len(r5) else np.nan,
        "r5_wr_pct": round(float(np.mean(r5 > 0) * 100.0), 2) if len(r5) else np.nan,
        "r10_mean_pct": round(float(np.mean(r10) * 100.0), 3),
        "r10_med_pct": round(float(np.median(r10) * 100.0), 3),
        "r10_wr_pct": round(float(np.mean(r10 > 0) * 100.0), 2),
        "r10_extop3_pct": round(float(np.mean(r10_ex3) * 100.0), 3),
        "beat_track_med_pct": round(float(g["beat_med10"].mean() * 100.0), 2),
        "r10_p10_pct": round(float(np.percentile(r10, 10) * 100.0), 3),
        "r10_p90_pct": round(float(np.percentile(r10, 90) * 100.0), 3),
        "r20_mean_pct": round(float(np.mean(r20) * 100.0), 3) if len(r20) else np.nan,
        "r20_wr_pct": round(float(np.mean(r20 > 0) * 100.0), 2) if len(r20) else np.nan,
    }


def run_rally_start_audit(px: dict[str, Any], feat: dict[str, Any], cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detect causal 82-track rally starts & evaluate 4 Non-Financial Archetypes + curves strictly PIT."""
    T, all_dates, all_codes = int(px["T"]), px["dates"], px["codes"]
    ht, ao, ret1, amt = px["ht"], px["ao"], px["ret1"], px["amt"]
    is_st, ld_m, is_fin = feat["is_st"], feat["ld_m"], feat["is_fin"]
    buyable_o, next_sell_px = feat["buyable_o"], feat["next_sell_px"]
    ew_mkt = np.nan_to_num(np.nanmean(np.where(ht & (~is_st) & (ld_m >= 20), ret1, np.nan), axis=1), nan=0.0)

    ml = pd.read_parquet(
        DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet",
        columns=["as_of_date", "code6", "l1_id", "l2_id", "core_tier"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    ml["j"] = ml["code6"].astype(str).str.zfill(6).map(px["c2j"]).fillna(-1).astype(np.int32)
    ml = ml[(ml["j"] >= 0) & (~ml["l1_id"].isin(["ML_BANK_HIGH_DIVIDEND", "ML_BROKER_INSURANCE_FINTECH"])) & ml["core_tier"].str.startswith(("T1", "T2"))].copy()
    eom_arr = np.array(sorted(ml["as_of_date"].unique()), dtype="<U10")
    l2_list = sorted(ml["l2_id"].unique())
    l2_to_k = {l2: k for k, l2 in enumerate(l2_list)}
    eom_groups = {ed: {l2: g["j"].to_numpy(np.int32) for l2, g in grp.groupby("l2_id", sort=False)} for ed, grp in ml.groupby("as_of_date", sort=True)}

    t_start = int(np.searchsorted(all_dates, "2021-02-01"))
    l2_ret = np.full((T, len(l2_list)), np.nan, dtype=np.float32)
    for t in range(t_start, T):
        pos = int(np.searchsorted(eom_arr, str(all_dates[t]), side="left")) - 1
        if pos < 0:
            continue
        for l2, js in eom_groups[str(eom_arr[pos])].items():
            r = ret1[t, js]
            v = np.isfinite(r) & (~is_st[t, js]) & (ld_m[t, js] >= 20)
            if v.sum() >= 3:
                l2_ret[t, l2_to_k[l2]] = float(np.mean(r[v]))

    c_buy, c_sell = 0.00375, 0.00425  # exact 80bps round-trip
    mkt_idx = np.cumprod(1.0 + ew_mkt)
    events: list[tuple[Any, ...]] = []
    for k, l2 in enumerate(l2_list):
        idx = np.cumprod(1.0 + np.nan_to_num(l2_ret[:, k], nan=0.0))
        in_wave, peak_val, days_no_pk = False, 0.0, 0
        for t in range(t_start + 10, T - 6):
            if np.isnan(l2_ret[t, k]):
                continue
            if not in_wave:
                t0_w = max(t_start, t - 20)
                tr_i = t0_w + int(np.argmin(idx[t0_w:t]))
                gain = idx[t] / max(idx[tr_i], 1e-6) - 1.0
                mkt_gain = mkt_idx[t] / max(mkt_idx[tr_i], 1e-6) - 1.0
                if gain >= 0.08 and (gain - mkt_gain) >= 0.035:
                    in_wave, peak_val, days_no_pk = True, idx[t], 0
                    d = str(all_dates[t])
                    pos = int(np.searchsorted(eom_arr, d, side="left")) - 1
                    js = eom_groups[str(eom_arr[pos])].get(l2, np.array([], dtype=np.int32))
                    for jv in js:
                        if not ht[t, jv] or is_st[t, jv] or ld_m[t, jv] < 20 or is_fin[jv]:
                            continue
                        ent = t + 1
                        if ent >= T - 1 or not buyable_o[ent, jv]:
                            continue
                        p_in = float(ao[ent, jv])
                        r5 = (float(next_sell_px[ent + 5, jv]) * (1 - c_sell)) / (p_in * (1 + c_buy)) - 1.0 if ent + 5 < T else np.nan
                        r10 = (float(next_sell_px[ent + 10, jv]) * (1 - c_sell)) / (p_in * (1 + c_buy)) - 1.0 if ent + 10 < T else np.nan
                        r20 = (float(next_sell_px[ent + 20, jv]) * (1 - c_sell)) / (p_in * (1 + c_buy)) - 1.0 if ent + 20 < T else np.nan
                        if np.isnan(r10):
                            continue
                        events.append((
                            d, l2, str(all_codes[jv]), float(feat["fmv_m"][t, jv]), float(feat["fund_full_m"][t, jv]),
                            float(amt[t, jv]), float(feat["zt60_m"][t, jv]), float(feat["rt20_m"][t, jv]),
                            float(px["dd120"][t, jv]), float(px["pos60"][t, jv]), float(feat["lasa_5d"][t, jv]),
                            float(feat["mkt_amt_map"].get(d, np.nan)), r5, r10, r20,
                        ))
            else:
                if idx[t] > peak_val:
                    peak_val, days_no_pk = idx[t], 0
                else:
                    days_no_pk += 1
                if (idx[t] / peak_val - 1.0) <= -0.06 or days_no_pk >= 10:
                    in_wave = False

    ev = pd.DataFrame(events, columns=[
        "date", "l2_id", "code6", "float_mv_yi", "fund_full_cnt", "amt_yi", "zt_cnt_60d",
        "real_turn_20d", "dd120", "pos60", "lhb_lasa_5d", "mkt_amt_yi", "r5", "r10", "r20",
    ])
    ev["arch"] = classify_archetype(
        ev["fund_full_cnt"].to_numpy(np.float64), ev["float_mv_yi"].to_numpy(np.float64),
        ev["amt_yi"].to_numpy(np.float64), ev["zt_cnt_60d"].to_numpy(np.float64),
        ev["real_turn_20d"].to_numpy(np.float64), np.zeros(len(ev), dtype=bool),
    )
    ev["awh_score"] = compute_anti_whitehorse_score(
        ev["fund_full_cnt"].to_numpy(), ev["float_mv_yi"].to_numpy(), ev["amt_yi"].to_numpy(),
        ev["real_turn_20d"].to_numpy(), ev["zt_cnt_60d"].to_numpy(), ev["dd120"].to_numpy(),
        ev["pos60"].to_numpy(), ev["lhb_lasa_5d"].to_numpy(),
    )
    ev["split"] = np.where(ev["date"] <= "2025-12-31", "DEV25", "2026_OOS")
    ev["era"] = np.select(
        [ev["date"] <= "2024-09-23", ev["date"] <= "2024-12-31", ev["date"] <= "2025-12-31", ev["date"] <= "2026-06-30"],
        ["1_OldEra_21_24Q3", "2_24Q4", "3_2025", "4_2026H1"], default="5_2026H2",
    )
    ev["mkt_tier"] = np.select(
        [ev["mkt_amt_yi"] < 13000, ev["mkt_amt_yi"] < 17000, ev["mkt_amt_yi"] < 20000, ev["mkt_amt_yi"] >= 20000],
        ["<1.3T", "1.3-1.7T", "1.7-2.0T", ">=2.0T"], default="NA",
    )
    ev["beat_med10"] = (ev["r10"] > ev.groupby(["date", "l2_id"])["r10"].transform("median")).astype(float)
    return ev, _build_matrix_rows(ev)


def _build_matrix_rows(ev: pd.DataFrame) -> pd.DataFrame:
    """Build complete multi-dimensional audit matrix across DEV25 & 2026_OOS."""
    rows: list[dict[str, Any]] = []
    if ev.empty:
        return pd.DataFrame()

    def _add(panel: str, split: str, dim1: str, dim2: str, sub: pd.DataFrame) -> None:
        st = _summ_group(sub)
        if st.get("n", 0) > 0:
            rows.append({"panel": panel, "split": split, "dim1": dim1, "dim2": dim2, **st})

    for sp in sorted(ev["split"].unique()):
        es = ev[ev["split"] == sp].copy()
        for a, g in es.groupby("arch", sort=True):
            _add("ARCHETYPE_OVERALL", sp, str(a), "ALL", g)
        # B sub-split: healthy active vs overheated/high-position
        b_df = es[es["arch"] == "B_游资中腰活龙"].copy()
        if not b_df.empty:
            b_df["b_sub"] = np.where((b_df["real_turn_20d"] <= 12.0) & (b_df["dd120"] <= -0.10), "B1_健康活龙(rt<=12%&dd<=-10%)", "B2_高换手或高位")
            for bs, g in b_df.groupby("b_sub", sort=True):
                _add("B_SUB_SPLIT", sp, str(bs), "ALL", g)
        for (er, a), g in es.groupby(["era", "arch"], sort=True):
            _add("ERA_X_ARCH", sp, str(er), str(a), g)
        for (mt, a), g in es.groupby(["mkt_tier", "arch"], sort=True):
            _add("MKTTIER_X_ARCH", sp, str(mt), str(a), g)

        # Continuous sweet-spot & chip-headroom curves
        es["ffc_bin"] = pd.cut(es["fund_full_cnt"], [-1, 30, 150, 300, 1e9], labels=["0-30", "30-150", "150-300", "300+"])
        for b, g in es.groupby("ffc_bin", observed=False):
            _add("CURVE_FUND_FULL_CNT", sp, str(b), "ALL", g)
        es["mv_bin"] = pd.cut(es["float_mv_yi"], [-1, 40, 80, 150, 300, 1e9], labels=["<40", "40-80", "80-150", "150-300", "300+"])
        for b, g in es.groupby("mv_bin", observed=False):
            _add("CURVE_FLOAT_MV_YI", sp, str(b), "ALL", g)
        es["dd_bin"] = pd.cut(es["dd120"], [-2, -0.40, -0.25, -0.10, 0.5], labels=["<-40%", "-40..-25%", "-25..-10%", ">-10%"])
        for b, g in es.groupby("dd_bin", observed=False):
            _add("CURVE_DD120", sp, str(b), "ALL", g)
        es["rt_bin"] = pd.cut(es["real_turn_20d"], [-1, 2, 5, 10, 20, 1e9], labels=["<2%", "2-5%", "5-10%", "10-20%", ">=20%"])
        for b, g in es.groupby("rt_bin", observed=False):
            _add("CURVE_REAL_TURN_20D", sp, str(b), "ALL", g)
        if es["awh_score"].nunique() >= 5:
            es["q_bin"] = pd.qcut(es["awh_score"], 5, labels=["Q1_Low", "Q2", "Q3", "Q4", "Q5_Top"])
            for b, g in es.groupby("q_bin", observed=False):
                _add("SCORE_QUINTILE", sp, str(b), "ALL", g)
            for (mt, b), g in es.groupby(["mkt_tier", "q_bin"], observed=False):
                _add("SCORE_Q_X_MKTTIER", sp, str(mt), str(b), g)
    return pd.DataFrame(rows)
BENCH_9 = [
    ("603667", "五洲新春"), ("603009", "北特科技"), ("603119", "浙江荣泰"),
    ("601689", "拓普集团"), ("688017", "绿的谐波"), ("002708", "光洋股份"),
    ("000700", "模塑科技"), ("688787", "海天瑞声"), ("300502", "新易盛"),
]


def _spotcheck_bench(feat_df: pd.DataFrame) -> pd.DataFrame:
    codes = {c for c, _ in BENCH_9}
    names = dict(BENCH_9)
    sub = feat_df[feat_df["code6"].isin(codes)].copy()
    if sub.empty:
        return pd.DataFrame()
    latest_d = str(sub["date"].max())
    live = sub[sub["date"] == latest_d].copy()
    live["name"] = live["code6"].map(names)
    avg25 = sub[sub["date"].str.startswith("2025")].groupby("code6")["anti_whitehorse_youzi_score"].mean().rename("avg_score_2025")
    avg26 = sub[sub["date"].str.startswith("2026")].groupby("code6")["anti_whitehorse_youzi_score"].mean().rename("avg_score_2026")
    live = live.merge(avg25, on="code6", how="left").merge(avg26, on="code6", how="left")
    cols = ["code6", "name", "date", "float_mv_yi", "fund_full_cnt", "fund_cnt", "amt_yi",
            "zt_cnt_60d", "real_turn_20d", "dd120", "archetype_tag", "anti_whitehorse_youzi_score", "avg_score_2025", "avg_score_2026"]
    return live[cols].sort_values("anti_whitehorse_youzi_score", ascending=False).reset_index(drop=True)


def run_pipeline(cutoff: str, out_dir: Path, skip_audit: bool = False) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    px = load_price_hub(cutoff)
    feat = attach_pit_features(px, cutoff)
    feat_df = build_and_save_feature_parquet(px, feat, out_dir / "anti_whitehorse_score_pit_5y.parquet")
    summary: dict[str, Any] = {"cutoff": cutoff, "feat_rows": int(len(feat_df)), "n_codes": int(feat_df["code6"].nunique())}
    if not skip_audit:
        ev, mat = run_rally_start_audit(px, feat, cutoff)
        bench_df = _spotcheck_bench(feat_df)
        mat.to_csv(out_dir / "youzi_midcap_5y_matrix.csv", index=False)
        bench_df.to_csv(out_dir / "youzi_bench9_spotcheck.csv", index=False)
        summary["rally_events"] = int(len(ev))
        summary["wave_starts"] = int(ev[["date", "l2_id"]].drop_duplicates().shape[0]) if not ev.empty else 0
        summary["matrix_rows"] = int(len(mat))
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="RD064 Anti-White-Horse Youzi Mid-Cap 5Y Audit")
    parser.add_argument("--truncate-date", default="2026-12-11")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--skip-audit", action="store_true")
    args = parser.parse_args()
    res = run_pipeline(args.truncate_date, Path(args.out_dir), skip_audit=args.skip_audit)
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

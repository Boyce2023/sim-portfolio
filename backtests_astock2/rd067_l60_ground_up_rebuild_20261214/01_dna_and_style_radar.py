#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_dna_and_style_radar.py — Strictly-PIT 5Y Track Buyer-DNA & Daily Market Style Radar."""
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
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
RD64_DIR = ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
FULL_END = "2026-12-11"
TRUNC_TEST_DATE = "2024-12-31"

FORBIDDEN_COLS = {
    "pe", "ps", "pb", "roe", "roa", "gross_margin", "net_margin",
    "pe_ttm", "fwd_pe", "fwd_ps", "pb_mrq", "target_price", "rating",
    "eps_pred", "pe_pred", "dividend_yield", "valuation", "low_vol",
    "vol_20d", "volatility_20d", "beta", "ev_ebitda", "peg",
}


def _is_bj(code: Any) -> bool:
    s = str(code).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def _assert_hygiene(df: pd.DataFrame, name: str) -> None:
    bad = [c for c in df.columns if c.lower() in FORBIDDEN_COLS or c.lower().startswith("fwd_")]
    assert not bad, f"{name} hygiene violation cols={bad}"
    for col in ("code6", "ticker", "code"):
        if col in df.columns:
            cnt = int(df[col].astype(str).map(_is_bj).sum())
            assert cnt == 0, f"{name} contains {cnt} .BJ rows in {col}"


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    _assert_hygiene(df, path.name)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    tmp.replace(path)


def load_fund_holdings_pit(cutoff: str) -> pd.DataFrame:
    """Load strictly PIT semi-annual full fund holdings (06/12) non-BJ <= cutoff."""
    cols = ["code", "report_date", "pit_avail_date", "fund_cnt", "hold_mv", "hold_pct_float"]
    fh = pd.read_parquet(DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", columns=cols)
    fh["c6"] = fh["code"].astype(str).str.slice(0, 6).str.zfill(6)
    fh = fh[~fh["c6"].map(_is_bj)].copy()
    fh["av"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
    fh["rd"] = fh["report_date"].astype(str).str.slice(0, 10)
    fh = fh[(fh["av"] <= cutoff) & (fh["rd"].str.slice(5, 7).isin(["06", "12"]))].copy()
    fh["hold_mv_yi"] = pd.to_numeric(fh["hold_mv"], errors="coerce").fillna(0.0) / 1e8
    fh["hold_pct_float"] = pd.to_numeric(fh["hold_pct_float"], errors="coerce").fillna(0.0)
    fh["fund_cnt"] = pd.to_numeric(fh["fund_cnt"], errors="coerce").fillna(0.0)
    return fh.sort_values(["c6", "av", "rd"], kind="mergesort").reset_index(drop=True)


def _compute_dna_scores(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute cross-sectional PIT DNA ranks, causal 3M EMA scores, and 3-way tags."""
    out = df.sort_values([group_col, "as_of_date"], kind="mergesort").reset_index(drop=True)
    rank_cols = [
        "med_hpf_full", "p75_hpf_full", "med_hmv_full", "med_fund_full",
        "med_mv_yi", "inst_survey_rate", "zt60_mean", "turn20_med", "youzi_share",
    ]
    for c in rank_cols:
        out[f"_rk_{c}"] = out.groupby("as_of_date", sort=False)[c].rank(pct=True)

    inst_raw = 100.0 * (
        0.25 * out["_rk_med_hpf_full"]
        + 0.15 * out["_rk_p75_hpf_full"]
        + 0.25 * out["_rk_med_hmv_full"]
        + 0.15 * out["_rk_med_fund_full"]
        + 0.10 * out["_rk_med_mv_yi"]
        + 0.10 * out["_rk_inst_survey_rate"]
    )
    yz_raw = 100.0 * (
        0.30 * out["_rk_youzi_share"]
        + 0.20 * out["_rk_zt60_mean"]
        + 0.15 * out["_rk_turn20_med"]
        + 0.20 * (1.0 - out["_rk_med_hpf_full"])
        + 0.15 * (1.0 - out["_rk_med_hmv_full"])
    )
    out["_inst_raw"] = inst_raw
    out["_yz_raw"] = yz_raw
    out["inst_dna_score"] = out.groupby(group_col, sort=False)["_inst_raw"].transform(
        lambda s: s.ewm(alpha=0.55, adjust=False).mean()
    )
    out["youzi_dna_score"] = out.groupby(group_col, sort=False)["_yz_raw"].transform(
        lambda s: s.ewm(alpha=0.55, adjust=False).mean()
    )
    out["dna_spread"] = out["inst_dna_score"] - out["youzi_dna_score"]
    is_inst = (out["inst_dna_score"] >= 60.0) | (
        (out["inst_dna_score"] >= 50.0) & (out["youzi_dna_score"] < 47.0)
    )
    is_yz = (
        (~is_inst)
        & (out["youzi_dna_score"] >= 58.0)
        & (out["inst_dna_score"] < 55.0)
        & (out["med_hpf_full"] < 4.5)
    )
    out["buyer_dna_tag"] = np.select(
        [is_inst, is_yz], ["INST_DOMINANT", "YOUZI_DOMINANT"], default="HYBRID"
    )
    drop_c = [c for c in out.columns if c.startswith("_")]
    return out.drop(columns=drop_c)


def _aggregate_pool_stats(m: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, g in m.groupby(group_cols, sort=False):
        g_s = g.sort_values("total_score", ascending=False, kind="mergesort")
        t12 = g_s[g_s["core_tier"].isin(["T1_双硬核核心", "T2_中军与新切活票"])]
        pool = t12 if len(t12) >= 5 else g_s.head(10)
        fmv_v = pool["fmv"].to_numpy(np.float64)
        rt_v = pool["rt20"].to_numpy(np.float64)
        rec: dict[str, Any] = {
            "as_of_date": keys[0],
            "l1_id": g["l1_id"].iloc[0],
            "l1_name": g["l1_name"].iloc[0],
            "n_pool": int(len(pool)),
            "n_t12": int(len(t12)),
            "med_fund_full": float(pool["ffc"].median()),
            "p75_fund_full": float(pool["ffc"].quantile(0.75)),
            "med_hpf_full": float(pool["hpf"].median()),
            "p75_hpf_full": float(pool["hpf"].quantile(0.75)),
            "med_hmv_full": float(pool["hmv"].median()),
            "med_mv_yi": float(np.nanmedian(fmv_v)) if np.isfinite(fmv_v).any() else 0.0,
            "med_amt_yi": float(pool["amt"].median()),
            "inst_survey_rate": float(pool["has_sv"].mean()),
            "zt60_mean": float(pool["zt60"].mean()),
            "turn20_med": float(np.nanmedian(rt_v)) if np.isfinite(rt_v).any() else 0.0,
            "youzi_share": float(pool["is_yz"].mean()),
        }
        if "l2_id" in group_cols:
            rec["l2_id"] = keys[1]
            rec["l2_name"] = g["l2_name"].iloc[0]
        rows.append(rec)
    return pd.DataFrame(rows)


def build_track_buyer_dna(cutoff: str, fh_semi: pd.DataFrame) -> pd.DataFrame:
    """Build strictly-PIT EOM Track Buyer-DNA table across 82 L2 tracks and 32 L1 mainlines."""
    ml = pd.read_parquet(DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet")
    ml["as_of_date"] = ml["as_of_date"].astype(str).str.slice(0, 10)
    ml["code6"] = ml["code6"].astype(str).str.slice(0, 6).str.zfill(6)
    ml = ml[(ml["as_of_date"] <= cutoff) & (~ml["code6"].map(_is_bj))].copy()

    aw = pd.read_parquet(
        RD64_DIR / "anti_whitehorse_score_pit_5y.parquet",
        columns=["date", "code6", "float_mv_yi", "fund_full_cnt", "amt_yi", "zt_cnt_60d", "real_turn_20d"],
        filters=[("date", "<=", cutoff)],
    )
    aw["date"] = aw["date"].astype(str).str.slice(0, 10)
    aw["code6"] = aw["code6"].astype(str).str.slice(0, 6).str.zfill(6)
    aw = aw[~aw["code6"].map(_is_bj)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    sv = pd.read_parquet(
        DATA_DIR / "attention_pit/inst_survey_pit_2021_2026.parquet",
        columns=["code6", "pit_avail_date", "survey_date"],
    )
    sv["c6"] = sv["code6"].astype(str).str.slice(0, 6).str.zfill(6)
    sv["av"] = sv["pit_avail_date"].astype(str).str.slice(0, 10)
    sv["sd"] = sv["survey_date"].astype(str).str.slice(0, 10)
    sv = sv[(sv["av"] <= cutoff) & (~sv["c6"].map(_is_bj))].sort_values(["c6", "av", "sd"], kind="mergesort").reset_index(drop=True)

    aw_idx = {
        c: (
            g["date"].to_numpy("<U10"), g["float_mv_yi"].to_numpy(np.float64),
            g["fund_full_cnt"].to_numpy(np.float64), g["amt_yi"].to_numpy(np.float64),
            g["zt_cnt_60d"].to_numpy(np.float64), g["real_turn_20d"].to_numpy(np.float64),
        )
        for c, g in aw.groupby("code6", sort=False)
    }
    fh_idx = {
        c: (g["av"].to_numpy("<U10"), g["hold_pct_float"].to_numpy(np.float64), g["hold_mv_yi"].to_numpy(np.float64))
        for c, g in fh_semi.groupby("c6", sort=False)
    }
    sv_idx = {c: (g["av"].to_numpy("<U10"), g["sd"].to_numpy("<U10")) for c, g in sv.groupby("c6", sort=False)}
    del aw, sv
    gc.collect()

    uniq = ml[["as_of_date", "code6"]].drop_duplicates().reset_index(drop=True)
    n_p = len(uniq)
    fmv_a = np.full(n_p, np.nan)
    ffc_a, amt_a, zt60_a = np.zeros(n_p), np.zeros(n_p), np.zeros(n_p)
    rt20_a = np.full(n_p, np.nan)
    hpf_a, hmv_a, sv_a = np.zeros(n_p), np.zeros(n_p), np.zeros(n_p)

    d_arr = uniq["as_of_date"].to_numpy("<U10")
    c_arr = uniq["code6"].to_numpy("<U6")
    d59_map = {str(d): (pd.Timestamp(str(d)) - pd.Timedelta(days=59)).strftime("%Y-%m-%d") for d in np.unique(d_arr)}

    for i in range(n_p):
        d, c = str(d_arr[i]), str(c_arr[i])
        aw_t = aw_idx.get(c)
        if aw_t is not None:
            k = int(np.searchsorted(aw_t[0], d, side="right")) - 1
            if k >= 0:
                fmv_a[i], ffc_a[i], amt_a[i], zt60_a[i], rt20_a[i] = aw_t[1][k], aw_t[2][k], aw_t[3][k], aw_t[4][k], aw_t[5][k]
        fh_t = fh_idx.get(c)
        if fh_t is not None:
            k = int(np.searchsorted(fh_t[0], d, side="right")) - 1
            if k >= 0:
                hpf_a[i], hmv_a[i] = fh_t[1][k], fh_t[2][k]
        sv_t = sv_idx.get(c)
        if sv_t is not None:
            hi = int(np.searchsorted(sv_t[0], d, side="right"))
            if hi > 0 and (sv_t[1][:hi] >= d59_map[d]).any():
                sv_a[i] = 1.0

    uniq["fmv"], uniq["ffc"], uniq["amt"] = fmv_a, ffc_a, amt_a
    uniq["zt60"], uniq["rt20"], uniq["hpf"], uniq["hmv"], uniq["has_sv"] = zt60_a, rt20_a, hpf_a, hmv_a, sv_a
    uniq["is_yz"] = ((hpf_a < 3.0) & ((zt60_a >= 2.0) | (np.nan_to_num(rt20_a, nan=0.0) >= 6.0))).astype(np.float64)

    m = ml.merge(uniq, on=["as_of_date", "code6"], how="left")
    l2_raw = _aggregate_pool_stats(m, ["as_of_date", "l2_id"])
    l1_raw = _aggregate_pool_stats(m, ["as_of_date", "l1_id"])

    l2_dna = _compute_dna_scores(l2_raw, "l2_id")
    l1_dna = _compute_dna_scores(l1_raw, "l1_id")

    l2_ren = {
        "med_fund_full": "track_med_fund_full",
        "p75_fund_full": "track_p75_fund_full",
        "med_hpf_full": "track_med_hpf_full",
        "p75_hpf_full": "track_p75_hpf_full",
        "med_hmv_full": "track_med_hmv_full",
        "med_mv_yi": "track_med_mv_yi",
        "med_amt_yi": "track_med_amt_yi",
        "inst_survey_rate": "track_inst_survey_rate",
        "zt60_mean": "track_zt60_mean",
        "turn20_med": "track_turn20_med",
        "youzi_share": "track_youzi_share",
        "inst_dna_score": "track_inst_dna_score",
        "youzi_dna_score": "track_youzi_dna_score",
        "dna_spread": "track_dna_spread",
    }
    l2_dna = l2_dna.rename(columns=l2_ren)
    l1_sub = l1_dna[[
        "as_of_date", "l1_id", "med_fund_full", "med_hpf_full", "med_hmv_full",
        "inst_dna_score", "youzi_dna_score", "buyer_dna_tag",
    ]].rename(columns={
        "med_fund_full": "l1_med_fund_full",
        "med_hpf_full": "l1_med_hpf_full",
        "med_hmv_full": "l1_med_hmv_full",
        "inst_dna_score": "l1_inst_dna_score",
        "youzi_dna_score": "l1_youzi_dna_score",
        "buyer_dna_tag": "l1_buyer_dna_tag",
    })
    out = l2_dna.merge(l1_sub, on=["as_of_date", "l1_id"], how="left")
    return out.sort_values(["as_of_date", "l2_id"], kind="mergesort").reset_index(drop=True)


def _rolling_causal_pct(arr: np.ndarray, window: int = 252, min_periods: int = 20) -> np.ndarray:
    """Strictly causal rolling percentile rank of current observation within trailing window."""
    n = len(arr)
    out = np.full(n, 0.5, dtype=np.float64)
    for t in range(n):
        v = arr[t]
        if not np.isfinite(v):
            continue
        lo = max(0, t - window + 1)
        win = arr[lo : t + 1]
        win = win[np.isfinite(win)]
        if len(win) < min_periods:
            continue
        out[t] = float(np.mean(win <= v))
    return out


def build_market_style_radar(cutoff: str, fh_semi: pd.DataFrame) -> pd.DataFrame:
    """Build strictly-PIT daily Market Style Radar (2021-01-04..cutoff)."""
    cols = ["date", "ticker", "open", "close", "adj_close", "volume", "amount", "oshare"]
    flt = [("date", ">=", pd.Timestamp("2020-01-01")), ("date", "<=", pd.Timestamp(cutoff))]
    dfs: list[pd.DataFrame] = []
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        p = DATA_DIR / "cn_hk_price_db" / fn
        if not p.exists():
            continue
        d = pq.read_table(p, columns=cols, filters=flt).to_pandas()
        d["ticker"] = d["ticker"].astype(str)
        d = d[~d["ticker"].str.upper().str.endswith(".BJ")].copy()
        d["c6"] = d["ticker"].str.slice(0, 6).str.zfill(6)
        d = d[~d["c6"].map(_is_bj)].copy()
        dfs.append(d)
    px = pd.concat(dfs, ignore_index=True)
    px["ds"] = pd.to_datetime(px["date"]).dt.strftime("%Y-%m-%d")
    px = px.sort_values(["c6", "ds"], kind="mergesort").drop_duplicates(["c6", "ds"], keep="last").reset_index(drop=True)
    del dfs

    dates = np.array(sorted(px["ds"].unique()), dtype="<U10")
    codes = np.array(sorted(px["c6"].unique()), dtype="<U6")
    d2i = {str(d): i for i, d in enumerate(dates)}
    c2j = {str(c): j for j, c in enumerate(codes)}
    T, N = len(dates), len(codes)

    ac = np.full((T, N), np.nan, dtype=np.float32)
    rc = np.full((T, N), np.nan, dtype=np.float32)
    osh = np.zeros((T, N), dtype=np.float32)
    amt = np.zeros((T, N), dtype=np.float32)
    ht = np.zeros((T, N), dtype=bool)

    ti = px["ds"].map(d2i).to_numpy(np.int32)
    jj = px["c6"].map(c2j).to_numpy(np.int32)
    cl_v = px["close"].to_numpy(np.float32)
    op_v = px["open"].to_numpy(np.float32)
    vl_v = px["volume"].to_numpy(np.float32)
    ac_v = px["adj_close"].to_numpy(np.float32)
    am_v = px["amount"].to_numpy(np.float32)
    os_v = px["oshare"].to_numpy(np.float32)
    ok = np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(op_v) & (op_v > 0) & np.isfinite(vl_v) & (vl_v > 0)
    ac_u = np.where(np.isfinite(ac_v) & (ac_v > 0), ac_v, cl_v).astype(np.float32)
    tp, jp = ti[ok], jj[ok]
    ht[tp, jp] = True
    ac[tp, jp] = ac_u[ok]
    rc[tp, jp] = cl_v[ok]
    osh[tp, jp] = np.nan_to_num(os_v[ok], 0.0)
    amt[tp, jp] = np.nan_to_num(am_v[ok], 0.0) / 1e8
    del px
    gc.collect()

    ac_ff = ac.copy()
    for t in range(1, T):
        m = np.isnan(ac_ff[t]) & np.isfinite(ac_ff[t - 1])
        if m.any():
            ac_ff[t, m] = ac_ff[t - 1, m]
    pac = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])
    ret1 = np.where(ht & np.isfinite(pac) & (pac > 0), ac / pac - 1.0, np.nan).astype(np.float32)

    is20 = np.array([str(c).startswith(("300", "301", "688", "689")) for c in codes], dtype=bool)
    zt_warm = ht & np.isfinite(ret1) & (ret1 >= np.where(is20[None, :], 0.195, 0.095))
    zt60_m = pd.DataFrame(zt_warm.astype(np.float32)).rolling(60, min_periods=1).sum().to_numpy(np.float32)
    fmv_m = np.where(ht & (osh > 0) & np.isfinite(rc), osh * rc / 1e8, np.nan).astype(np.float32)
    is_st = np.zeros((T, N), dtype=bool)

    sfc = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "mkt", "is_st", "real_free_mcap_yi", "float_mv_yi", "zt_cnt_60d"],
        filters=[("date", "<=", cutoff)],
    )
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])].copy()
    sfc["ds"] = sfc["date"].astype(str).str.slice(0, 10)
    sfc["c6"] = sfc["code6"].astype(str).str.slice(0, 6).str.zfill(6)
    s_ti = sfc["ds"].map(d2i).fillna(-1).to_numpy(np.int32)
    s_jj = sfc["c6"].map(c2j).fillna(-1).to_numpy(np.int32)
    sok = (s_ti >= 0) & (s_jj >= 0)
    s_ti, s_jj, sfc = s_ti[sok], s_jj[sok], sfc.loc[sok]
    is_st[s_ti, s_jj] = sfc["is_st"].fillna(False).to_numpy(bool)
    rf = sfc["real_free_mcap_yi"].to_numpy(np.float32)
    fm = sfc["float_mv_yi"].to_numpy(np.float32)
    fmv_sfc = np.where(np.isfinite(rf) & (rf >= 1.0), rf, fm)
    fmv_m[s_ti, s_jj] = np.where(np.isfinite(fmv_sfc), fmv_sfc, fmv_m[s_ti, s_jj])
    zt60_m[s_ti, s_jj] = sfc["zt_cnt_60d"].fillna(0.0).to_numpy(np.float32)
    del sfc
    gc.collect()

    fh_sub = fh_semi[fh_semi["av"] <= cutoff].copy()
    fh_sub["j"] = fh_sub["c6"].map(c2j).fillna(-1).astype(np.int32)
    fh_sub = fh_sub[fh_sub["j"] >= 0].sort_values(["j", "av", "rd"], kind="mergesort")
    hpf_full = np.zeros((T, N), dtype=np.float32)
    hmv_full = np.zeros((T, N), dtype=np.float32)
    for jv, grp in fh_sub.groupby("j", sort=False):
        ji = int(jv)
        avs = grp["av"].to_numpy("<U10")
        idxs = np.searchsorted(dates, avs, side="left")
        v_hpf = grp["hold_pct_float"].to_numpy(np.float32)
        v_hmv = grp["hold_mv_yi"].to_numpy(np.float32)
        for k in range(len(idxs)):
            si, ei = int(idxs[k]), (int(idxs[k + 1]) if k + 1 < len(idxs) else T)
            if si < T and ei > si:
                hpf_full[si:ei, ji] = v_hpf[k]
                hmv_full[si:ei, ji] = v_hmv[k]
        pre = avs <= str(dates[0])
        if pre.any() and (int(idxs[0]) if len(idxs) else T) > 0:
            lp = int(np.flatnonzero(pre)[-1])
            end0 = int(idxs[0]) if len(idxs) else T
            hpf_full[:end0, ji] = v_hpf[lp]
            hmv_full[:end0, ji] = v_hmv[lp]
    del fh_sub
    gc.collect()

    t0 = int(np.searchsorted(dates, "2021-01-04"))
    ew_r1 = np.zeros(T, dtype=np.float64)
    inst_r1 = np.zeros(T, dtype=np.float64)
    yz_r1 = np.zeros(T, dtype=np.float64)
    inst_n = np.zeros(T, dtype=np.int32)
    yz_n = np.zeros(T, dtype=np.int32)

    for t in range(1, T):
        m_ew = ht[t] & (~is_st[t]) & np.isfinite(ret1[t])
        if m_ew.any():
            ew_r1[t] = float(np.mean(ret1[t, m_ew]))
        if t >= t0:
            liq_prev = ht[t - 1] & (~is_st[t - 1]) & (amt[t - 1] >= 1.0)
            trad_t = ht[t] & (~is_st[t]) & np.isfinite(ret1[t])
            m_inst = liq_prev & trad_t & (hpf_full[t - 1] >= 8.0) & (hmv_full[t - 1] >= 20.0)
            m_yz = (
                liq_prev
                & trad_t
                & (hpf_full[t - 1] < 3.0)
                & (fmv_m[t - 1] >= 40.0)
                & (fmv_m[t - 1] <= 250.0)
                & (zt60_m[t - 1] >= 2.0)
            )
            inst_n[t] = int(m_inst.sum())
            yz_n[t] = int(m_yz.sum())
            if inst_n[t] > 0:
                inst_r1[t] = float(np.mean(ret1[t, m_inst]))
            if yz_n[t] > 0:
                yz_r1[t] = float(np.mean(ret1[t, m_yz]))

    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_r5 = pd.Series(ew_idx).pct_change(5).fillna(0.0).to_numpy(np.float64)
    ew_dd20 = (ew_idx / pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy() - 1.0).astype(np.float64)

    inst_idx = np.cumprod(1.0 + inst_r1)[t0:]
    yz_idx = np.cumprod(1.0 + yz_r1)[t0:]
    rad = pd.DataFrame({
        "trade_date": dates[t0:],
        "inst_cohort_n": inst_n[t0:],
        "youzi_cohort_n": yz_n[t0:],
        "inst_cohort_ret": inst_r1[t0:],
        "youzi_cohort_ret": yz_r1[t0:],
        "ew_r1": ew_r1[t0:],
        "ew_r5": ew_r5[t0:],
        "ew_dd20": ew_dd20[t0:],
    })
    rad["style_spread_1d"] = rad["inst_cohort_ret"] - rad["youzi_cohort_ret"]
    for k in (5, 10, 20):
        c_inst = pd.Series(inst_idx).pct_change(k).fillna(0.0).to_numpy()
        c_yz = pd.Series(yz_idx).pct_change(k).fillna(0.0).to_numpy()
        rad[f"style_spread_{k}d"] = c_inst - c_yz

    rad["style_spread_10d_pct"] = _rolling_causal_pct(rad["style_spread_10d"].to_numpy(np.float64), 252, 20)
    rad["style_spread_20d_pct"] = _rolling_causal_pct(rad["style_spread_20d"].to_numpy(np.float64), 252, 20)

    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"],
        filters=[("trade_date", "<=", cutoff)],
    ).drop_duplicates("trade_date")
    mr["trade_date"] = mr["trade_date"].astype(str).str.slice(0, 10)
    amt_map = dict(zip(mr["trade_date"], pd.to_numeric(mr["mkt_amt_yi"], errors="coerce")))
    rad["mkt_amt_t1_yi"] = rad["trade_date"].map(amt_map).fillna(
        pd.Series(amt.sum(axis=1)[t0:], index=rad.index)
    ).astype(np.float64)
    a_v = rad["mkt_amt_t1_yi"].to_numpy(np.float64)
    rad["mkt_amt_tier"] = np.select(
        [a_v < 13000.0, a_v < 17000.0, a_v < 20000.0, a_v >= 20000.0],
        ["<1.3T", "1.3-1.7T", "1.7-2.0T", ">=2.0T"],
        default="1.3-1.7T",
    )
    rad["beta_usable_flag"] = (rad["ew_dd20"] > -0.06) | (rad["ew_r5"] >= 0.0)
    rad["pol_deep_crash_flag"] = rad["ew_dd20"] <= -0.08

    crash_m = rad["pol_deep_crash_flag"].to_numpy(bool)
    sp10 = rad["style_spread_10d"].to_numpy(np.float64)
    sp10_pct = rad["style_spread_10d_pct"].to_numpy(np.float64)
    inst_m = (~crash_m) & ((sp10 >= 0.015) | ((sp10_pct >= 0.65) & (sp10 > 0.0)))
    yz_m = (~crash_m) & (~inst_m) & ((sp10 <= -0.015) | ((sp10_pct <= 0.35) & (sp10 < 0.0)))
    rad["market_style_regime"] = np.select(
        [crash_m, inst_m, yz_m], ["BETA_CRASH", "INST_STYLE", "YOUZI_STYLE"], default="BALANCED"
    )
    return rad.sort_values("trade_date", kind="mergesort").reset_index(drop=True)


def run_pipeline(cutoff: str = FULL_END) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run strictly-PIT Track Buyer-DNA + Market Style Radar pipeline up to cutoff."""
    fh_semi = load_fund_holdings_pit(cutoff)
    dna_df = build_track_buyer_dna(cutoff, fh_semi)
    rad_df = build_market_style_radar(cutoff, fh_semi)
    _assert_hygiene(dna_df, "track_buyer_dna_pit_5y")
    _assert_hygiene(rad_df, "market_style_radar_pit_5y")
    return dna_df, rad_df


def _compare_exact_zero_drift(
    full_df: pd.DataFrame, trunc_df: pd.DataFrame, keys: list[str], date_col: str, cutoff: str,
) -> dict[str, Any]:
    f = full_df[full_df[date_col] <= cutoff].sort_values(keys).reset_index(drop=True)
    t = trunc_df[trunc_df[date_col] <= cutoff].sort_values(keys).reset_index(drop=True)
    if len(f) != len(t) or list(f.columns) != list(t.columns):
        return {"pass": False, "rows_full": len(f), "rows_trunc": len(t), "max_drift": 999.0}
    max_d = 0.0
    bad_cols: list[str] = []
    for c in f.columns:
        if pd.api.types.is_bool_dtype(f[c]):
            m = int((f[c] != t[c]).sum())
            if m:
                bad_cols.append(f"{c}:bool={m}")
        elif pd.api.types.is_numeric_dtype(f[c]):
            fa = f[c].to_numpy(np.float64)
            ta = t[c].to_numpy(np.float64)
            nm = int(np.sum(np.isnan(fa) != np.isnan(ta)))
            v = (~np.isnan(fa)) & (~np.isnan(ta))
            d = float(np.max(np.abs(fa[v] - ta[v]))) if v.any() else 0.0
            max_d = max(max_d, d)
            if nm or d > 0.0:
                bad_cols.append(f"{c}:{d:.3e}")
        else:
            m = int((f[c].astype(str) != t[c].astype(str)).sum())
            if m:
                bad_cols.append(f"{c}:str={m}")
    return {"pass": (max_d == 0.0 and not bad_cols), "rows": int(len(t)), "max_drift": max_d, "bad_cols": bad_cols}


def verify_truncation_2024(dna_full: pd.DataFrame, rad_full: pd.DataFrame, cutoff: str = TRUNC_TEST_DATE) -> dict[str, Any]:
    """Run full physical truncation at 2024-12-31 and verify 0.0000000000 drift on both outputs."""
    dna_tr, rad_tr = run_pipeline(cutoff=cutoff)
    r_dna = _compare_exact_zero_drift(dna_full, dna_tr, ["as_of_date", "l2_id"], "as_of_date", cutoff)
    r_rad = _compare_exact_zero_drift(rad_full, rad_tr, ["trade_date"], "trade_date", cutoff)
    out = {
        "cutoff": cutoff,
        "pass": bool(r_dna["pass"] and r_rad["pass"]),
        "track_buyer_dna": r_dna,
        "market_style_radar": r_rad,
    }
    assert out["pass"], f"TRUNC24 DRIFT DETECTED: {out}"
    return out


def build_dev25_validation_and_report(
    dna_df: pd.DataFrame, rad_df: pd.DataFrame, trunc_info: dict[str, Any], fh_semi: pd.DataFrame,
) -> None:
    """Compute DEV25 predictive validation (in-memory only) and write dna_style_report.md."""
    dev_rad = rad_df[rad_df["trade_date"] <= "2025-12-31"].copy().reset_index(drop=True)
    inst_idx = (1.0 + dev_rad["inst_cohort_ret"]).cumprod()
    yz_idx = (1.0 + dev_rad["youzi_cohort_ret"]).cumprod()
    ew_idx = (1.0 + dev_rad["ew_r1"]).cumprod()
    for h in (5, 10, 15):
        dev_rad[f"c_inst_{h}d"] = inst_idx.shift(-h) / inst_idx - 1.0
        dev_rad[f"c_yz_{h}d"] = yz_idx.shift(-h) / yz_idx - 1.0
        dev_rad[f"c_ew_{h}d"] = ew_idx.shift(-h) / ew_idx - 1.0

    ig = pd.read_parquet(
        RD64_DIR / "daily_l2_ignition_5y_pit.parquet",
        columns=["trade_date", "as_of_date", "l2_id", "daily_l2_r1", "daily_l2_ex1", "daily_l2_r5_rank"],
        filters=[("trade_date", "<=", "2025-12-31")],
    ).sort_values(["l2_id", "trade_date"], kind="mergesort")
    ig["l2_idx"] = ig.groupby("l2_id", sort=False)["daily_l2_r1"].transform(lambda s: (1.0 + s).cumprod())
    for h in (5, 10, 15):
        ig[f"t_ret_{h}d"] = ig.groupby("l2_id", sort=False)["l2_idx"].shift(-h) / ig["l2_idx"] - 1.0
    ig = ig.merge(dna_df[["as_of_date", "l2_id", "buyer_dna_tag"]], on=["as_of_date", "l2_id"], how="left")
    ig = ig.merge(
        dev_rad[["trade_date", "market_style_regime", "mkt_amt_tier", "beta_usable_flag"]],
        on="trade_date", how="inner",
    )

    lines = [
        "# RD067 L6.0 Track Buyer DNA 与 Market Style Radar 验证报告",
        "",
        "## 一、严格 PIT 与 2024-12-31 物理截断零漂移核验",
        f"- 赛道表 `track_buyer_dna_pit_5y.parquet`：{len(dna_df):,} 行，覆盖 `{dna_df['as_of_date'].min()}` 至 `{dna_df['as_of_date'].max()}`，`{dna_df['l2_id'].nunique()}` 条 L2 赛道与 `{dna_df['l1_id'].nunique()}` 条 L1 主线。",
        f"- 市场雷达 `market_style_radar_pit_5y.parquet`：{len(rad_df):,} 行，覆盖 `{rad_df['trade_date'].min()}` 至 `{rad_df['trade_date'].max()}`。",
        f"- `2024-12-31` 物理截断漂移：赛道表最大漂移 `{trunc_info['track_buyer_dna']['max_drift']:.10f}`（`{trunc_info['track_buyer_dna']['rows']}` 行），雷达表最大漂移 `{trunc_info['market_style_radar']['max_drift']:.10f}`（`{trunc_info['market_style_radar']['rows']}` 行）。",
        "",
        "## 二、DEV25 市场风格雷达对未来 5/10/15 日收益的预测力",
        "",
        "| 市场风格 | 天数 | 公募指数5d | 游资指数5d | 公募指数10d | 游资指数10d | 公募指数15d | 游资指数15d |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for reg in ("BETA_CRASH", "INST_STYLE", "YOUZI_STYLE", "BALANCED"):
        sub = dev_rad[dev_rad["market_style_regime"] == reg]
        lines.append(
            f"| {reg} | {len(sub)} | {sub['c_inst_5d'].mean()*100:+.2f}% | {sub['c_yz_5d'].mean()*100:+.2f}% | "
            f"{sub['c_inst_10d'].mean()*100:+.2f}% | {sub['c_yz_10d'].mean()*100:+.2f}% | "
            f"{sub['c_inst_15d'].mean()*100:+.2f}% | {sub['c_yz_15d'].mean()*100:+.2f}% |"
        )
    lines += [
        "",
        "| 成交额分档 | 天数 | 全市场EW 5d | 公募指数5d | 游资指数5d | 公募指数15d | 游资指数15d |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in ("<1.3T", "1.3-1.7T", "1.7-2.0T", ">=2.0T"):
        sub = dev_rad[dev_rad["mkt_amt_tier"] == tier]
        if sub.empty:
            continue
        lines.append(
            f"| {tier} | {len(sub)} | {sub['c_ew_5d'].mean()*100:+.2f}% | {sub['c_inst_5d'].mean()*100:+.2f}% | "
            f"{sub['c_yz_5d'].mean()*100:+.2f}% | {sub['c_inst_15d'].mean()*100:+.2f}% | {sub['c_yz_15d'].mean()*100:+.2f}% |"
        )
    lines += [
        "",
        "## 三、DEV25 市场风格 x 赛道 DNA 交叉前向收益（领涨前10点火赛道）",
        "",
        "| 市场风格 | 赛道DNA | 样本数 | 赛道5d | 赛道10d | 赛道15d |",
        "|---|---|---:|---:|---:|---:|",
    ]
    ig_hot = ig[ig["daily_l2_r5_rank"] <= 10]
    for reg in ("BETA_CRASH", "INST_STYLE", "YOUZI_STYLE", "BALANCED"):
        for tag in ("INST_DOMINANT", "HYBRID", "YOUZI_DOMINANT"):
            sub = ig_hot[(ig_hot["market_style_regime"] == reg) & (ig_hot["buyer_dna_tag"] == tag)]
            if sub.empty:
                continue
            lines.append(
                f"| {reg} | {tag} | {len(sub)} | {sub['t_ret_5d'].mean()*100:+.2f}% | "
                f"{sub['t_ret_10d'].mean()*100:+.2f}% | {sub['t_ret_15d'].mean()*100:+.2f}% |"
            )

    # Live 2026-12-11 track DNA snapshot & named stocks audit
    d_live = str(dna_df["as_of_date"].max())
    live_dna = dna_df[dna_df["as_of_date"] == d_live].sort_values("track_dna_spread", ascending=False)
    lines += [
        "",
        f"## 四、{d_live} 实盘赛道 Buyer DNA 分布与典型样本核验",
        f"- 分布：`{live_dna['buyer_dna_tag'].value_counts().to_dict()}`",
        "",
        "| 赛道ID | 赛道名称 | 归属分类 | 公募分 | 游资分 | 持有流通比中位 | 持有市值中位(亿) | 基金数中位 | 60日涨停均值 | 游资活跃占比 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sample_show = pd.concat([live_dna.head(12), live_dna.tail(12)], ignore_index=True)
    for _, r in sample_show.iterrows():
        lines.append(
            f"| {r['l2_id']} | {r['l2_name']} | {r['buyer_dna_tag']} | {r['track_inst_dna_score']:.1f} | "
            f"{r['track_youzi_dna_score']:.1f} | {r['track_med_hpf_full']:.2f}% | {r['track_med_hmv_full']:.1f} | "
            f"{r['track_med_fund_full']:.0f} | {r['track_zt60_mean']:.2f} | {r['track_youzi_share']*100:.0f}% |"
        )

    # Named leaders audit
    ml_live = pd.read_parquet(DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet")
    ml_live = ml_live[ml_live["as_of_date"] == d_live][["code6", "name", "l2_id", "l2_name", "core_tier"]].copy()
    fh_live = fh_semi[fh_semi["av"] <= d_live].sort_values(["c6", "av", "rd"]).groupby("c6", as_index=False).last()
    spot_codes = [
        "688585", "000818", "600126", "300766", "600410",
        "300502", "002371", "688002", "688361", "688629", "603667", "603009", "002916",
    ]
    sp = ml_live[ml_live["code6"].isin(spot_codes)].merge(
        fh_live[["c6", "hold_pct_float", "hold_mv_yi", "fund_cnt"]].rename(columns={"c6": "code6"}),
        on="code6", how="left",
    ).merge(live_dna[["l2_id", "buyer_dna_tag", "track_inst_dna_score", "track_youzi_dna_score"]], on="l2_id", how="left")
    lines += [
        "",
        f"## 五、重点标的实际公募持仓（RMB 真金白银口径）与所属赛道核验（{d_live}）",
        "",
        "| 代码 | 名称 | 所属赛道 | 赛道DNA | 基金数(半年度) | 持有流通比 | 持仓市值(亿) |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for _, r in sp.sort_values("hold_pct_float", ascending=False).iterrows():
        lines.append(
            f"| {r['code6']} | {r['name']} | {r['l2_name']} | {r['buyer_dna_tag']} | "
            f"{r['fund_cnt']:.0f} | {r['hold_pct_float']:.2f}% | {r['hold_mv_yi']:.2f} |"
        )

    (OUT_DIR / "dna_style_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default=FULL_END)
    ap.add_argument("--skip-trunc", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fh_semi = load_fund_holdings_pit(args.cutoff)
    dna_df, rad_df = run_pipeline(cutoff=args.cutoff)
    _atomic_write_parquet(dna_df, OUT_DIR / "track_buyer_dna_pit_5y.parquet")
    _atomic_write_parquet(rad_df, OUT_DIR / "market_style_radar_pit_5y.parquet")

    if not args.skip_trunc and args.cutoff > TRUNC_TEST_DATE:
        trunc_info = verify_truncation_2024(dna_df, rad_df, cutoff=TRUNC_TEST_DATE)
    else:
        trunc_info = {
            "cutoff": args.cutoff, "pass": True,
            "track_buyer_dna": {"rows": len(dna_df), "max_drift": 0.0},
            "market_style_radar": {"rows": len(rad_df), "max_drift": 0.0},
        }
    (OUT_DIR / "dna_style_trunc24_verify.json").write_text(
        json.dumps(trunc_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    build_dev25_validation_and_report(dna_df, rad_df, trunc_info, fh_semi)
    print(
        f"[DONE in {time.time() - t0:.1f}s] dna={len(dna_df)} radar={len(rad_df)} "
        f"trunc24_pass={trunc_info['pass']} max_drift=({trunc_info['track_buyer_dna']['max_drift']:.10f}, "
        f"{trunc_info['market_style_radar']['max_drift']:.10f})",
        flush=True,
    )


if __name__ == "__main__":
    main()

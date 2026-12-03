#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_data_hub.py — Memory-lean, strictly PIT daily price, tradability, ST, and benchmark hub
covering 2019-06-01 .. 2026-12-02 across all candidate tickers (Peak RSS strictly < 1200 MB).
Zero yfinance (D12). Read-only on upstream/production data; SQLite strictly ?mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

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

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

AD_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
SW_PARQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
W1B_PARQ = DATA_DIR / "v3_deps/w1b_daily_pit_panel_2016_2026.parquet"
CSI300_PARQ = SIM / "backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"

S1_PARQ = SIM / "backtests_astock2/v33_s1_s3_local_pit_theme_20261202/s1_theme_candidates_full.parquet"
S2_PARQ = SIM / "backtests_astock2/v32_s2_sector_first_leader_20261202/_cand_full_compact.parquet"
S3_PARQ = SIM / "backtests_astock2/v33_s1_s3_local_pit_theme_20261202/s3_theme_candidates_full.parquet"
S4_PARQ = SIM / "backtests_astock2/v33_s1_s3_local_pit_theme_20261202/s4_theme_candidates_full.parquet"
V33_RES_JSON = SIM / "backtests_astock2/v33_s1_s3_local_pit_theme_20261202/step5_results.json"

E3_WIDE_PARQ = SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec/_cache/wide_20cm_600vec.parquet"
E3_DIR_R1 = SIM / "backtests_astock/rd_human_opt_20261203/e3_human_consensus"
E3_DIR_R2 = SIM / "backtests_astock/rd_human_opt_20261203/e3_human_r2"
E3_500_DIR = SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec"

E2_LIQ08_PARQ = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2/_cache/liq08_full_20261201.parquet"
E2_DIR_R1 = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
E2_DIR_R2 = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2"
E2_500_DIR = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _round2(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 100.0 + 0.5 + 1e-9) / 100.0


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


def _collect_candidate_tickers() -> set[str]:
    tks: set[str] = set()
    s1 = pd.read_parquet(S1_PARQ, columns=["ticker", "sc_C_sector_leader"])
    tks.update(s1.loc[s1["sc_C_sector_leader"] >= 125, "ticker"].astype(str).tolist())
    s2 = pd.read_parquet(S2_PARQ, columns=["ticker", "sc_orig"])
    tks.update(s2.loc[s2["sc_orig"] >= 91, "ticker"].astype(str).tolist())
    s3 = pd.read_parquet(S3_PARQ, columns=["ticker", "score"])
    tks.update(s3.loc[s3["score"] >= 118, "ticker"].astype(str).tolist())
    s4 = pd.read_parquet(S4_PARQ, columns=["ticker", "orig_sc", "orig_pass_gate"])
    tks.update(s4.loc[s4["orig_pass_gate"] & (s4["orig_sc"] >= 118), "ticker"].astype(str).tolist())

    e3 = pd.read_parquet(E3_WIDE_PARQ, columns=["ticker", "cand_amt_wan", "float_mv_yi", "ret1_sig", "r5_prev", "vol_ma20_ratio", "vol_prev_ratio"])
    m3 = (e3["cand_amt_wan"] >= 6000.0) & (e3["float_mv_yi"] <= 90.0) & (e3["ret1_sig"].between(0.03, 0.18)) & (e3["r5_prev"] <= 0.20) & ((e3["vol_ma20_ratio"] >= 1.2) | (e3["vol_prev_ratio"] >= 1.2))
    tks.update(e3.loc[m3, "ticker"].astype(str).tolist())

    e2 = pd.read_parquet(E2_LIQ08_PARQ, columns=["code", "amt_t_yi", "sc_human", "d8_mkt_ew_ret_5d", "d8_mkt_zhaban_rate_t"])
    g16 = (e2["d8_mkt_ew_ret_5d"] > -0.03) & (e2["d8_mkt_zhaban_rate_t"] < 0.36)
    for c in e2.loc[g16 & (e2["amt_t_yi"] >= 0.8) & (e2["sc_human"] >= 75.0), "code"].astype(str).str.zfill(6).unique():
        sfx = ".SH" if c.startswith(("6", "9")) else ".SZ"
        tks.add(f"{c}{sfx}")
    del s1, s2, s3, s4, e3, e2
    gc.collect()
    pa.default_memory_pool().release_unused()
    return {t for t in tks if _classify_board_id(t) in (1, 2, 3)}


def _roll_mean(arr: np.ndarray, w: int, min_p: int) -> np.ndarray:
    return pd.DataFrame(arr).rolling(w, min_periods=min_p).mean().to_numpy(dtype=np.float32)


def build_or_load_px_hub(end_cutoff: str = "2026-12-02", use_cache: bool = True) -> dict[str, Any]:
    tag = end_cutoff.replace("-", "")
    cp = CACHE_DIR / f"px_hub_{tag}.pkl"
    if use_cache and cp.exists():
        with open(cp, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    cand_tks = sorted(_collect_candidate_tickers())
    tk_set = set(cand_tks)
    t_cut = pd.Timestamp("2019-06-01")
    t_end = pd.Timestamp(end_cutoff)

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"]
    frames = []
    all_dates_set: set[str] = set()
    for p in (AD_PARQ, DELIST_PARQ):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=250_000, columns=cols):
            df_b = batch.to_pandas()
            df_b = df_b[(df_b["date"] >= t_cut) & (df_b["date"] <= t_end)]
            if df_b.empty:
                continue
            if p == AD_PARQ:
                all_dates_set.update(pd.to_datetime(df_b["date"].unique()).strftime("%Y-%m-%d").tolist())
            sub_b = df_b[df_b["ticker"].isin(tk_set)]
            if not sub_b.empty:
                frames.append(sub_b)
        pa.default_memory_pool().release_unused()

    sub = pd.concat(frames, ignore_index=True)
    del frames
    sub["date_s"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
    sub = sub.sort_values(["ticker", "date_s"], kind="mergesort").drop_duplicates(["ticker", "date_s"], keep="first").reset_index(drop=True)
    na_q = sub["qfq_factor"].isna() | (sub["qfq_factor"] <= 0)
    if na_q.any():
        sub.loc[na_q, "qfq_factor"] = 1.0
        sub.loc[na_q, "adj_close"] = sub.loc[na_q, "close"]

    dates = np.array(sorted(all_dates_set | set(sub["date_s"].unique())), dtype="<U10")
    tickers = np.array(cand_tks, dtype=str)
    codes = np.array([t[:6] for t in tickers], dtype="<U6")
    T, M = len(dates), len(tickers)
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2m = {str(t): m for m, t in enumerate(tickers)}
    c2m = {str(c): m for m, c in enumerate(codes)}

    ti = sub["date_s"].map(d2i).to_numpy(np.int32)
    tm = sub["ticker"].map(t2m).to_numpy(np.int32)

    def mk(arr, dtype=np.float32, fill=np.nan):
        mat = np.full((T, M), fill, dtype=dtype)
        mat[ti, tm] = arr.astype(dtype, copy=False)
        return mat

    open_raw = mk(sub["open"].to_numpy())
    high_raw = mk(sub["high"].to_numpy())
    low_raw = mk(sub["low"].to_numpy())
    close_raw = mk(sub["close"].to_numpy())
    ac = mk(sub["adj_close"].to_numpy())
    qfq = mk(sub["qfq_factor"].to_numpy())
    vol = mk(sub["volume"].to_numpy(), fill=0.0)
    del sub, ti, tm
    gc.collect()
    pa.default_memory_pool().release_unused()

    ht = np.isfinite(close_raw) & (close_raw > 0) & (vol > 0) & np.isfinite(open_raw) & (open_raw > 0)
    del vol
    ao = np.where(ht & (qfq > 0), open_raw / qfq, np.nan).astype(np.float32)
    ah = np.where(ht & (qfq > 0), high_raw / qfq, np.nan).astype(np.float32)
    al = np.where(ht & (qfq > 0), low_raw / qfq, np.nan).astype(np.float32)
    ac_ff = pd.DataFrame(np.where(ht & np.isfinite(ac) & (ac > 0), ac, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
    pac = np.vstack([np.full((1, M), np.nan, dtype=np.float32), ac_ff[:-1]])
    ref_prev_c = pac * qfq

    is_st_mat = np.full((T, M), np.nan, dtype=np.float32)
    pf_val = pq.ParquetFile(VAL_PARQ)
    for batch in pf_val.iter_batches(batch_size=200_000, columns=["date", "ticker", "isST"]):
        vb = batch.to_pandas()
        vb = vb[(vb["date"] >= "2019-06-01") & (vb["date"] <= end_cutoff) & vb["ticker"].isin(tk_set)]
        if vb.empty:
            continue
        v_ti = vb["date"].map(d2i).to_numpy()
        v_tm = vb["ticker"].map(t2m).to_numpy()
        ok_v = pd.notna(v_ti) & pd.notna(v_tm)
        if ok_v.any():
            is_st_mat[v_ti[ok_v].astype(np.int32), v_tm[ok_v].astype(np.int32)] = vb.loc[ok_v, "isST"].to_numpy(np.float32)
    pa.default_memory_pool().release_unused()
    is_st = pd.DataFrame(is_st_mat).ffill().fillna(0.0).to_numpy() > 0.5
    del is_st_mat
    gc.collect()
    if end_cutoff > "2026-11-26":
        st_j = json.loads(ST_UNIV_JSON.read_text(encoding="utf-8"))
        st_codes = {str(x)[-6:].zfill(6) for x in st_j.get("codes", [])}
        st_m = np.array([c in st_codes for c in codes], dtype=bool)
        is_st[dates > "2026-11-26", :] |= st_m[None, :]

    board_id = np.array([_classify_board_id(str(t)) for t in tickers], dtype=np.int8)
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
    del one_zt_v3, one_dt_v3, lim_v3

    zt_px = _round2(ref_prev_c * (1.0 + lim_e))
    dt_px = _round2(ref_prev_c * (1.0 - lim_e))
    zt_px_adj = np.where(np.isfinite(zt_px) & (qfq > 0), zt_px / qfq, np.nan).astype(np.float32)
    is_zt = ht & np.isfinite(zt_px) & (close_raw >= zt_px - 0.005)
    is_dt = ht & np.isfinite(dt_px) & (close_raw <= dt_px + 0.005)
    is_locked_dt = is_dt & (high_raw <= dt_px + 0.005)
    one_zt_e = ht & (np.abs(high_raw - low_raw) <= 0.005) & is_zt
    is_zt_open_e = ht & np.isfinite(zt_px) & (open_raw >= zt_px - 0.005)
    buyable_open_e = ht & (~is_st) & (~one_zt_e) & (~is_zt_open_e) & np.isfinite(ao) & (ao > 0)
    sellable_open_e = ht & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (open_raw > dt_px + 0.005)
    sellable_close_strict = ht & (~is_dt) & np.isfinite(ac) & (ac > 0)
    sellable_close_nonldt = ht & (~is_locked_dt) & np.isfinite(ac) & (ac > 0)
    del open_raw, high_raw, low_raw, close_raw, qfq, ref_prev_c, lim_e, st_lim_e, zt_px, dt_px, one_zt_e, is_zt_open_e, op_ret, ac
    gc.collect()

    last_idx = np.full(M, -1, dtype=np.int32)
    for m in range(M):
        nz = np.flatnonzero(ht[:, m])
        if len(nz) > 0:
            last_idx[m] = int(nz[-1])

    ma5 = _roll_mean(ac_ff, 5, 3)

    c300_df = pd.read_parquet(CSI300_PARQ)
    c300_df["d"] = c300_df["date"].astype(str).str[:10]
    c300_s = c300_df.sort_values("d").drop_duplicates("d").set_index("d")["csi300_close"].reindex(dates).ffill().to_numpy(np.float64)

    w1b = pd.read_parquet(W1B_PARQ, columns=["date", "dmp_csi300_close", "dmp_csi1000_close"])
    w1b["d"] = w1b["date"].astype(str).str[:10]
    w1b = w1b.sort_values("d").drop_duplicates("d").set_index("d").reindex(dates).ffill()
    c300_aligned = np.where(dates <= "2026-11-27", w1b["dmp_csi300_close"].to_numpy(np.float64), c300_s)
    c1000_w1b = w1b["dmp_csi1000_close"].to_numpy(np.float64)

    hub = {
        "dates": dates, "T": T, "M": M, "d2i": d2i, "t2m": t2m, "c2m": c2m,
        "tickers": tickers, "codes": codes, "board_id": board_id,
        "ht": ht, "ao": ao, "ah": ah, "al": al, "ac_ff": ac_ff, "pac": pac,
        "is_st": is_st, "last_idx": last_idx,
        "buyable_v3": buyable_v3, "sellable_open_v3": sellable_open_v3,
        "zt_px_adj": zt_px_adj, "is_zt": is_zt, "is_dt": is_dt, "is_locked_dt": is_locked_dt,
        "buyable_open_e": buyable_open_e, "sellable_open_e": sellable_open_e,
        "sellable_close_strict": sellable_close_strict, "sellable_close_nonldt": sellable_close_nonldt,
        "ma5": ma5, "c300_c": c300_aligned, "c300_raw_parq": c300_s, "c1000_c": c1000_w1b,
    }
    with open(cp, "wb") as f:
        pickle.dump(hub, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[_data_hub] Built & cached px_hub ({T}x{M}) in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    return hub

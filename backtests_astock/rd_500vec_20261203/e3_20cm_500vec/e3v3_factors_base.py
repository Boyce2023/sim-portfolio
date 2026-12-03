#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v3_factors_base.py — Hot-data D1..D9 base factor context & candidate enricher (~286 PIT factors).
Strictly ZERO deleted paths (no inst_beta_20261127 / rd016), ZERO yfinance (D12), SQLite strictly ?mode=ro.
Uses sw_2021_pit_clean.parquet (+ csrc_industry_pit_clean.csv fallback), clean_lhb_5y.parquet,
ths_pit_youzi_5y.parquet directly from sim-portfolio/data/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from e3v3_themes import compile_theme_matchers

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
MARGIN_PARQ = DATA_DIR / "a_margin_pit_2015_2026.parquet"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
YOUZI_PARQ = DATA_DIR / "ths_pit_youzi_5y.parquet"
LHB_PARQ = DATA_DIR / "clean_lhb_5y.parquet"
SW21_PARQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
CSRC_PIT_CSV = DATA_DIR / "csrc_industry_pit_clean.csv"
ZT_TAPE_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"


def build_sw2_pit_matrix(d: dict[str, Any], end_cutoff: str | None = "2026-12-01") -> tuple[np.ndarray, dict[int, str], int]:
    """
    Strictly PIT SW2 industry ID matrix (T x N):
    - Advances only on start_date <= dates[ti] (ignores future end_date -> exact truncation parity!).
    - Pre-2021-07-30 fallback from sw2021 legacy industry_code[:4] & csrc_industry_pit_clean.csv.
    """
    dates = d["dates"]
    T, N = d["T"], d["N"]
    c2j = d["c2j"]
    sw2_vocab: dict[str, int] = {"UNK": 0}
    sw2_id_mat = np.zeros((T, N), dtype=np.int16)

    def _gid(name: str) -> int:
        if name not in sw2_vocab:
            sw2_vocab[name] = len(sw2_vocab)
        return sw2_vocab[name]

    events: list[tuple[int, int, int, int]] = []  # (start_ti, prio, j, gid)
    sw_df = pd.read_parquet(SW21_PARQ, columns=["code", "industry_code", "sw2", "start_date", "is_sw2021"])
    sw_df["sd"] = sw_df["start_date"].astype(str).str[:10]
    if end_cutoff:
        sw_df = sw_df[sw_df["sd"] <= end_cutoff]
    for r in sw_df.itertuples(index=False):
        jj = c2j.get(str(r.code).zfill(6))
        if jj is None:
            continue
        nm = str(r.sw2).strip() if pd.notna(r.sw2) and str(r.sw2).strip() else ""
        prio = 2
        if not nm:
            ic = str(r.industry_code or "").strip()
            nm = f"SW1_{ic[:4]}" if len(ic) >= 4 else ""
            prio = 1
        if not nm:
            continue
        ti_s = int(np.searchsorted(dates, r.sd, side="left"))
        if ti_s < T:
            events.append((ti_s, prio, jj, _gid(nm)))

    if CSRC_PIT_CSV.exists():
        csrc = pd.read_csv(CSRC_PIT_CSV, usecols=["sec_code", "industry", "start_date"], dtype=str).fillna("")
        csrc["sd"] = csrc["start_date"].str[:10]
        if end_cutoff:
            csrc = csrc[csrc["sd"] <= end_cutoff]
        for r in csrc.itertuples(index=False):
            jj = c2j.get(str(r.sec_code).strip().zfill(6))
            ind = str(r.industry or "").strip()
            if jj is None or not ind:
                continue
            ti_s = int(np.searchsorted(dates, r.sd, side="left"))
            if ti_s < T:
                events.append((ti_s, 0, jj, _gid(f"CSRC_{ind[:3]}")))

    last_ev: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for ts, prio, jj, gid in events:
        last_ev[jj].append((ts, prio, gid))
    for jj, lst in last_ev.items():
        lst.sort(key=lambda x: (x[0], x[1]))
        # Deduplicate same start_ti taking highest priority
        dedup: list[tuple[int, int]] = []
        for ts, _, gid in lst:
            if dedup and dedup[-1][0] == ts:
                dedup[-1] = (ts, gid)
            else:
                dedup.append((ts, gid))
        for idx_k, (ts, gid) in enumerate(dedup):
            hi_ti = dedup[idx_k + 1][0] if idx_k + 1 < len(dedup) else T
            sw2_id_mat[ts:hi_ti, jj] = gid

    id_to_name = {v: k for k, v in sw2_vocab.items()}
    return sw2_id_mat, id_to_name, 0


def build_base_factor_context(d: dict[str, Any], end_cutoff: str | None = "2026-12-01") -> dict[str, Any]:
    """
    Build base auxiliary PIT matrices from hot data ONLY:
    - Price/tech extensions (pos180, brk180, dsh120, amt20v60, vwap_s20, clx_trap)
    - SW2 industry matrix + V3.3 S2 metrics (sw2_r1/r5/r20/dd40/dd120/el/rk_el/d5/zt5/sh_ratio/inst_l3)
    - Valuation, Margin, ZT micro tape, Youzi/LHB 5Y (with separated Q/Top/Surf/Inst/Lhasa seats!),
      Industry Heat, Community, KPL/IR recency
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"trunc_{end_cutoff}" if end_cutoff else "full"
    cpath = CACHE_DIR / f"e3v3_base_ctx_{tag}.pkl"
    if cpath.exists():
        with open(cpath, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    dates = d["dates"]
    T, N, K = d["T"], d["N"], d["K"]
    d2i, c2j, t2j, th2k = d["d2i"], d["c2j"], d["t2j"], d["th2k"]
    print(f"[Base Ctx 1/5] Extra technicals & strict PIT SW2 matrices ({T}x{N})...", flush=True)

    ac_ff = d["adj_close_ff"]
    ah, al, ht = d["adj_high"], d["adj_low"], d["has_trade"]
    amt, vol, turn = d["amt"], d["vol"], d["turn"]

    def _shift_ret(k_lag: int) -> np.ndarray:
        prev = np.vstack([np.full((k_lag, N), np.nan, dtype=np.float32), ac_ff[:-k_lag]])
        return np.where(prev > 0, ac_ff / prev - 1.0, np.nan).astype(np.float32)

    r60 = _shift_ret(60)
    ma60 = pd.DataFrame(ac_ff).rolling(60, min_periods=20).mean().to_numpy(dtype=np.float32)
    hi20 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(20, min_periods=5).max().to_numpy(dtype=np.float32)
    lo20 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(20, min_periods=5).min().to_numpy(dtype=np.float32)
    hi60 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(60, min_periods=10).max().to_numpy(dtype=np.float32)
    lo60 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(60, min_periods=10).min().to_numpy(dtype=np.float32)
    hi120 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(120, min_periods=20).max().to_numpy(dtype=np.float32)
    hi180 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(180, min_periods=20).max().to_numpy(dtype=np.float32)
    lo180 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(180, min_periods=20).min().to_numpy(dtype=np.float32)
    hi250 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(250, min_periods=20).max().to_numpy(dtype=np.float32)
    lo250 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(250, min_periods=20).min().to_numpy(dtype=np.float32)

    pos180 = np.where(hi180 > lo180, (ac_ff - lo180) / (hi180 - lo180), 0.5).astype(np.float32)
    brk180 = np.where(hi180 > 0, ac_ff / hi180, 0.5).astype(np.float32)
    pos250 = np.where(hi250 > lo250, (ac_ff - lo250) / (hi250 - lo250), 0.5).astype(np.float32)
    dd20 = np.where(hi20 > 0, ac_ff / hi20 - 1.0, 0.0).astype(np.float32)
    dd60 = np.where(hi60 > 0, ac_ff / hi60 - 1.0, 0.0).astype(np.float32)
    dd120 = np.where(hi120 > 0, ac_ff / hi120 - 1.0, 0.0).astype(np.float32)
    reb20 = np.where(lo20 > 0, ac_ff / lo20 - 1.0, 0.0).astype(np.float32)
    reb60 = np.where(lo60 > 0, ac_ff / lo60 - 1.0, 0.0).astype(np.float32)

    # Days since 120d high (V3.3 S2/S3 dsh120 washout bell curve!)
    dsh120 = np.full((T, N), 60.0, dtype=np.float32)
    for j_col in range(N):
        last_hi_ti, cur_hi = -1, -1.0
        for ti_d in range(T):
            if ht[ti_d, j_col] and np.isfinite(ah[ti_d, j_col]):
                v = float(ah[ti_d, j_col])
                # rolling 120d argmax fast approximation via reset if new 120d high
                if ti_d == 0 or (np.isfinite(hi120[ti_d, j_col]) and v >= float(hi120[ti_d, j_col]) * 0.999):
                    last_hi_ti = ti_d
            if last_hi_ti >= 0:
                dsh120[ti_d, j_col] = float(ti_d - last_hi_ti)

    std5 = pd.DataFrame(d["ret1"]).rolling(5, min_periods=3).std().to_numpy(dtype=np.float32)
    std20 = pd.DataFrame(d["ret1"]).rolling(20, min_periods=10).std().to_numpy(dtype=np.float32)
    vol_compress = np.where(std20 > 1e-6, std5 / std20, 1.0).astype(np.float32)
    prev_hi20 = np.vstack([np.full((1, N), np.nan, dtype=np.float32), hi20[:-1]])
    prev_hi60 = np.vstack([np.full((1, N), np.nan, dtype=np.float32), hi60[:-1]])
    ma3_vol_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), pd.DataFrame(np.where(ht, vol, np.nan)).rolling(3, min_periods=2).mean().to_numpy(dtype=np.float32)[:-1]])
    ma20_vol_only = pd.DataFrame(np.where(ht, vol, np.nan)).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    vol_3v20 = np.where(ma20_vol_only > 0, ma3_vol_prev / ma20_vol_only, 1.0).astype(np.float32)

    day_amp = np.where(ht & (d["ref_prev_c"] > 0), (d["high_raw"] - d["low_raw"]) / d["ref_prev_c"], np.nan).astype(np.float32)
    amp_5d = pd.DataFrame(day_amp).rolling(5, min_periods=2).mean().to_numpy(dtype=np.float32)
    amt_nan = np.where(ht, amt, np.nan)
    amt_ma20 = pd.DataFrame(amt_nan).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    amt_ma60 = pd.DataFrame(amt_nan).rolling(60, min_periods=15).mean().to_numpy(dtype=np.float32)
    amt20v60 = np.where(amt_ma60 > 0, amt_ma20 / amt_ma60, 1.0).astype(np.float32)
    # 20d cumulative VWAP distance: ac / (sum(amt_20) / sum(vol_20)) - 1 (qfq adjusted via adj_close_ff proxy)
    vwap20 = pd.DataFrame(np.where(ht, ac_ff * vol, np.nan)).rolling(20, min_periods=5).sum().to_numpy(dtype=np.float32) / np.maximum(
        pd.DataFrame(np.where(ht, vol, np.nan)).rolling(20, min_periods=5).sum().to_numpy(dtype=np.float32), 1.0
    )
    f_vwap_s20 = np.where(vwap20 > 0, ac_ff / vwap20 - 1.0, 0.0).astype(np.float32)
    turn_ma5 = pd.DataFrame(np.where(ht, turn, np.nan)).rolling(5, min_periods=2).mean().to_numpy(dtype=np.float32)
    turn_ma20 = pd.DataFrame(np.where(ht, turn, np.nan)).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    zt_cnt_250 = pd.DataFrame(d["is_zt"].astype(np.float32)).rolling(250, min_periods=1).sum().to_numpy(dtype=np.float32)
    zt_20_30_tot = np.sum(d["is_zt"] & (d["is_20_mat"] | d["is_30_mat"]) & ht & (~d["is_st"]), axis=1)

    th_zt_10d = pd.DataFrame(d["th_zt_cnt"]).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int16)
    th_zt_20d = pd.DataFrame(d["th_zt_cnt"]).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)
    top20_flag = (d["th_rk_r1"] >= 0.80).astype(np.int8)
    th_top20_days5 = pd.DataFrame(top20_flag).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int8)
    th_top20_days10 = pd.DataFrame(top20_flag).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int8)
    th_top10_streak = np.zeros((T, K), dtype=np.int16)
    for ti_d in range(1, T):
        is_t10 = (d["th_rk_r1"][ti_d] >= 0.90) | (d["th_zt_cnt"][ti_d] >= 3)
        th_top10_streak[ti_d] = np.where(is_t10, th_top10_streak[ti_d - 1] + 1, 0)

    # Strictly PIT SW2 matrix & daily SW2 cross-sectional + intra-sector features
    sw2, sw2_id_to_name, unk2 = build_sw2_pit_matrix(d, end_cutoff=end_cutoff)
    sw2_r1 = np.zeros((T, N), dtype=np.float32)
    sw2_r5 = np.zeros((T, N), dtype=np.float32)
    sw2_r20 = np.zeros((T, N), dtype=np.float32)
    sw2_dd40 = np.zeros((T, N), dtype=np.float32)
    sw2_dd120 = np.zeros((T, N), dtype=np.float32)
    sw2_rk5 = np.full((T, N), 0.5, dtype=np.float32)
    sw2_rk20 = np.full((T, N), 0.5, dtype=np.float32)
    sw2_rk20_int = np.full((T, N), 99, dtype=np.int16)
    sw2_rk_el_int = np.full((T, N), 99, dtype=np.int16)
    sw2_zt = np.zeros((T, N), dtype=np.int16)
    sw2_zt5 = np.zeros((T, N), dtype=np.float32)
    sw2_d5 = np.full((T, N), 0.5, dtype=np.float32)
    sw2_sh_ratio = np.ones((T, N), dtype=np.float32)
    sw2_streak = np.zeros((T, N), dtype=np.float32)
    sw2_pab20 = np.full((T, N), 0.5, dtype=np.float32)
    intra_sw2_r5 = np.full((T, N), 0.5, dtype=np.float32)
    intra_sw2_r20 = np.full((T, N), 0.5, dtype=np.float32)
    intra_sw2_r60 = np.full((T, N), 0.5, dtype=np.float32)
    intra_sw2_brk180 = np.full((T, N), 0.5, dtype=np.float32)

    # Track rolling SW2 EW index per group for sw2_dd40 / sw2_dd120 / sw2_streak
    n_sw_g = max(sw2_id_to_name.keys()) + 1
    sw2_idx_hist = np.ones((T, n_sw_g), dtype=np.float64)
    sw2_zt_hist = np.zeros((T, n_sw_g), dtype=np.float32)
    sw2_cnt_hist = np.zeros((T, n_sw_g), dtype=np.float32)
    sw2_amt_hist = np.full((T, n_sw_g), np.nan, dtype=np.float32)
    for ti_d in range(1, T):
        ok = ht[ti_d] & (~d["is_st"][ti_d]) & (sw2[ti_d] != unk2) & (d["board_id"][None, :] != 4)[0]
        if ok.any():
            js_ok = np.flatnonzero(ok)
            g_arr = sw2[ti_d, js_ok]
            df_s = pd.DataFrame({
                "g": g_arr, "r1": d["ret1"][ti_d, js_ok], "r5": d["r5"][ti_d, js_ok],
                "r20": d["r20"][ti_d, js_ok], "r60": r60[ti_d, js_ok], "brk": brk180[ti_d, js_ok],
                "zt": d["is_zt"][ti_d, js_ok].astype(np.float32), "amt": amt[ti_d, js_ok],
                "ab20": (ac_ff[ti_d, js_ok] > d["ma20"][ti_d, js_ok]).astype(np.float32),
                "up5": (d["r5"][ti_d, js_ok] > 0).astype(np.float32),
            })
            grp = df_s.groupby("g").agg(
                r1=("r1", "mean"), r5=("r5", "mean"), r20=("r20", "mean"),
                zt=("zt", "sum"), amt=("amt", "mean"), ab20=("ab20", "mean"),
                up5=("up5", "mean"), n=("r1", "count"),
            )
            for gg, row in grp.iterrows():
                sw2_idx_hist[ti_d, gg] = sw2_idx_hist[ti_d - 1, gg] * (1.0 + (float(row["r1"]) if pd.notna(row["r1"]) else 0.0))
                sw2_zt_hist[ti_d, gg] = float(row["zt"])
                sw2_cnt_hist[ti_d, gg] = float(row["n"])
                sw2_amt_hist[ti_d, gg] = float(row["amt"]) if pd.notna(row["amt"]) else np.nan
            # Carry forward any groups not traded
            untouched = np.setdiff1d(np.arange(n_sw_g), grp.index.to_numpy())
            sw2_idx_hist[ti_d, untouched] = sw2_idx_hist[ti_d - 1, untouched]

            gv = grp[grp["n"] >= 3].copy()
            if len(gv) >= 5 and ti_d >= 25:
                rk5_d = gv["r5"].rank(pct=True).fillna(0.5).to_dict()
                rk20_d = gv["r20"].rank(pct=True).fillna(0.5).to_dict()
                rk20_i_d = gv["r20"].rank(ascending=False, method="min").fillna(99).to_dict()
                # sw2_el composite (d5 + d20 + zt5 + shr)
                gids = gv.index.to_numpy()
                lo5, lo20, lo40, lo120 = max(0, ti_d - 4), max(0, ti_d - 19), max(0, ti_d - 39), max(0, ti_d - 119)
                zt5_v = np.sum(sw2_zt_hist[lo5 : ti_d + 1, gids], axis=0) / np.maximum(1.0, gv["n"].to_numpy() * 5.0)
                shr_v = np.nan_to_num(
                    np.nanmean(sw2_amt_hist[lo5 : ti_d + 1, gids], axis=0) / np.maximum(1.0, np.nanmean(sw2_amt_hist[lo20 : ti_d + 1, gids], axis=0)),
                    nan=1.0,
                )
                el_sc = 0.35 * gv["up5"].to_numpy() + 0.30 * gv["ab20"].to_numpy() + 0.20 * np.clip(zt5_v * 12.0, 0, 1) + 0.15 * np.clip((shr_v - 0.85) / 0.5, 0, 1)
                el_rk_s = pd.Series(el_sc, index=gids).rank(ascending=False, method="min").fillna(99).to_dict()
                dd40_d = {int(g): float(sw2_idx_hist[ti_d, g] / max(1e-6, np.max(sw2_idx_hist[lo40 : ti_d + 1, g])) - 1.0) for g in gids}
                dd120_d = {int(g): float(sw2_idx_hist[ti_d, g] / max(1e-6, np.max(sw2_idx_hist[lo120 : ti_d + 1, g])) - 1.0) for g in gids}
                zt5_d = {int(g): float(v) for g, v in zip(gids, zt5_v)}
                shr_d = {int(g): float(v) if np.isfinite(v) else 1.0 for g, v in zip(gids, shr_v)}
                d5_d = gv["up5"].to_dict()
                ab20_d = gv["ab20"].to_dict()
                r1_d = grp["r1"].fillna(0.0).to_dict()
                r5_d = grp["r5"].fillna(0.0).to_dict()
                r20_d = grp["r20"].fillna(0.0).to_dict()
                zt_d = grp["zt"].to_dict()

                sw2_r1[ti_d, js_ok] = [r1_d.get(int(g), 0.0) for g in g_arr]
                sw2_r5[ti_d, js_ok] = [r5_d.get(int(g), 0.0) for g in g_arr]
                sw2_r20[ti_d, js_ok] = [r20_d.get(int(g), 0.0) for g in g_arr]
                sw2_rk5[ti_d, js_ok] = [rk5_d.get(int(g), 0.5) for g in g_arr]
                sw2_rk20[ti_d, js_ok] = [rk20_d.get(int(g), 0.5) for g in g_arr]
                sw2_rk20_int[ti_d, js_ok] = [int(rk20_i_d.get(int(g), 99)) for g in g_arr]
                sw2_rk_el_int[ti_d, js_ok] = [int(el_rk_s.get(int(g), 99)) for g in g_arr]
                sw2_zt[ti_d, js_ok] = [int(zt_d.get(int(g), 0)) for g in g_arr]
                sw2_zt5[ti_d, js_ok] = [zt5_d.get(int(g), 0.0) for g in g_arr]
                sw2_d5[ti_d, js_ok] = [d5_d.get(int(g), 0.5) for g in g_arr]
                sw2_pab20[ti_d, js_ok] = [ab20_d.get(int(g), 0.5) for g in g_arr]
                sw2_sh_ratio[ti_d, js_ok] = [shr_d.get(int(g), 1.0) for g in g_arr]
                sw2_dd40[ti_d, js_ok] = [dd40_d.get(int(g), 0.0) for g in g_arr]
                sw2_dd120[ti_d, js_ok] = [dd120_d.get(int(g), 0.0) for g in g_arr]
                # Intra-sector percentiles vectorized via groupby rank
                intra_sw2_r5[ti_d, js_ok] = df_s.groupby("g")["r5"].rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32)
                intra_sw2_r20[ti_d, js_ok] = df_s.groupby("g")["r20"].rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32)
                intra_sw2_r60[ti_d, js_ok] = df_s.groupby("g")["r60"].rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32)
                intra_sw2_brk180[ti_d, js_ok] = df_s.groupby("g")["brk"].rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32)

    print("[Base Ctx 2/5] Loading Valuation, Margin & ZT micro tape...", flush=True)
    tot_mv = np.full((T, N), np.nan, dtype=np.float32)
    pe_pit = np.full((T, N), np.nan, dtype=np.float32)
    pb_pit = np.full((T, N), np.nan, dtype=np.float32)
    pf_val = pq.ParquetFile(VAL_PARQ)
    for b in pf_val.iter_batches(batch_size=500_000, columns=["date", "ticker", "total_mv_yi", "peTTM_pit", "pbMRQ_pit"]):
        vb = b.to_pandas()
        vb = vb[(vb["date"] >= str(dates[0])) & vb["ticker"].isin(t2j)]
        if end_cutoff:
            vb = vb[vb["date"] <= end_cutoff]
        if vb.empty:
            continue
        vti, vtj = vb["date"].map(d2i).to_numpy(), vb["ticker"].map(t2j).to_numpy()
        ok = pd.notna(vti) & pd.notna(vtj)
        vti, vtj = vti[ok].astype(np.int32), vtj[ok].astype(np.int32)
        tot_mv[vti, vtj] = vb.loc[ok, "total_mv_yi"].to_numpy(dtype=np.float32)
        pe_pit[vti, vtj] = vb.loc[ok, "peTTM_pit"].to_numpy(dtype=np.float32)
        pb_pit[vti, vtj] = vb.loc[ok, "pbMRQ_pit"].to_numpy(dtype=np.float32)
    tot_mv = np.where(np.isfinite(tot_mv) & (tot_mv > 0), tot_mv, d["float_mv"]).astype(np.float32)
    tot_mv = pd.DataFrame(tot_mv).ffill().to_numpy(dtype=np.float32)
    pe_pit = pd.DataFrame(pe_pit).ffill().to_numpy(dtype=np.float32)
    pb_pit = pd.DataFrame(pb_pit).ffill().to_numpy(dtype=np.float32)

    margin_rzyezb = np.full((T, N), np.nan, dtype=np.float32)
    margin_rzye = np.full((T, N), np.nan, dtype=np.float32)
    margin_rzjme = np.full((T, N), np.nan, dtype=np.float32)
    for b in pq.ParquetFile(MARGIN_PARQ).iter_batches(batch_size=500_000, columns=["pit_avail_date", "code", "rzye", "rzjme", "rzyezb"]):
        mb = b.to_pandas()
        mb["dt"] = mb["pit_avail_date"].astype(str).str[:10]
        mb = mb[mb["dt"] >= str(dates[0])]
        if end_cutoff:
            mb = mb[mb["dt"] <= end_cutoff]
        if mb.empty:
            continue
        mti, mtj = mb["dt"].map(d2i).to_numpy(), mb["code"].astype(str).str.zfill(6).map(c2j).to_numpy()
        ok = pd.notna(mti) & pd.notna(mtj)
        mti, mtj = mti[ok].astype(np.int32), mtj[ok].astype(np.int32)
        margin_rzyezb[mti, mtj] = mb.loc[ok, "rzyezb"].to_numpy(dtype=np.float32)
        margin_rzye[mti, mtj] = mb.loc[ok, "rzye"].to_numpy(dtype=np.float32)
        margin_rzjme[mti, mtj] = mb.loc[ok, "rzjme"].to_numpy(dtype=np.float32)
    margin_rzye = pd.DataFrame(margin_rzye).ffill(limit=5).to_numpy(dtype=np.float32)
    margin_rzyezb = pd.DataFrame(margin_rzyezb).ffill(limit=5).to_numpy(dtype=np.float32)
    margin_rzjme5 = pd.DataFrame(margin_rzjme).fillna(0.0).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    margin_rzye_5ago = np.vstack([np.full((5, N), np.nan, dtype=np.float32), margin_rzye[:-5]])
    margin_chg5 = np.where(margin_rzye_5ago > 0, margin_rzye / margin_rzye_5ago - 1.0, 0.0).astype(np.float32)
    margin_rzye_20ago = np.vstack([np.full((20, N), np.nan, dtype=np.float32), margin_rzye[:-20]])
    margin_chg20 = np.where(margin_rzye_20ago > 0, margin_rzye / margin_rzye_20ago - 1.0, 0.0).astype(np.float32)

    zt_seal_yi = np.zeros((T, N), dtype=np.float32)
    zt_open_cnt = np.zeros((T, N), dtype=np.int16)
    zt_early_seal = np.zeros((T, N), dtype=np.int8)
    con_zt = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    q_zt = "SELECT trade_date, sec_code, seal_amount, open_board_count, first_seal_time FROM zt_micro_tape"
    if end_cutoff:
        q_zt += f" WHERE trade_date <= '{end_cutoff}'"
    for dt_s, c6, samt, obc, fst in con_zt.execute(q_zt):
        ti_z, jj_z = d2i.get(str(dt_s)[:10]), c2j.get(str(c6).zfill(6))
        if ti_z is not None and jj_z is not None:
            zt_seal_yi[ti_z, jj_z] = float(samt or 0.0) / 1e8
            zt_open_cnt[ti_z, jj_z] = int(obc or 0)
            if fst and str(fst) < "10:00:00":
                zt_early_seal[ti_z, jj_z] = 1
    con_zt.close()

    print("[Base Ctx 3/5] Loading Youzi & LHB 5Y flows + separated seats + SW2 inst L3...", flush=True)
    yz_all = np.zeros((T, N), dtype=np.float32)
    yz_cap = np.zeros((T, N), dtype=np.float32)
    yz_org = np.zeros((T, N), dtype=np.float32)
    yz_icons = np.zeros((T, N), dtype=np.int16)
    yz_cnt = np.zeros((T, N), dtype=np.int8)
    yz_df = pd.read_parquet(YOUZI_PARQ, columns=["date", "stock_code", "all_inflow", "cap_inflow", "org_inflow", "n_capital_icons"])
    yz_df["dt"] = yz_df["date"].astype(str).str[:10]
    if end_cutoff:
        yz_df = yz_df[yz_df["dt"] <= end_cutoff]
    yz_df = yz_df.groupby(["dt", "stock_code"], as_index=False).agg(
        all_inflow=("all_inflow", "sum"), cap_inflow=("cap_inflow", "sum"),
        org_inflow=("org_inflow", "sum"), n_icons=("n_capital_icons", "max"),
    )
    for r in yz_df.itertuples(index=False):
        ti_y, jj_y = d2i.get(r.dt), c2j.get(str(r.stock_code).zfill(6))
        if ti_y is not None and jj_y is not None:
            yz_all[ti_y, jj_y] = float(r.all_inflow or 0.0) / 1e4
            yz_cap[ti_y, jj_y] = float(r.cap_inflow or 0.0) / 1e4
            yz_org[ti_y, jj_y] = float(r.org_inflow or 0.0) / 1e4
            yz_icons[ti_y, jj_y] = int(r.n_icons or 0)
            yz_cnt[ti_y, jj_y] = 1
    del yz_df

    # Detailed LHB seat decomposition (from clean_lhb_5y.parquet)
    lhb_lhasa = np.zeros((T, N), dtype=np.int16)
    lhb_top_yz_cnt = np.zeros((T, N), dtype=np.int16)
    lhb_top_yz_net = np.zeros((T, N), dtype=np.float32)
    lhb_surf_cnt = np.zeros((T, N), dtype=np.int16)
    lhb_q_buy_cnt = np.zeros((T, N), dtype=np.int16)
    lhb_q_sell_cnt = np.zeros((T, N), dtype=np.int16)
    lhb_inst_buy_cnt = np.zeros((T, N), dtype=np.int16)
    lhb_inst_sell_cnt = np.zeros((T, N), dtype=np.int16)
    lhb_inst_net = np.zeros((T, N), dtype=np.float32)
    lhb_tot_net = np.zeros((T, N), dtype=np.float32)
    lhb_lhasa_ratio = np.zeros((T, N), dtype=np.float32)

    lhb_df = pd.read_parquet(LHB_PARQ, columns=["date", "stock_code", "dept_name", "BUY", "SELL", "NET"])
    lhb_df["dt"] = lhb_df["date"].astype(str).str[:10]
    if end_cutoff:
        lhb_df = lhb_df[lhb_df["dt"] <= end_cutoff]
    cat_names = {"自然人", "中小投资者", "其他自然人", "机构投资者", "深股通投资者", "机构", "沪股通", "投资者分类"}
    dnm = lhb_df["dept_name"].astype(str)
    lhb_df = lhb_df[~dnm.isin(cat_names)].copy()
    dnm = lhb_df["dept_name"].astype(str)
    lhb_df["is_lh_b"] = ((lhb_df["BUY"] > 0) & dnm.str.contains("拉萨|山南|昌都", na=False)).astype(np.int16)
    lhb_df["lh_b_amt"] = np.where(lhb_df["is_lh_b"] > 0, lhb_df["BUY"].fillna(0.0), 0.0)
    lhb_df["is_top_b"] = ((lhb_df["BUY"] > 0) & dnm.str.contains(
        "大连金马路|大连黄河路|六一中路|二纬路|东直门南大街|广渠门内大街|上海江苏路|上海建国西路|杭州延安路|陕西分公司|西安朱雀大街|南京太平南路|宁波桑田路|上海宛平南路|上海红宝石路|上海茅台路|宁波和源路|北京长椿街",
        na=False,
    )).astype(np.int16)
    lhb_df["top_net"] = np.where(dnm.str.contains(
        "大连金马路|大连黄河路|六一中路|二纬路|东直门南大街|广渠门内大街|上海江苏路|上海建国西路|杭州延安路|陕西分公司|西安朱雀大街|南京太平南路|宁波桑田路|上海宛平南路|上海红宝石路|上海茅台路|宁波和源路|北京长椿街",
        na=False,
    ), lhb_df["NET"].fillna(0.0), 0.0)
    lhb_df["is_surf_b"] = ((lhb_df["BUY"] > 0) & dnm.str.contains("杭州上塘路|宜昌沿江大道|宜昌珍珠路|佛山绿景路|佛山季华|江阴.*营业部|苏州.*营业部", na=False)).astype(np.int16)
    q_rx = "量化|华鑫.*上海分公司|国际金融.*上海分公司|中信.*上海分公司|高盛|瑞银|西安西大街|国泰君安.*总部|国泰海通.*总部|摩根大通"
    lhb_df["is_qb"] = ((lhb_df["BUY"] > 0) & dnm.str.contains(q_rx, na=False)).astype(np.int16)
    lhb_df["is_qs"] = ((lhb_df["SELL"] > 0) & dnm.str.contains(q_rx, na=False)).astype(np.int16)
    lhb_df["is_ib"] = ((lhb_df["BUY"] > 0) & dnm.str.contains("机构专用", na=False)).astype(np.int16)
    lhb_df["is_is"] = ((lhb_df["SELL"] > 0) & dnm.str.contains("机构专用", na=False)).astype(np.int16)
    lhb_df["i_net"] = np.where(dnm.str.contains("机构专用", na=False), lhb_df["NET"].fillna(0.0), 0.0)

    lhb_g = lhb_df.groupby(["dt", "stock_code"], as_index=False).agg(
        lh_b=("is_lh_b", "sum"), lh_amt=("lh_b_amt", "sum"), buy_tot=("BUY", "sum"),
        net_tot=("NET", "sum"), top_b=("is_top_b", "sum"), top_net=("top_net", "sum"),
        surf_b=("is_surf_b", "sum"), qb=("is_qb", "sum"), qs=("is_qs", "sum"),
        ib=("is_ib", "sum"), is_c=("is_is", "sum"), inet=("i_net", "sum"),
    )
    for r in lhb_g.itertuples(index=False):
        ti_l, jj_l = d2i.get(r.dt), c2j.get(str(r.stock_code).zfill(6))
        if ti_l is not None and jj_l is not None:
            lhb_lhasa[ti_l, jj_l] = int(r.lh_b)
            lhb_top_yz_cnt[ti_l, jj_l] = int(r.top_b)
            lhb_top_yz_net[ti_l, jj_l] = float(r.top_net) / 1e4
            lhb_surf_cnt[ti_l, jj_l] = int(r.surf_b)
            lhb_q_buy_cnt[ti_l, jj_l] = int(r.qb)
            lhb_q_sell_cnt[ti_l, jj_l] = int(r.qs)
            lhb_inst_buy_cnt[ti_l, jj_l] = int(r.ib)
            lhb_inst_sell_cnt[ti_l, jj_l] = int(r.is_c)
            lhb_inst_net[ti_l, jj_l] = float(r.inet) / 1e4
            lhb_tot_net[ti_l, jj_l] = float(r.net_tot) / 1e4
            lhb_lhasa_ratio[ti_l, jj_l] = float(r.lh_amt / max(float(r.buy_tot or 0.0), 1.0))
    del lhb_df, lhb_g

    # Compute SW2 3d institutional lead flow (sw2_inst_l3: z-scored across SW2s daily!)
    sw2_inst_l3 = np.zeros((T, N), dtype=np.float32)
    sw2_inst_hist = np.zeros((T, n_sw_g), dtype=np.float64)
    for ti_d in range(1, T):
        nz = np.flatnonzero((lhb_inst_net[ti_d] != 0) & (sw2[ti_d] != unk2))
        for jj in nz:
            sw2_inst_hist[ti_d, sw2[ti_d, jj]] += float(lhb_inst_net[ti_d, jj])
    sw2_inst_3d_sum = pd.DataFrame(sw2_inst_hist).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float64)
    for ti_d in range(25, T):
        ok = ht[ti_d] & (sw2[ti_d] != unk2)
        if not ok.any():
            continue
        js_ok = np.flatnonzero(ok)
        g_uniq = np.unique(sw2[ti_d, js_ok])
        if len(g_uniq) < 5:
            continue
        vals = sw2_inst_3d_sum[ti_d, g_uniq]
        std_v = float(np.std(vals))
        if std_v > 1e-6:
            z_map = {int(g): float((v - np.mean(vals)) / std_v) for g, v in zip(g_uniq, vals)}
            sw2_inst_l3[ti_d, js_ok] = [z_map.get(int(g), 0.0) for g in sw2[ti_d, js_ok]]

    # Rolling stock-level Youzi / LHB seat vectors
    yz_cnt_10d = pd.DataFrame(yz_cnt).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int16)
    yz_cap_10d = pd.DataFrame(yz_cap).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    yz_org_10d = pd.DataFrame(yz_org).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    yz_all_5d = pd.DataFrame(yz_all).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    lhb_lh_5d = pd.DataFrame(lhb_lhasa).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    lhb_top_yz_5d = pd.DataFrame(lhb_top_yz_cnt).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    lhb_top_yz_net5 = pd.DataFrame(lhb_top_yz_net).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    lhb_surf_5d = pd.DataFrame(lhb_surf_cnt).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    lhb_qb_5d = pd.DataFrame(lhb_q_buy_cnt).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    lhb_qs_5d = pd.DataFrame(lhb_q_sell_cnt).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    lhb_inst_net5 = pd.DataFrame(lhb_inst_net).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    lhb_inst_sell5 = pd.DataFrame(lhb_inst_sell_cnt).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)

    # Theme-level Youzi/Org & Dragon ZT micro tape (T x K)
    th_yz_cap = np.zeros((T, K), dtype=np.float32)
    th_yz_cnt_day = np.zeros((T, K), dtype=np.int16)
    th_yz_org = np.zeros((T, K), dtype=np.float32)
    th_yz_icons = np.zeros((T, K), dtype=np.int32)
    th_lhasa = np.zeros((T, K), dtype=np.int32)
    th_drag_seal_yi = np.zeros((T, K), dtype=np.float32)
    th_drag_open_cnt = np.zeros((T, K), dtype=np.int16)
    th_drag_early_seal = np.zeros((T, K), dtype=np.int8)
    th_echelon_depth = np.zeros((T, K), dtype=np.int16)
    th_n_2b_plus = np.zeros((T, K), dtype=np.int16)
    th_n_3b_plus = np.zeros((T, K), dtype=np.int16)

    theme_avail_ti = d["theme_avail_ti"]
    k_stocks = [(np.flatnonzero(theme_avail_ti[:, k] < 999999), theme_avail_ti[theme_avail_ti[:, k] < 999999, k]) for k in range(K)]
    for ti_d in range(20, T):
        for k in range(K):
            js, avs = k_stocks[k]
            u = js[avs < ti_d]
            if len(u) == 0:
                continue
            th_yz_cap[ti_d, k] = float(np.sum(yz_cap[ti_d, u]))
            th_yz_cnt_day[ti_d, k] = int(np.sum(yz_cnt[ti_d, u]))
            th_yz_org[ti_d, k] = float(np.sum(yz_org[ti_d, u]))
            th_yz_icons[ti_d, k] = int(np.sum(yz_icons[ti_d, u]))
            th_lhasa[ti_d, k] = int(np.sum(lhb_lhasa[ti_d, u]))
            zt_u = u[d["is_zt"][ti_d, u]]
            if len(zt_u):
                stks = d["streak"][ti_d, zt_u]
                th_echelon_depth[ti_d, k] = int(len(np.unique(stks)))
                th_n_2b_plus[ti_d, k] = int(np.sum(stks >= 2))
                th_n_3b_plus[ti_d, k] = int(np.sum(stks >= 3))
                drag_j = int(zt_u[np.argmax(stks)])
                th_drag_seal_yi[ti_d, k] = float(zt_seal_yi[ti_d, drag_j])
                th_drag_open_cnt[ti_d, k] = int(zt_open_cnt[ti_d, drag_j])
                th_drag_early_seal[ti_d, k] = int(zt_early_seal[ti_d, drag_j])

    th_yz_cap_3d = pd.DataFrame(th_yz_cap).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    th_yz_cnt_3d = pd.DataFrame(th_yz_cnt_day).rolling(3, min_periods=1).sum().to_numpy(dtype=np.int16)
    th_yz_org_3d = pd.DataFrame(th_yz_org).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    th_yz_icons_3d = pd.DataFrame(th_yz_icons).rolling(3, min_periods=1).sum().to_numpy(dtype=np.int32)
    th_lhasa_3d = pd.DataFrame(th_lhasa).rolling(3, min_periods=1).sum().to_numpy(dtype=np.int32)

    print("[Base Ctx 4/5] Loading Industry Heat 79-col (+CS ranks) & Community...", flush=True)
    heat_cols = [
        "trade_date", "theme_layer", "theme_name", "flash_cnt", "flash_share_5d",
        "surge_ratio_5d_vs_60d", "heat_z_20d", "heat_z_60d", "mainline_20d_z120",
        "top3_streak_days", "top5_days_in_20d", "ir_cnt_5d", "ir_surge_z_60d",
        "flash_x_ir_resonance", "broker_report_share", "broker_report_share_z_60d",
        "inst_ind_lead_z", "retail_lag_z", "inst_lead_minus_retail_lag",
        "early_inst_golden_flag", "inst_ind_lead_z_3layer", "inst_lead_minus_retail_lag_3layer",
    ]
    hdf = pd.read_parquet(HEAT_PARQ, columns=heat_cols)
    hdf = hdf[hdf["theme_layer"] == "SUB_THEME"].copy()
    if end_cutoff:
        hdf = hdf[hdf["trade_date"].astype(str).str[:10] <= end_cutoff]
    # Add cross-sectional daily ranks across SUB_THEMES to defeat macro crawl-drift!
    for c_rk in ("heat_z_20d", "ir_surge_z_60d", "inst_ind_lead_z", "inst_lead_minus_retail_lag"):
        hdf[f"{c_rk}_cs_pct"] = hdf.groupby("trade_date")[c_rk].rank(pct=True).fillna(0.5)
    matchers = compile_theme_matchers()
    h2t = matchers["heat_to_themes"]
    h_num_cols = heat_cols[3:]
    h_cs_cols = [f"{c}_cs_pct" for c in ("heat_z_20d", "ir_surge_z_60d", "inst_ind_lead_z", "inst_lead_minus_retail_lag")]
    heat_tensor = np.zeros((T, K, len(h_num_cols)), dtype=np.float32)
    heat_cs_tensor = np.full((T, K, len(h_cs_cols)), 0.5, dtype=np.float32)
    for r in hdf.itertuples(index=False):
        ths = h2t.get(str(r.theme_name), [])
        ti_h = d2i.get(str(r.trade_date)[:10])
        if not ths or ti_h is None:
            continue
        vals = np.array([float(getattr(r, c)) if pd.notna(getattr(r, c)) else 0.0 for c in h_num_cols], dtype=np.float32)
        cs_vals = np.array([float(getattr(r, c)) if pd.notna(getattr(r, c)) else 0.5 for c in h_cs_cols], dtype=np.float32)
        for th in ths:
            kk = th2k.get(th)
            if kk is not None:
                heat_tensor[ti_h, kk] = np.maximum(heat_tensor[ti_h, kk], vals)
                heat_cs_tensor[ti_h, kk] = np.maximum(heat_cs_tensor[ti_h, kk], cs_vals)

    comm_gb = np.zeros((T, N), dtype=np.int16)
    comm_xq = np.zeros((T, N), dtype=np.int16)
    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    q_cm = "SELECT source, symbol, substr(pub_datetime_cst,1,10) as dt, count(*) as cnt FROM community_posts WHERE source IN ('eastmoney_guba','guba','xueqiu') GROUP BY source, symbol, dt"
    for src, sym, dt_s, cnt in con_cm.execute(q_cm):
        if not dt_s or (end_cutoff and dt_s > end_cutoff):
            continue
        ti_c, jj_c = d2i.get(str(dt_s)), c2j.get(str(sym)[-6:].zfill(6))
        if ti_c is not None and jj_c is not None:
            if src == "xueqiu": comm_xq[ti_c, jj_c] += int(cnt)
            else: comm_gb[ti_c, jj_c] += int(cnt)
    con_cm.close()
    comm_gb_5d = pd.DataFrame(comm_gb).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    comm_gb_20d = pd.DataFrame(comm_gb).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)
    comm_xq_5d = pd.DataFrame(comm_xq).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    comm_xq_20d = pd.DataFrame(comm_xq).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)

    print("[Base Ctx 5/5] Indexing KPL_FIRST_ADD & denial-stripped IR_MENTION recency...", flush=True)
    kpl_add_tis: dict[tuple[int, int], list[int]] = defaultdict(list)
    kpl_add_emg: dict[tuple[int, int], bool] = {}
    kpl_add_days: dict[tuple[int, int], int] = {}
    for ev in d["c1_events"]:
        jj, t_av = c2j.get(ev["code"]), d2i.get(ev["tradable_t1_date"])
        if jj is None or t_av is None: continue
        for th in ev["themes"]:
            kk = th2k.get(th)
            if kk is not None:
                kpl_add_tis[(jj, kk)].append(t_av)
                kpl_add_emg[(jj, kk)] = bool(ev["is_emerging_year_add"])
                kpl_add_days[(jj, kk)] = int(ev["total_appear_days"])
    ir_add_tis: dict[tuple[int, int], list[int]] = defaultdict(list)
    ir_all_tis: dict[int, list[int]] = defaultdict(list)
    for ev in d["c2_events"]:
        jj, kk, t_av = c2j.get(ev["code"]), th2k.get(ev["theme"]), d2i.get(ev["safe_eod_date"])
        if jj is not None and kk is not None and t_av is not None:
            ir_add_tis[(jj, kk)].append(t_av); ir_all_tis[jj].append(t_av)
    for k_d in kpl_add_tis: kpl_add_tis[k_d].sort()
    for k_d in ir_add_tis: ir_add_tis[k_d].sort()
    for j_k in ir_all_tis: ir_all_tis[j_k].sort()

    ctx = {
        "r60": r60, "ma60": ma60, "pos180": pos180, "brk180": brk180, "pos250": pos250,
        "dd20": dd20, "dd60": dd60, "dd120": dd120, "reb20": reb20, "reb60": reb60, "dsh120": dsh120,
        "vol_compress": vol_compress, "amp_5d": amp_5d, "amt_ma20": amt_ma20, "amt20v60": amt20v60,
        "f_vwap_s20": f_vwap_s20, "turn_ma5": turn_ma5, "turn_ma20": turn_ma20,
        "zt_cnt_250": zt_cnt_250, "zt_20_30_tot": zt_20_30_tot, "prev_hi20": prev_hi20, "prev_hi60": prev_hi60, "vol_3v20": vol_3v20,
        "th_zt_10d": th_zt_10d, "th_zt_20d": th_zt_20d, "th_top20_days5": th_top20_days5, "th_top20_days10": th_top20_days10, "th_top10_streak": th_top10_streak,
        "sw2": sw2, "sw2_id_to_name": sw2_id_to_name, "sw2_r1": sw2_r1, "sw2_r5": sw2_r5, "sw2_r20": sw2_r20,
        "sw2_dd40": sw2_dd40, "sw2_dd120": sw2_dd120, "sw2_rk5": sw2_rk5, "sw2_rk20": sw2_rk20,
        "sw2_rk20_int": sw2_rk20_int, "sw2_rk_el_int": sw2_rk_el_int, "sw2_zt": sw2_zt, "sw2_zt5": sw2_zt5,
        "sw2_d5": sw2_d5, "sw2_sh_ratio": sw2_sh_ratio, "sw2_pab20": sw2_pab20, "sw2_inst_l3": sw2_inst_l3,
        "intra_sw2_r5": intra_sw2_r5, "intra_sw2_r20": intra_sw2_r20, "intra_sw2_r60": intra_sw2_r60, "intra_sw2_brk180": intra_sw2_brk180,
        "tot_mv": tot_mv, "pe_pit": pe_pit, "pb_pit": pb_pit,
        "margin_rzyezb": margin_rzyezb, "margin_rzye": margin_rzye, "margin_rzjme5": margin_rzjme5, "margin_chg5": margin_chg5, "margin_chg20": margin_chg20,
        "zt_seal_yi": zt_seal_yi, "zt_open_cnt": zt_open_cnt, "zt_early_seal": zt_early_seal,
        "yz_cnt_10d": yz_cnt_10d, "yz_cap_10d": yz_cap_10d, "yz_org_10d": yz_org_10d, "yz_all_5d": yz_all_5d, "lhb_lh_5d": lhb_lh_5d,
        "lhb_top_yz_5d": lhb_top_yz_5d, "lhb_top_yz_net5": lhb_top_yz_net5, "lhb_surf_5d": lhb_surf_5d,
        "lhb_qb_5d": lhb_qb_5d, "lhb_qs_5d": lhb_qs_5d, "lhb_inst_net5": lhb_inst_net5, "lhb_inst_sell5": lhb_inst_sell5,
        "lhb_lhasa_ratio": lhb_lhasa_ratio, "lhb_tot_net": lhb_tot_net,
        "th_yz_cnt_3d": th_yz_cnt_3d, "th_yz_cap": th_yz_cap, "th_yz_org": th_yz_org, "th_yz_icons": th_yz_icons,
        "th_lhasa": th_lhasa, "th_yz_cap_3d": th_yz_cap_3d, "th_yz_org_3d": th_yz_org_3d, "th_yz_icons_3d": th_yz_icons_3d, "th_lhasa_3d": th_lhasa_3d,
        "th_drag_seal_yi": th_drag_seal_yi, "th_drag_open_cnt": th_drag_open_cnt, "th_drag_early_seal": th_drag_early_seal,
        "th_echelon_depth": th_echelon_depth, "th_n_2b_plus": th_n_2b_plus, "th_n_3b_plus": th_n_3b_plus,
        "heat_tensor": heat_tensor, "h_num_cols": h_num_cols, "heat_cs_tensor": heat_cs_tensor, "h_cs_cols": h_cs_cols,
        "comm_gb_5d": comm_gb_5d, "comm_gb_20d": comm_gb_20d, "comm_xq_5d": comm_xq_5d, "comm_xq_20d": comm_xq_20d,
        "kpl_add_tis": dict(kpl_add_tis), "kpl_add_emg": kpl_add_emg, "kpl_add_days": kpl_add_days,
        "ir_add_tis": dict(ir_add_tis), "ir_all_tis": dict(ir_all_tis),
    }
    with open(cpath, "wb") as f:
        pickle.dump(ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Base Ctx Done] Built in {time.time() - t0:.1f}s.", flush=True)
    return ctx


def enrich_base_286(df: pd.DataFrame, d: dict[str, Any], ctx: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Vectorized enrichment producing clean hot-data D1..D9 (~286 PIT factors)."""
    if df.empty:
        return df, {}
    t0 = time.time()
    n = len(df)
    sig_ti = df["sig_ti"].to_numpy(dtype=np.int32)
    buy_ti = df["buy_ti"].to_numpy(dtype=np.int32)
    jj = df["j"].to_numpy(dtype=np.int32)
    kk = df["theme_k"].to_numpy(dtype=np.int32)
    is_eod = (df["buy_mode"].to_numpy() == "EOD")
    lag_ti = np.where(is_eod, np.maximum(0, sig_ti - 1), sig_ti)
    pre_ti = np.maximum(0, sig_ti - 1)

    f: dict[str, np.ndarray] = {}
    dims: dict[str, list[str]] = {
        "D1_ThemePersistence": [], "D2_DragonHighLow": [], "D3_StagnationTech": [],
        "D4_SizeLiquidityVal": [], "D5_NewAddPurity": [], "D6_HeatCommunity": [],
        "D7_YouziInstMargin": [], "D8_MarketRegime": [], "D9_Interactions": [],
    }

    def add(dim_k: str, name: str, arr: Any) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        a = np.where(np.isfinite(a), a, 0.0).astype(np.float32)
        f[name] = a
        if name not in dims[dim_k]:
            dims[dim_k].append(name)
        return a

    # --- D1: Theme Persistence & Echelon ---
    add("D1_ThemePersistence", "d1_th_ew_r1", d["th_ew_r1"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_ew_r3", d["th_ew_r3"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_ew_r5", d["th_ew_r5"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_ew_r10", d["th_ew_r10"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r1", d["th_rk_r1"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r3", d["th_rk_r3"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r5", d["th_rk_r5"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r10", d["th_rk_r10"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r1_prev", d["th_rk_r1"][pre_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r5_prev", d["th_rk_r5"][pre_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk5_ge90", d["th_rk_r5"][sig_ti, kk] >= 0.90)
    add("D1_ThemePersistence", "d1_th_rk5_ge85", d["th_rk_r5"][sig_ti, kk] >= 0.85)
    add("D1_ThemePersistence", "d1_th_rk3_ge85", d["th_rk_r3"][sig_ti, kk] >= 0.85)
    add("D1_ThemePersistence", "d1_th_ex_mkt_1d", f["d1_th_ew_r1"] - d["mkt_ew_ret"][sig_ti])
    csi_r5 = d["csi300_r5"][sig_ti]
    add("D1_ThemePersistence", "d1_th_ex_csi_5d", f["d1_th_ew_r5"] - csi_r5)
    add("D1_ThemePersistence", "d1_th_zt_cnt", d["th_zt_cnt"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_zt_3d", d["th_zt_3d"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_zt_5d", d["th_zt_5d"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_zt_10d", ctx["th_zt_10d"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_zt_20d", ctx["th_zt_20d"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_zt_accel", f["d1_th_zt_cnt"] / (f["d1_th_zt_5d"] / 5.0 + 0.25))
    add("D1_ThemePersistence", "d1_th_hot_days_5d", d["th_hot_days_5d"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_hot_streak", d["th_hot_streak"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_top20_days5", ctx["th_top20_days5"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_top20_days10", ctx["th_top20_days10"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_top10_streak", ctx["th_top10_streak"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_echelon_depth", ctx["th_echelon_depth"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_n_2b_plus", ctx["th_n_2b_plus"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_n_3b_plus", ctx["th_n_3b_plus"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_bj_peer_up", d["th_bj_peer_up"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_c20_peer_zt", d["th_c20_peer_zt"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_sw2_r1", ctx["sw2_r1"][sig_ti, jj])
    add("D1_ThemePersistence", "d1_sw2_r5", ctx["sw2_r5"][sig_ti, jj])
    add("D1_ThemePersistence", "d1_sw2_r20", ctx["sw2_r20"][sig_ti, jj])
    add("D1_ThemePersistence", "d1_sw2_rk5", ctx["sw2_rk5"][sig_ti, jj])
    add("D1_ThemePersistence", "d1_sw2_rk20", ctx["sw2_rk20"][sig_ti, jj])
    add("D1_ThemePersistence", "d1_sw2_zt", ctx["sw2_zt"][sig_ti, jj])

    # --- D2: Dragon State ---
    add("D2_DragonHighLow", "d2_drag_streak", d["th_dragon_streak"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_streak_prev", d["th_dragon_streak"][pre_ti, kk])
    add("D2_DragonHighLow", "d2_drag_streak_ge3", d["th_dragon_streak"][sig_ti, kk] >= 3)
    add("D2_DragonHighLow", "d2_drag_streak_ge4", d["th_dragon_streak"][sig_ti, kk] >= 4)
    add("D2_DragonHighLow", "d2_drag_streak_ge5", d["th_dragon_streak"][sig_ti, kk] >= 5)
    add("D2_DragonHighLow", "d2_drag_r10", d["th_dragon_r10"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_r20", d["th_dragon_r20"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_r10_ge50", d["th_dragon_r10"][sig_ti, kk] >= 0.50)
    add("D2_DragonHighLow", "d2_drag_r20_ge80", d["th_dragon_r20"][sig_ti, kk] >= 0.80)
    add("D2_DragonHighLow", "d2_drag_min_hr10", d["th_dragon_min_hr10"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_hr10_le25", d["th_dragon_min_hr10"][sig_ti, kk] <= 25.0)
    add("D2_DragonHighLow", "d2_drag_hr10_le15", d["th_dragon_min_hr10"][sig_ti, kk] <= 15.0)
    add("D2_DragonHighLow", "d2_drag_hr10_pressure", np.clip(100.0 - f["d2_drag_min_hr10"], 0.0, 120.0))
    add("D2_DragonHighLow", "d2_drag_yizi", d["th_dragon_yizi"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_yizi_prev", d["th_dragon_yizi"][pre_ti, kk])
    add("D2_DragonHighLow", "d2_drag_yizi_2d", d["th_dragon_yizi"][sig_ti, kk] | d["th_dragon_yizi"][pre_ti, kk])
    add("D2_DragonHighLow", "d2_drag_wave2", d["th_dragon_wave2"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_wave2_2d", d["th_dragon_wave2"][sig_ti, kk] | d["th_dragon_wave2"][pre_ti, kk])
    add("D2_DragonHighLow", "d2_drag_break", d["th_dragon_break"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_break_prev", d["th_dragon_break"][pre_ti, kk])
    add("D2_DragonHighLow", "d2_drag_seal_yi_lag", ctx["th_drag_seal_yi"][lag_ti, kk])
    add("D2_DragonHighLow", "d2_drag_open_cnt_lag", ctx["th_drag_open_cnt"][lag_ti, kk])
    add("D2_DragonHighLow", "d2_drag_early_seal_lag", ctx["th_drag_early_seal"][lag_ti, kk])
    add("D2_DragonHighLow", "d2_drag_any_switch", (f["d2_drag_hr10_le25"] > 0.5) | (f["d2_drag_wave2"] > 0.5) | (f["d2_drag_yizi"] > 0.5) | (f["d2_drag_break"] > 0.5))
    add("D2_DragonHighLow", "d2_drag_streak_x_zt3d", f["d2_drag_streak"] * f["d1_th_zt_3d"])
    add("D2_DragonHighLow", "d2_drag_r20_x_persist", f["d2_drag_r20"] * f["d1_th_hot_streak"])
    add("D2_DragonHighLow", "d2_drag_crowded_ge6b", d["th_dragon_streak"][sig_ti, kk] >= 6)
    add("D2_DragonHighLow", "d2_drag_no_ech_gap", (f["d2_drag_streak"] >= 3) & (f["d1_th_n_2b_plus"] <= 1))

    # --- D3: Stagnation, Position & Vol-Price ---
    r1_s, r1_p1, r1_p2 = d["ret1"][sig_ti, jj], d["ret1"][pre_ti, jj], d["ret1"][np.maximum(0, sig_ti - 2), jj]
    r3_s, r5_s, r10_s, r20_s, r60_s = d["r3"][sig_ti, jj], d["r5"][sig_ti, jj], d["r10"][sig_ti, jj], d["r20"][sig_ti, jj], ctx["r60"][sig_ti, jj]
    r5_p, r10_p = df["r5_prev"].to_numpy(dtype=np.float32), df["r10_prev"].to_numpy(dtype=np.float32)
    add("D3_StagnationTech", "d3_ret1_sig", r1_s)
    add("D3_StagnationTech", "d3_ret1_prev1", r1_p1)
    add("D3_StagnationTech", "d3_ret1_prev2", r1_p2)
    add("D3_StagnationTech", "d3_open_gap_sig", d["open_gap"][sig_ti, jj])
    add("D3_StagnationTech", "d3_open_gap_buy", df["open_gap_buy"].to_numpy(dtype=np.float32))
    add("D3_StagnationTech", "d3_r3_sig", r3_s)
    add("D3_StagnationTech", "d3_r5_prev", r5_p)
    add("D3_StagnationTech", "d3_r10_prev", r10_p)
    add("D3_StagnationTech", "d3_r20_sig", r20_s)
    add("D3_StagnationTech", "d3_r60_sig", r60_s)
    add("D3_StagnationTech", "d3_lag_vs_th1", r1_s - f["d1_th_ew_r1"])
    add("D3_StagnationTech", "d3_lag_vs_th3", r3_s - f["d1_th_ew_r3"])
    add("D3_StagnationTech", "d3_lag_vs_th5", r5_p - f["d1_th_ew_r5"])
    add("D3_StagnationTech", "d3_lag_vs_th10", r10_p - f["d1_th_ew_r10"])
    add("D3_StagnationTech", "d3_lag_vs_drag10", r10_p - f["d2_drag_r10"])
    add("D3_StagnationTech", "d3_lag_vs_drag20", np.nan_to_num(r20_s) - f["d2_drag_r20"])
    add("D3_StagnationTech", "d3_lag_vs_sw2_5d", r5_p - f["d1_sw2_r5"])
    add("D3_StagnationTech", "d3_stag_r5_lt5", r5_p < 0.05)
    add("D3_StagnationTech", "d3_stag_r5_lt10", r5_p < 0.10)
    add("D3_StagnationTech", "d3_stag_r10_lt10", r10_p < 0.10)
    add("D3_StagnationTech", "d3_pos20", d["pos20"][sig_ti, jj])
    add("D3_StagnationTech", "d3_pos60", d["pos60"][sig_ti, jj])
    add("D3_StagnationTech", "d3_pos120", d["pos120"][sig_ti, jj])
    add("D3_StagnationTech", "d3_pos250", ctx["pos250"][sig_ti, jj])
    add("D3_StagnationTech", "d3_dd20", ctx["dd20"][sig_ti, jj])
    add("D3_StagnationTech", "d3_dd60", ctx["dd60"][sig_ti, jj])
    add("D3_StagnationTech", "d3_dd120", ctx["dd120"][sig_ti, jj])
    add("D3_StagnationTech", "d3_reb20", ctx["reb20"][sig_ti, jj])
    add("D3_StagnationTech", "d3_reb60", ctx["reb60"][sig_ti, jj])
    ac_s, ac_p = d["adj_close_ff"][sig_ti, jj], d["adj_close_ff"][pre_ti, jj]
    ma5_s, ma10_s, ma20_s, ma60_s = d["ma5"][sig_ti, jj], d["ma10"][sig_ti, jj], d["ma20"][sig_ti, jj], ctx["ma60"][sig_ti, jj]
    ma20_p = d["ma20"][pre_ti, jj]
    add("D3_StagnationTech", "d3_bias_ma5", np.where(ma5_s > 0, ac_s / ma5_s - 1.0, 0.0))
    add("D3_StagnationTech", "d3_bias_ma10", np.where(ma10_s > 0, ac_s / ma10_s - 1.0, 0.0))
    add("D3_StagnationTech", "d3_bias_ma20", np.where(ma20_s > 0, ac_s / ma20_s - 1.0, 0.0))
    add("D3_StagnationTech", "d3_bias_ma60", np.where(ma60_s > 0, ac_s / ma60_s - 1.0, 0.0))
    add("D3_StagnationTech", "d3_ma_bull", (ma5_s > ma10_s) & (ma10_s > ma20_s))
    add("D3_StagnationTech", "d3_ma_squeeze", np.where(ma20_s > 0, np.abs(ma5_s - ma20_s) / ma20_s, 0.0))
    add("D3_StagnationTech", "d3_cross_ma20", (ac_s > ma20_s) & (ac_p <= ma20_p))
    add("D3_StagnationTech", "d3_vol_compress", ctx["vol_compress"][sig_ti, jj])
    add("D3_StagnationTech", "d3_amp_5d", ctx["amp_5d"][sig_ti, jj])
    add("D3_StagnationTech", "d3_vol_prev_ratio", d["vol_prev_ratio"][sig_ti, jj])
    add("D3_StagnationTech", "d3_vol_ma5_ratio", d["vol_ma5_ratio"][sig_ti, jj])
    add("D3_StagnationTech", "d3_vol_ma20_ratio", d["vol_ma20_ratio"][sig_ti, jj])
    add("D3_StagnationTech", "d3_vol_pre_shrink", np.where(d["vol_ma20_ratio"][pre_ti, jj] > 0, d["vol_ma5_ratio"][pre_ti, jj] / np.maximum(d["vol_ma20_ratio"][pre_ti, jj], 0.1), 1.0))
    add("D3_StagnationTech", "d3_clv", d["clv"][sig_ti, jj])
    add("D3_StagnationTech", "d3_upper_shadow", d["upper_shadow"][sig_ti, jj])
    add("D3_StagnationTech", "d3_zt_cnt_60d", d["zt_cnt_60d"][sig_ti, jj])
    add("D3_StagnationTech", "d3_zt_cnt_250d", ctx["zt_cnt_250"][sig_ti, jj])

    # --- D4: Size, Liquidity, Valuation ---
    fmv, tmv = d["float_mv"][sig_ti, jj], ctx["tot_mv"][sig_ti, jj]
    amt_w, amt5_w, amt20_w = d["amt"][sig_ti, jj] / 1e4, d["amt_ma5"][sig_ti, jj] / 1e4, ctx["amt_ma20"][sig_ti, jj] / 1e4
    trn, trn5, trn20 = d["turn"][sig_ti, jj] * 100.0, ctx["turn_ma5"][sig_ti, jj] * 100.0, ctx["turn_ma20"][sig_ti, jj] * 100.0
    pe_v, pb_v = ctx["pe_pit"][sig_ti, jj], ctx["pb_pit"][sig_ti, jj]
    dl_arr = d["days_listed"][sig_ti, jj]

    add("D4_SizeLiquidityVal", "d4_fmv_yi", fmv)
    add("D4_SizeLiquidityVal", "d4_log_fmv", np.log1p(np.maximum(fmv, 0.0)))
    add("D4_SizeLiquidityVal", "d4_tot_mv_yi", tmv)
    add("D4_SizeLiquidityVal", "d4_float_ratio", np.where(tmv > 0, np.clip(fmv / tmv, 0.0, 1.0), 1.0))
    add("D4_SizeLiquidityVal", "d4_mv_lt_20", fmv < 20.0)
    add("D4_SizeLiquidityVal", "d4_mv_lt_35", fmv < 35.0)
    add("D4_SizeLiquidityVal", "d4_mv_lt_60", fmv < 60.0)
    add("D4_SizeLiquidityVal", "d4_mv_sweet_10_40", (fmv >= 10.0) & (fmv <= 40.0))
    add("D4_SizeLiquidityVal", "d4_amt_wan", amt_w)
    add("D4_SizeLiquidityVal", "d4_log_amt", np.log1p(np.maximum(amt_w, 0.0)))
    add("D4_SizeLiquidityVal", "d4_amt_ma5_wan", amt5_w)
    add("D4_SizeLiquidityVal", "d4_amt_ma20_wan", amt20_w)
    add("D4_SizeLiquidityVal", "d4_amt_ge_3000w", amt_w >= 3000.0)
    add("D4_SizeLiquidityVal", "d4_amt_ge_5000w", amt_w >= 5000.0)
    add("D4_SizeLiquidityVal", "d4_amt_surge_1v5", np.where(amt5_w > 0, amt_w / amt5_w, 1.0))
    add("D4_SizeLiquidityVal", "d4_amt_ratio_5v20", np.where(amt20_w > 0, amt5_w / amt20_w, 1.0))
    add("D4_SizeLiquidityVal", "d4_turn_pct", trn)
    add("D4_SizeLiquidityVal", "d4_turn_ma5_pct", trn5)
    add("D4_SizeLiquidityVal", "d4_turn_ma20_pct", trn20)
    add("D4_SizeLiquidityVal", "d4_turn_surge", np.where(trn20 > 0, trn / trn20, 1.0))
    add("D4_SizeLiquidityVal", "d4_turn_sweet", (trn >= 2.0) & (trn <= 12.0))
    add("D4_SizeLiquidityVal", "d4_close_raw", d["close_raw"][sig_ti, jj])
    add("D4_SizeLiquidityVal", "d4_pe_profitable", np.isfinite(pe_v) & (pe_v > 0) & (pe_v < 200))
    add("D4_SizeLiquidityVal", "d4_pb_mrq", np.clip(np.nan_to_num(pb_v, nan=3.0), 0.0, 30.0))
    add("D4_SizeLiquidityVal", "d4_days_listed", dl_arr)

    # --- D5: New Addition & Concept Purity ---
    days_since_kpl = np.full(n, 999.0, dtype=np.float32)
    days_since_ir = np.full(n, 999.0, dtype=np.float32)
    ir_cnt_all = np.zeros(n, dtype=np.float32)
    kpl_emg = np.zeros(n, dtype=np.float32)
    kpl_tot_d = np.zeros(n, dtype=np.float32)
    kpl_map, kpl_emg_m, kpl_days_m = ctx["kpl_add_tis"], ctx["kpl_add_emg"], ctx["kpl_add_days"]
    ir_map, ir_all_m = ctx["ir_add_tis"], ctx["ir_all_tis"]
    for idx_i in range(n):
        j_i, k_i, t_i, b_i = int(jj[idx_i]), int(kk[idx_i]), int(sig_ti[idx_i]), int(buy_ti[idx_i])
        kl = kpl_map.get((j_i, k_i))
        if kl:
            pos = int(np.searchsorted(kl, b_i, side="right")) - 1
            if pos >= 0:
                days_since_kpl[idx_i] = float(b_i - kl[pos])
                kpl_emg[idx_i] = 1.0 if kpl_emg_m.get((j_i, k_i), False) else 0.0
                kpl_tot_d[idx_i] = float(kpl_days_m.get((j_i, k_i), 1))
        chk_t = t_i if is_eod[idx_i] else b_i
        irl = ir_map.get((j_i, k_i))
        if irl:
            pos = int(np.searchsorted(irl, chk_t, side="right")) - 1
            if pos >= 0: days_since_ir[idx_i] = float(chk_t - irl[pos])
        ira = ir_all_m.get(j_i)
        if ira:
            ir_cnt_all[idx_i] = float(int(np.searchsorted(ira, chk_t, side="right")) - int(np.searchsorted(ira, max(0, chk_t - 60), side="left")))

    src_mask = df["src_mask"].to_numpy(dtype=np.int8)
    n_linked = df["n_linked_themes"].to_numpy(dtype=np.float32)
    mpct = df["mainop_pct"].to_numpy(dtype=np.float32)
    add("D5_NewAddPurity", "d5_days_since_kpl", np.minimum(days_since_kpl, 250.0))
    add("D5_NewAddPurity", "d5_kpl_add_3d", days_since_kpl <= 3.0)
    add("D5_NewAddPurity", "d5_kpl_add_5d", days_since_kpl <= 5.0)
    add("D5_NewAddPurity", "d5_kpl_add_10d", days_since_kpl <= 10.0)
    add("D5_NewAddPurity", "d5_kpl_add_20d", days_since_kpl <= 20.0)
    add("D5_NewAddPurity", "d5_kpl_emg_yr", kpl_emg)
    add("D5_NewAddPurity", "d5_kpl_hist_days", np.minimum(kpl_tot_d, 30.0))
    add("D5_NewAddPurity", "d5_days_since_ir", np.minimum(days_since_ir, 250.0))
    add("D5_NewAddPurity", "d5_ir_in_1d", days_since_ir <= 1.0)
    add("D5_NewAddPurity", "d5_ir_in_3d", days_since_ir <= 3.0)
    add("D5_NewAddPurity", "d5_ir_in_5d", days_since_ir <= 5.0)
    add("D5_NewAddPurity", "d5_ir_in_10d", days_since_ir <= 10.0)
    add("D5_NewAddPurity", "d5_ir_in_20d", days_since_ir <= 20.0)
    add("D5_NewAddPurity", "d5_ir_in_60d", days_since_ir <= 60.0)
    add("D5_NewAddPurity", "d5_ir_cnt_60d", ir_cnt_all)
    add("D5_NewAddPurity", "d5_any_newadd_10d", (days_since_kpl <= 10.0) | (days_since_ir <= 10.0))
    add("D5_NewAddPurity", "d5_any_newadd_20d", (days_since_kpl <= 20.0) | (days_since_ir <= 20.0))
    add("D5_NewAddPurity", "d5_mainop_pct", mpct)
    add("D5_NewAddPurity", "d5_has_mainop", (src_mask & 4) > 0)
    add("D5_NewAddPurity", "d5_has_ir", (src_mask & 2) > 0)
    add("D5_NewAddPurity", "d5_has_kpl", (src_mask & 1) > 0)
    add("D5_NewAddPurity", "d5_mainop_ge20", mpct >= 20.0)
    add("D5_NewAddPurity", "d5_mainop_ge50", mpct >= 50.0)
    add("D5_NewAddPurity", "d5_n_linked_themes", n_linked)
    add("D5_NewAddPurity", "d5_pure_theme_le2", n_linked <= 2.0)
    add("D5_NewAddPurity", "d5_multi_src_confirm", ((src_mask & 1) > 0).astype(int) + ((src_mask & 2) > 0).astype(int) + ((src_mask & 4) > 0).astype(int) >= 2)
    add("D5_NewAddPurity", "d5_old_cold_new_theme", (dl_arr >= 250.0) & ((days_since_ir <= 20.0) | (days_since_kpl <= 20.0)))

    # --- D6..D8 & Extra 42 Base Factors ---
    h_vals = ctx["heat_tensor"][lag_ti, kk, :]
    for hi_idx, hname in enumerate(ctx["h_num_cols"]):
        add("D6_HeatCommunity", f"d6_{hname}", h_vals[:, hi_idx])
    add("D6_HeatCommunity", "d6_comm_gb_5d", ctx["comm_gb_5d"][lag_ti, jj])
    add("D6_HeatCommunity", "d6_comm_gb_20d", ctx["comm_gb_20d"][lag_ti, jj])
    add("D6_HeatCommunity", "d6_comm_xq_5d", ctx["comm_xq_5d"][lag_ti, jj])
    add("D6_HeatCommunity", "d6_comm_xq_20d", ctx["comm_xq_20d"][lag_ti, jj])

    add("D7_YouziInstMargin", "d7_yz_cnt_10d", ctx["yz_cnt_10d"][lag_ti, jj])
    add("D7_YouziInstMargin", "d7_yz_cap_10d", ctx["yz_cap_10d"][lag_ti, jj])
    add("D7_YouziInstMargin", "d7_yz_org_10d", ctx["yz_org_10d"][lag_ti, jj])
    add("D7_YouziInstMargin", "d7_yz_all_5d", ctx["yz_all_5d"][lag_ti, jj])
    add("D7_YouziInstMargin", "d7_lhb_lh_5d", ctx["lhb_lh_5d"][lag_ti, jj])
    add("D7_YouziInstMargin", "d7_th_yz_cap_1d", ctx["th_yz_cap"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_yz_cap_3d", ctx["th_yz_cap_3d"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_yz_org_1d", ctx["th_yz_org"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_yz_org_3d", ctx["th_yz_org_3d"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_yz_icons_3d", ctx["th_yz_icons_3d"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_lhasa_3d", ctx["th_lhasa_3d"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_inst_vs_lhasa", ctx["th_yz_org_3d"][lag_ti, kk] - ctx["th_lhasa_3d"][lag_ti, kk] * 1000.0)
    mg_zb, mg_e = ctx["margin_rzyezb"][buy_ti, jj], ctx["margin_rzye"][buy_ti, jj] / 1e8
    add("D7_YouziInstMargin", "d7_has_margin", np.isfinite(mg_e) & (mg_e > 0))
    add("D7_YouziInstMargin", "d7_rzyezb", mg_zb)
    add("D7_YouziInstMargin", "d7_rzye_yi", mg_e)
    add("D7_YouziInstMargin", "d7_rzjme_5d_wan", ctx["margin_rzjme5"][buy_ti, jj] / 1e4)
    add("D7_YouziInstMargin", "d7_rz_chg_5d", ctx["margin_chg5"][buy_ti, jj])
    add("D7_YouziInstMargin", "d7_rz_chg_20d", ctx["margin_chg20"][buy_ti, jj])

    csi300, csi1000, bj_idx = d["csi300_c"], d["csi1000_c"], d["bj_ew_idx"]
    ti_m5, ti_m20 = np.maximum(0, sig_ti - 5), np.maximum(0, sig_ti - 20)
    add("D8_MarketRegime", "d8_csi300_r1", csi300[sig_ti] / np.maximum(csi300[pre_ti], 1e-6) - 1.0)
    add("D8_MarketRegime", "d8_csi300_r5", csi_r5)
    add("D8_MarketRegime", "d8_csi300_r20", csi300[sig_ti] / np.maximum(csi300[ti_m20], 1e-6) - 1.0)
    add("D8_MarketRegime", "d8_csi300_pos", csi_r5 > 0.0)
    add("D8_MarketRegime", "d8_csi1000_r5", csi1000[sig_ti] / np.maximum(csi1000[ti_m5], 1e-6) - 1.0)
    add("D8_MarketRegime", "d8_csi1000_r20", csi1000[sig_ti] / np.maximum(csi1000[ti_m20], 1e-6) - 1.0)
    bj_r5 = d["bj_ew_r5"][sig_ti]
    add("D8_MarketRegime", "d8_bj_ew_r1", d["bj_ew_ret"][sig_ti])
    add("D8_MarketRegime", "d8_bj_ew_r5", bj_r5)
    add("D8_MarketRegime", "d8_bj_ew_r20", bj_idx[sig_ti] / np.maximum(bj_idx[ti_m20], 1e-6) - 1.0)
    add("D8_MarketRegime", "d8_bj_r5_pos", bj_r5 > 0.0)
    add("D8_MarketRegime", "d8_mkt_ew_r1", d["mkt_ew_ret"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_ew_r5", pd.Series(np.cumprod(1.0 + np.nan_to_num(d["mkt_ew_ret"]))).pct_change(5).fillna(0.0).to_numpy()[sig_ti])
    add("D8_MarketRegime", "d8_mkt_zt_tot", d["mkt_zt_tot"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_zt_20_30", ctx["zt_20_30_tot"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_dt_tot", d["mkt_dt_tot"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_zt_dt_ratio", d["mkt_zt_tot"][sig_ti] / np.maximum(d["mkt_dt_tot"][sig_ti], 1.0))
    mkt_amt_ma5 = pd.Series(d["mkt_amt"]).rolling(5, min_periods=1).mean().to_numpy()[sig_ti]
    mkt_amt_ma20 = pd.Series(d["mkt_amt"]).rolling(20, min_periods=1).mean().to_numpy()[sig_ti]
    add("D8_MarketRegime", "d8_mkt_amt_yi", d["mkt_amt"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_amt_5v20", mkt_amt_ma5 / np.maximum(mkt_amt_ma20, 1.0))

    # --- D9 & Extra 42 Base Factors ---
    add("D9_Interactions", "d9_persist_x_lag5", f["d1_th_hot_streak"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_hr10_x_lag5", f["d2_drag_hr10_pressure"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_wave2_x_lag10", f["d2_drag_wave2"] * (-f["d3_lag_vs_drag10"]))
    add("D9_Interactions", "d9_persist_x_ignite", f["d1_th_hot_streak"] * f["d3_vol_ma20_ratio"] * np.maximum(r1_s, 0.0))
    add("D9_Interactions", "d9_newir10_x_smallmv", f["d5_ir_in_10d"] / np.maximum(fmv, 5.0))
    add("D9_Interactions", "d9_newir20_x_hot_x_lag", f["d5_ir_in_20d"] * f["d1_th_rk_r5"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_kpl5_x_lowpos_x_small", f["d5_kpl_add_5d"] * (1.0 - f["d3_pos60"]) * f["d4_mv_lt_60"])
    add("D9_Interactions", "d9_drag3b_x_lowpos_x_vol", f["d2_drag_streak_ge3"] * (1.0 - f["d3_pos60"]) * f["d3_vol_prev_ratio"])
    add("D9_Interactions", "d9_bjpeer_x_lag5", f["d1_th_bj_peer_up"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_c20peer_x_lag5", f["d1_th_c20_peer_zt"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_instheat_x_lag5", f["d6_inst_lead_minus_retail_lag"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_th_yz_x_smallmv", f["d7_th_yz_cap_3d"] / np.maximum(fmv, 5.0))
    add("D9_Interactions", "d9_wash_x_volsurge", (f["d3_pos20"] < 0.45) * f["d3_vol_ma20_ratio"])
    add("D9_Interactions", "d9_low120_x_ma20cross", (f["d3_pos120"] <= 0.50) * f["d3_cross_ma20"])
    add("D9_Interactions", "d9_th_rk5_x_zt3d", f["d1_th_rk_r5"] * f["d1_th_zt_3d"])
    add("D9_Interactions", "d9_yizi_x_lag5", f["d2_drag_yizi"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_break_x_lag5", f["d2_drag_break"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_mainop20_x_hot_x_lag", f["d5_mainop_ge20"] * f["d1_th_rk_r5"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_ret_per_turn_x_clv", (r1_s / np.maximum(trn, 0.5)) * f["d3_clv"])
    add("D9_Interactions", "d9_turnsweet_x_hot", f["d4_turn_sweet"] * f["d1_th_rk_r5"])
    add("D9_Interactions", "d9_small25_x_stag8", (fmv <= 25.0) * (r5_p <= 0.08) * f["d1_th_rk_r5"])
    add("D9_Interactions", "d9_heatsurge_x_stag", f["d6_surge_ratio_5d_vs_60d"] * (-r5_p))

    th20_c, th10_c, thzb_c = d["th_20cm_zt_cnt"][sig_ti, kk].astype(np.float32), d["th_10cm_zt_cnt"][sig_ti, kk].astype(np.float32), d["th_zb_cnt"][sig_ti, kk].astype(np.float32)
    add("D1_ThemePersistence", "d1_th_20cm_zt_cnt", th20_c)
    add("D1_ThemePersistence", "d1_th_10cm_zt_cnt", th10_c)
    add("D1_ThemePersistence", "d1_th_20cm_share", th20_c / np.maximum(1.0, f["d1_th_zt_cnt"]))
    add("D1_ThemePersistence", "d1_th_zb_cnt", thzb_c)
    add("D1_ThemePersistence", "d1_th_zb_rate", thzb_c / np.maximum(1.0, f["d1_th_zt_cnt"] + thzb_c))
    add("D1_ThemePersistence", "d1_th_r1_accel", f["d1_th_ew_r1"] - f["d1_th_ew_r3"] / 3.0)
    add("D1_ThemePersistence", "d1_th_c20_10_resonate", (th20_c >= 1.0) & (th10_c >= 2.0))

    o_raw, h_raw, l_raw, c_raw = d["open_raw"][sig_ti, jj], d["high_raw"][sig_ti, jj], d["low_raw"][sig_ti, jj], d["close_raw"][sig_ti, jj]
    rng_raw = np.maximum(h_raw - l_raw, 1e-6)
    typ_adj = (d["adj_high"][sig_ti, jj] + d["adj_low"][sig_ti, jj] + ac_s) / 3.0
    add("D3_StagnationTech", "d3_vp_slope_3d", r3_s / np.maximum(f["d3_amp_5d"], 0.02))
    add("D3_StagnationTech", "d3_body_ratio", (c_raw - o_raw) / rng_raw)
    add("D3_StagnationTech", "d3_open_to_close", np.where(o_raw > 0, c_raw / o_raw - 1.0, 0.0))
    add("D3_StagnationTech", "d3_lower_shadow", (np.minimum(o_raw, c_raw) - l_raw) / rng_raw)
    add("D3_StagnationTech", "d3_break_20d_high", ac_s >= ctx["prev_hi20"][sig_ti, jj] * 0.99)
    add("D3_StagnationTech", "d3_break_60d_high", ac_s >= ctx["prev_hi60"][sig_ti, jj] * 0.99)
    add("D3_StagnationTech", "d3_tight_base_5d", ctx["amp_5d"][pre_ti, jj] <= 0.045)
    add("D3_StagnationTech", "d3_vol_ratio_3v20", ctx["vol_3v20"][sig_ti, jj])
    add("D3_StagnationTech", "d3_close_vs_vwap_proxy", np.where(typ_adj > 0, ac_s / typ_adj - 1.0, 0.0))
    add("D3_StagnationTech", "d3_prev_pos60", d["pos60"][pre_ti, jj])

    add("D4_SizeLiquidityVal", "d4_subnew_1y", (dl_arr >= 20.0) & (dl_arr <= 250.0))
    add("D4_SizeLiquidityVal", "d4_subnew_2y", (dl_arr >= 20.0) & (dl_arr <= 500.0))
    add("D4_SizeLiquidityVal", "d4_no_overhead_60", f["d3_dd60"] > -0.10)
    add("D4_SizeLiquidityVal", "d4_deep_drawdown_120", f["d3_dd120"] < -0.35)
    add("D4_SizeLiquidityVal", "d4_chip_vacuum", (1.0 - f["d3_prev_pos60"]) / np.maximum(f["d4_turn_ma20_pct"], 0.5))
    add("D4_SizeLiquidityVal", "d4_price_lt_20", c_raw < 20.0)

    add("D5_NewAddPurity", "d5_ir_accel_7v60", (days_since_ir <= 7.0) & (ir_cnt_all <= 2.0))
    add("D5_NewAddPurity", "d5_kpl_ir_resonate", (days_since_kpl <= 20.0) & (days_since_ir <= 20.0))
    add("D5_NewAddPurity", "d5_newadd_hot_resonate", f["d5_any_newadd_20d"] * f["d1_th_rk_r1"])

    add("D7_YouziInstMargin", "d7_th_yz_net_ratio", (f["d7_th_yz_cap_3d"] + f["d7_th_yz_org_3d"]) / np.maximum(f["d7_th_lhasa_3d"] * 1000.0 + 1000.0, 1000.0))
    add("D7_YouziInstMargin", "d7_th_yz_sweep_cnt", ctx["th_yz_cnt_3d"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_stock_yz_prev10", f["d7_yz_cnt_10d"] > 0.5)
    add("D7_YouziInstMargin", "d7_th_org_gt_cap", (f["d7_th_yz_org_3d"] > f["d7_th_yz_cap_3d"]) & (f["d7_th_yz_org_3d"] > 5000.0))

    chx_s, c1k_s = pd.Series(d["chinext_c"]), pd.Series(csi1000)
    chx_r5 = chx_s.pct_change(5).fillna(0.0).to_numpy(dtype=np.float32)
    chx_ma20 = chx_s.rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    chx_vs_ma20 = np.where(chx_ma20 > 0, d["chinext_c"] / chx_ma20 - 1.0, 0.0).astype(np.float32)
    c1k_ma20 = c1k_s.rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    c1k_vs_ma20 = np.where(c1k_ma20 > 0, csi1000 / c1k_ma20 - 1.0, 0.0).astype(np.float32)
    add("D8_MarketRegime", "d8_yest_zt20_open_prem", d["yest_zt20_open_prem"][sig_ti])
    add("D8_MarketRegime", "d8_yest_zt20_close_prem", d["yest_zt20_close_prem"][sig_ti])
    add("D8_MarketRegime", "d8_yest_zt20_wr", d["yest_zt20_wr"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_zb_rate", d["mkt_zb_rate"][sig_ti])
    add("D8_MarketRegime", "d8_chinext_r5", chx_r5[sig_ti])
    add("D8_MarketRegime", "d8_chinext_vs_ma20", chx_vs_ma20[sig_ti])
    add("D8_MarketRegime", "d8_csi1000_vs_ma20", c1k_vs_ma20[sig_ti])

    add("D9_Interactions", "d9_20cm_prem_x_th_hot", f["d8_yest_zt20_close_prem"] * f["d1_th_rk_r1"])
    add("D9_Interactions", "d9_chip_break_x_smallmv", f["d3_break_20d_high"] * (20.0 / np.maximum(fmv, 5.0)))
    add("D9_Interactions", "d9_ignite_body_x_vol", f["d3_open_to_close"] * f["d3_vol_ma20_ratio"] * f["d3_clv"])
    add("D9_Interactions", "d9_echelon20_x_stag", f["d1_th_20cm_zt_cnt"] * (-f["d3_r10_prev"]))
    add("D9_Interactions", "d9_subnew_x_hot", f["d4_subnew_2y"] * f["d1_th_ew_r1"])
    add("D9_Interactions", "d9_tight_base_x_ignite", (1.0 / np.maximum(ctx["amp_5d"][pre_ti, jj], 0.02)) * np.maximum(r1_s, 0.0))

    out_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(f)], axis=1)
    print(f"[Base Enrich Done] {n} rows x {sum(len(v) for v in dims.values())} factors in {time.time() - t0:.1f}s.", flush=True)
    return out_df, dims







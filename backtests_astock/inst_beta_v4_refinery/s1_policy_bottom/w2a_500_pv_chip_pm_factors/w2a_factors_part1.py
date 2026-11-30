#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w2a_factors_part1.py
Ultra-low-RSS (<1.3 GB in BOTH slice & cache_selected modes) strictly PIT factor engine for Domains 1-4 (314 factors):
  - Domain 1 (88): Prev-Round True Leader Wrongful Drawdown & T0 Reversal
  - Domain 2 (76): Top-50 PM Consensus (prev_year_top50_pit) & Semiannual/YoY Mutual Fund Chip
  - Domain 3 (64): 20cm Elasticity, Cap Tiers, Sub-New Age & Chip Peak / Overhead Supply
  - Domain 4 (86): T0 Tape Microstructure & ZT Micro-Tape Genes (SQLite ?mode=ro)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2a_common import (
    DATA_DIR,
    PATCH_DIR,
    TMP_SLICE_DIR,
    V3_PM_DIR,
    W1_DIR,
    W2A_DIR,
    W2B_RAW,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    rolling_sum,
    sel_rows,
    within_sw_rank_pct,
)


def _compute_sw_l2(ctx: dict, out_idx: np.ndarray | None) -> tuple[np.ndarray, int, list[str]]:
    dates_ev, cutoff, T_ev, N = ctx["dates_ev"], ctx["cutoff"], ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw = sw[sw["start_date"] <= cutoff].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["sw2_eff"] = sw["sw2"].fillna("未知").replace("", "未知")
    sw = sw.sort_values(["c6", "start_date"]).reset_index(drop=True)
    l2n = sorted(set(sw["sw2_eff"].dropna()) | {"未知"})
    m2 = {k: i for i, k in enumerate(l2n)}
    unk2 = m2["未知"]
    sw2 = np.full((T_ev, N), unk2, dtype=np.int16)
    for c6, g in sw.groupby("c6", sort=False):
        j = c6_j.get(c6)
        if j is None:
            continue
        for r in g.itertuples(index=False):
            pos = int(np.searchsorted(dates_ev, str(r.start_date)[:10], side="left"))
            if pos < T_ev:
                sw2[pos:, j] = m2.get(r.sw2_eff, unk2)
    del sw
    out = sel_rows(sw2, out_idx).copy()
    del sw2
    gc.collect()
    return out, unk2, l2n


def _compute_core_light(ctx: dict, out_idx: np.ndarray | None) -> dict:
    """Compute ONLY (ht_out, trad_out, is_zt_out) -> tiny memory footprint (< 50 MB even in full mode)."""
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    M = len(out_idx) if out_idx is not None else T_ev
    dates_all, tickers, bt, ck = ctx["dates_all"], ctx["tickers"], ctx["bt"], ctx["col_keep"]

    ht_out = np.zeros((M, N), dtype=bool)
    trad_out = np.zeros((M, N), dtype=bool)
    is_zt_out = np.zeros((M, N), dtype=bool)

    i20 = int(np.searchsorted(dates_all, "2020-08-24"))
    ist = int(np.searchsorted(dates_all, "2026-07-06"))
    ibse = int(np.searchsorted(dates_all, "2021-11-15"))

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    cl_mm = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    qf_mm = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")

    for c0 in range(0, N, 1000):
        c1 = min(N, c0 + 1000)
        cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_c = np.where(ht_c, ac_mm[:T_all, cols], np.nan)
        ac_ff_c = pd.DataFrame(ac_c).ffill().to_numpy(np.float32)
        prev_ac_c = lag_mat(ac_ff_c, 1)

        tks_c, bt_c = tickers[c0:c1], bt[c0:c1]
        lim = np.full((T_all, c1 - c0), 0.10, dtype=np.float32)
        lim[:, np.array([t.startswith(("688", "689")) for t in tks_c])] = 0.20
        if i20 < T_all:
            lim[i20:, np.array([t.startswith(("300", "301")) for t in tks_c])] = 0.20
        lim[:, bt_c == 2] = 0.30
        st_c = st_mm[:T_all, cols]
        if ist > 0:
            es = min(ist, T_all)
            lim[:es] = np.where((bt_c[None, :] == 0) & st_c[:es], 0.05, lim[:es])

        cl_c = cl_mm[:T_all, cols]
        zt_px = np.round(prev_ac_c * qf_mm[:T_all, cols] * (1.0 + lim), 2)
        bse_ok = np.ones((T_all, c1 - c0), dtype=bool)
        if ibse > 0:
            bse_ok[:min(ibse, T_all), bt_c == 2] = False
        trad_c = ht_c & (~st_c) & (dl_mm[:T_all, cols] >= 60) & bse_ok & (cl_c >= 1.2)
        izt_c = ht_c & np.isfinite(zt_px) & (cl_c >= zt_px - 0.01)

        ht_out[:, c0:c1] = sel_rows(ht_c[i16:], out_idx)
        trad_out[:, c0:c1] = sel_rows(trad_c[i16:], out_idx)
        is_zt_out[:, c0:c1] = sel_rows(izt_c[i16:], out_idx)
        del ht_c, ac_c, ac_ff_c, prev_ac_c, lim, st_c, cl_c, zt_px, bse_ok, trad_c, izt_c

    del ht_mm, cl_mm, qf_mm, ac_mm, st_mm, dl_mm
    gc.collect()
    return {"ht_e": ht_out, "trad_e": trad_out, "is_zt_e": is_zt_out}


def _build_domain1(ctx: dict, collector: FactorCollector, core: dict, sw2_e: np.ndarray, unk2: int, out_idx: np.ndarray | None) -> dict:
    """Domain 1: PrevLeader_Wronged (88 factors) via sub-passes (< 800 MB peak even in full mode)."""
    print("[Part1] Building Domain 1 (PrevLeader_Wronged, 88 factors)...", flush=True)
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    M = len(out_idx) if out_idx is not None else T_ev
    ck = ctx["col_keep"]
    ht_e, trad_e = core["ht_e"], core["trad_e"]

    pb = pd.read_parquet(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet", columns=["date", "csi300_close"])
    pb = pb[pb["date"] <= ctx["cutoff"]].copy()
    c300_e = pd.DataFrame({"date": ctx["dates_ev"]}).merge(pb, on="date", how="left")["csi300_close"].to_numpy(np.float64)
    c300_s = pd.Series(c300_e)
    c300_180_20 = sel_rows((c300_s.shift(20) / c300_s.shift(180) - 1.0).to_numpy(np.float32), out_idx)[:, None]
    c300_250_20 = sel_rows((c300_s.shift(20) / c300_s.shift(250) - 1.0).to_numpy(np.float32), out_idx)[:, None]
    del pb, c300_e, c300_s

    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ao_mm = np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    turn_mm = np.load(W2B_RAW / "turn.npy", mmap_mode="r")
    r1_mm = np.load(W2B_RAW / "ret_1d.npy", mmap_mode="r")

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    # Sub-pass 1A: Returns + Max Prior Runups + Lagged Liquidity (10 keys)
    keys_1a = ["ret_60", "ret_120", "ret_180", "ret_250", "mr20_250", "mr40_250", "mr60_250", "mr40_180", "mr20_120", "amt20_lag40"]
    buf_1a = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_1a}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        amt_tr = np.where(ht_c & (amt_mm[:T_all, cols] > 0), amt_mm[:T_all, cols], np.nan).astype(np.float32)
        ac_e = ac_ff[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            for w in (60, 120, 180, 250):
                p = lag_mat(ac_ff, w)[i16:]
                buf_1a[f"ret_{w}"][:, c0:c1] = sel_rows(np.where(p > 0, ac_e / p - 1.0, np.nan).astype(np.float32), out_idx)
            r20_c = np.where(lag_mat(ac_ff, 20) > 0, ac_ff / np.maximum(lag_mat(ac_ff, 20), 1e-6) - 1.0, np.nan).astype(np.float32)
            r40_c = np.where(lag_mat(ac_ff, 40) > 0, ac_ff / np.maximum(lag_mat(ac_ff, 40), 1e-6) - 1.0, np.nan).astype(np.float32)
            r60_c = np.where(lag_mat(ac_ff, 60) > 0, ac_ff / np.maximum(lag_mat(ac_ff, 60), 1e-6) - 1.0, np.nan).astype(np.float32)
        buf_1a["mr20_250"][:, c0:c1] = sel_rows(pd.DataFrame(r20_c).rolling(235, min_periods=40).max().shift(15).to_numpy(np.float32)[i16:], out_idx)
        buf_1a["mr40_250"][:, c0:c1] = sel_rows(pd.DataFrame(r40_c).rolling(235, min_periods=40).max().shift(15).to_numpy(np.float32)[i16:], out_idx)
        buf_1a["mr60_250"][:, c0:c1] = sel_rows(pd.DataFrame(r60_c).rolling(235, min_periods=40).max().shift(15).to_numpy(np.float32)[i16:], out_idx)
        buf_1a["mr40_180"][:, c0:c1] = sel_rows(pd.DataFrame(r40_c).rolling(165, min_periods=30).max().shift(15).to_numpy(np.float32)[i16:], out_idx)
        buf_1a["mr20_120"][:, c0:c1] = sel_rows(pd.DataFrame(r20_c).rolling(105, min_periods=20).max().shift(15).to_numpy(np.float32)[i16:], out_idx)
        buf_1a["amt20_lag40"][:, c0:c1] = sel_rows(pd.DataFrame(amt_tr).rolling(20, min_periods=10).mean().shift(40).to_numpy(np.float32)[i16:], out_idx)
        del ht_c, ac_ff, amt_tr, ac_e, r20_c, r40_c, r60_c

    for w in (60, 120, 180, 250):
        rw = buf_1a.pop(f"ret_{w}")
        collector.add(f"d1_ret_{w}d", "D1_PrevLeader_Wronged", _m(rw))
        collector.add(f"d1_rk_ret_{w}d", "D1_PrevLeader_Wronged", _m(cs_rank_pct(rw, trad_e)))
        del rw
    rk_mr40_250 = cs_rank_pct(buf_1a["mr40_250"], trad_e)
    rk_mr60_250 = cs_rank_pct(buf_1a["mr60_250"], trad_e)
    for k, nm in [("mr20_250", "max_ret20_past250"), ("mr40_250", "max_ret40_past250"), ("mr60_250", "max_ret60_past250"),
                  ("mr40_180", "max_ret40_past180"), ("mr20_120", "max_ret20_past120")]:
        mat = buf_1a.pop(k)
        rk = rk_mr40_250 if k == "mr40_250" else (rk_mr60_250 if k == "mr60_250" else cs_rank_pct(mat, trad_e))
        collector.add(f"d1_{nm}", "D1_PrevLeader_Wronged", _m(mat))
        collector.add(f"d1_rk_{nm}", "D1_PrevLeader_Wronged", _m(rk))
        del mat
    amt20_lag40_rk = cs_rank_pct(buf_1a.pop("amt20_lag40"), trad_e)
    collector.add("d1_prior_amt20_rk_lag40", "D1_PrevLeader_Wronged", _m(amt20_lag40_rk))
    del buf_1a; gc.collect()

    # Sub-pass 1B: Drawdowns dd_* (9 keys) -> emit dd_* + rk_dd_map
    dd_wins = (5, 10, 15, 20, 30, 40, 60, 120, 250)
    buf_1b = {d: np.full((M, N), np.nan, dtype=np.float32) for d in dd_wins}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        ac_e = ac_ff[i16:]
        df_ac = pd.DataFrame(ac_ff)
        with np.errstate(divide="ignore", invalid="ignore"):
            for d in dd_wins:
                hi_w = df_ac.rolling(d, min_periods=max(3, d // 2)).max().to_numpy(np.float32)[i16:]
                buf_1b[d][:, c0:c1] = sel_rows(np.where(hi_w > 0, -(ac_e / hi_w - 1.0), np.nan).astype(np.float32), out_idx)
        del ht_c, ac_ff, ac_e, df_ac

    rk_dd_map = {}
    for d in dd_wins:
        mat = buf_1b[d] if d in (60, 120) else buf_1b.pop(d)
        collector.add(f"d1_dd_hi_{d}d", "D1_PrevLeader_Wronged", _m(mat))
        if d in (10, 15, 20, 30, 40, 60, 120):
            rk_dd_map[d] = cs_rank_pct(mat, trad_e)
    dd60_raw = buf_1b.pop(60)
    dd120_raw = buf_1b.pop(120)
    del buf_1b; gc.collect()

    for d in (20, 40, 60, 120):
        collector.add(f"d1_ix_mr40_x_dd{d}", "D1_PrevLeader_Wronged", _m(rk_mr40_250 * rk_dd_map[d]))
    collector.add("d1_ix_liq40_x_mr40_x_dd60", "D1_PrevLeader_Wronged", _m(amt20_lag40_rk * rk_mr40_250 * rk_dd_map[60]))
    sweet_bell = np.exp(-0.5 * ((dd120_raw - 0.30) / 0.14) ** 2).astype(np.float32)
    collector.add("d1_ix_mr60_x_sweet_dd120_bell", "D1_PrevLeader_Wronged", _m(rk_mr60_250 * sweet_bell))
    del amt20_lag40_rk; gc.collect()

    # Sub-pass 1C: Skip-month momentum (6 keys) -> emit skip + ex + skip*dd interactions
    skip_pairs = [(250, 20), (180, 20), (120, 20), (250, 40), (180, 40), (120, 40)]
    buf_1c = {p: np.full((M, N), np.nan, dtype=np.float32) for p in skip_pairs}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            for w, sk in skip_pairs:
                cs, cw = lag_mat(ac_ff, sk)[i16:], lag_mat(ac_ff, w)[i16:]
                buf_1c[(w, sk)][:, c0:c1] = sel_rows(np.where((cw > 0) & (cs > 0), cs / cw - 1.0, np.nan).astype(np.float32), out_idx)
        del ht_c, ac_ff

    rk_skip180_20 = None
    for w, sk in skip_pairs:
        sr = buf_1c.pop((w, sk))
        rks = cs_rank_pct(sr, trad_e)
        collector.add(f"d1_skip_ret_{w}_{sk}", "D1_PrevLeader_Wronged", _m(sr))
        collector.add(f"d1_rk_skip_ret_{w}_{sk}", "D1_PrevLeader_Wronged", _m(rks))
        if (w, sk) == (250, 20):
            collector.add("d1_ex_c300_250_20", "D1_PrevLeader_Wronged", _m(sr - c300_250_20))
            ex_sw2_250_20 = within_sw_rank_pct(sr, sw2_e, trad_e, unk2, 4)
            collector.add("d1_ex_sw2_250_20", "D1_PrevLeader_Wronged", _m(ex_sw2_250_20)); del ex_sw2_250_20
            for d in (20, 30, 40, 60):
                collector.add(f"d1_ix_skip250_20_x_dd{d}", "D1_PrevLeader_Wronged", _m(rks * rk_dd_map[d]))
        elif (w, sk) == (180, 20):
            collector.add("d1_ex_c300_180_20", "D1_PrevLeader_Wronged", _m(sr - c300_180_20))
            ex_sw2_180_20 = within_sw_rank_pct(sr, sw2_e, trad_e, unk2, 4)
            collector.add("d1_ex_sw2_180_20", "D1_PrevLeader_Wronged", _m(ex_sw2_180_20))
            collector.add("d1_ix_exsw2_180_x_dd40", "D1_PrevLeader_Wronged", _m(ex_sw2_180_20 * rk_dd_map[40]))
            del ex_sw2_180_20
            for d in (20, 30, 40):
                collector.add(f"d1_ix_skip180_20_x_dd{d}", "D1_PrevLeader_Wronged", _m(rks * rk_dd_map[d]))
            rk_skip180_20 = rks
        elif (w, sk) == (120, 20):
            for d in (10, 20):
                collector.add(f"d1_ix_skip120_20_x_dd{d}", "D1_PrevLeader_Wronged", _m(rks * rk_dd_map[d]))
        elif (w, sk) == (120, 40):
            collector.add("d1_ix_skip120_40_x_dd15", "D1_PrevLeader_Wronged", _m(rks * rk_dd_map[15]))
        del sr
        if (w, sk) != (180, 20):
            del rks

    for drop_d in (10, 15, 30):
        del rk_dd_map[drop_d]
    del buf_1c, c300_180_20, c300_250_20; gc.collect()

    # Sub-pass 1D: Oversold Returns, MA bias & RSI14 (10 keys)
    ov_wins = (5, 10, 15, 20, 30, 40)
    keys_1d = [f"ov_{d}" for d in ov_wins] + ["ma20", "ma60", "ma120", "rsi14"]
    buf_1d = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_1d}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        r1_c = r1_mm[:T_all, cols]
        ac_e = ac_ff[i16:]
        df_ac = pd.DataFrame(ac_ff)
        with np.errstate(divide="ignore", invalid="ignore"):
            for d in ov_wins:
                p = lag_mat(ac_ff, d)[i16:]
                buf_1d[f"ov_{d}"][:, c0:c1] = sel_rows(np.where(p > 0, -(ac_e / p - 1.0), np.nan).astype(np.float32), out_idx)
            for m in (20, 60, 120):
                ma_m = df_ac.rolling(m, min_periods=max(10, m // 2)).mean().to_numpy(np.float32)[i16:]
                buf_1d[f"ma{m}"][:, c0:c1] = sel_rows(np.where(ma_m > 0, -(ac_e / ma_m - 1.0), np.nan).astype(np.float32), out_idx)
            up_d = np.where(np.isfinite(r1_c), np.maximum(r1_c, 0.0), 0.0).astype(np.float32)
            dn_d = np.where(np.isfinite(r1_c), np.maximum(-r1_c, 0.0), 0.0).astype(np.float32)
            au14 = pd.DataFrame(up_d).rolling(14, min_periods=7).mean().to_numpy(np.float32)[i16:]
            ad14 = pd.DataFrame(dn_d).rolling(14, min_periods=7).mean().to_numpy(np.float32)[i16:]
            buf_1d["rsi14"][:, c0:c1] = sel_rows((100.0 - 100.0 * au14 / np.maximum(au14 + ad14, 1e-6)).astype(np.float32), out_idx)
        del ht_c, ac_ff, r1_c, ac_e, df_ac

    for d in ov_wins:
        collector.add(f"d1_oversold_ret_{d}d", "D1_PrevLeader_Wronged", _m(buf_1d.pop(f"ov_{d}")))
    for m in (20, 60, 120):
        collector.add(f"d1_neg_bias_ma{m}", "D1_PrevLeader_Wronged", _m(buf_1d.pop(f"ma{m}")))
    rsi14 = buf_1d.pop("rsi14")
    collector.add("d1_oversold_rsi14", "D1_PrevLeader_Wronged", _m(rsi14))
    collector.add("d1_ix_mr40_x_rsi14_ov", "D1_PrevLeader_Wronged", _m(rk_mr40_250 * cs_rank_pct(rsi14, trad_e)))
    del rsi14, buf_1d; gc.collect()

    # Sub-pass 1E: Dry-Ups, T0 Reversal & Remaining Interactions (12 keys)
    keys_1e = [
        "dry_5_60", "dry_10_60", "dry_pre10_50", "dry_turn", "dry_dn15", "dry_5_20",
        "t0_engulf", "t0_vol_rev", "t0_rma5", "t0_rma10", "t0_rev_pre5", "amt_spk20",
    ]
    buf_1e = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_1e}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        ao_c, r1_c, amt_c = ao_mm[:T_all, cols], r1_mm[:T_all, cols], amt_mm[:T_all, cols]
        amt_tr = np.where(ht_c & (amt_c > 0), amt_c, np.nan).astype(np.float32)
        turn_tr = np.where(ht_c & np.isfinite(turn_mm[:T_all, cols]), turn_mm[:T_all, cols], np.nan).astype(np.float32)
        ac_e = ac_ff[i16:]
        df_ac, df_amt = pd.DataFrame(ac_ff), pd.DataFrame(amt_tr)
        with np.errstate(divide="ignore", invalid="ignore"):
            a5p = df_amt.rolling(5, min_periods=3).mean().shift(1).to_numpy(np.float32)[i16:]
            a10p = df_amt.rolling(10, min_periods=5).mean().shift(1).to_numpy(np.float32)[i16:]
            a20p = df_amt.rolling(20, min_periods=10).mean().shift(1).to_numpy(np.float32)[i16:]
            a60m = df_amt.rolling(60, min_periods=20).median().shift(1).to_numpy(np.float32)[i16:]
            a50l = df_amt.rolling(50, min_periods=20).mean().shift(11).to_numpy(np.float32)[i16:]
            t5p = pd.DataFrame(turn_tr).rolling(5, min_periods=3).mean().shift(1).to_numpy(np.float32)[i16:]
            t60p = pd.DataFrame(turn_tr).rolling(60, min_periods=20).mean().shift(1).to_numpy(np.float32)[i16:]
            dna = np.where(np.isfinite(r1_c) & (r1_c < 0), amt_tr, np.nan).astype(np.float32)
            dna15 = pd.DataFrame(dna).rolling(15, min_periods=2).mean().shift(1).to_numpy(np.float32)[i16:]

            buf_1e["dry_5_60"][:, c0:c1] = sel_rows(-np.log(np.maximum(a5p, 1e4) / np.maximum(a60m, 1e4)), out_idx)
            buf_1e["dry_10_60"][:, c0:c1] = sel_rows(-np.log(np.maximum(a10p, 1e4) / np.maximum(a60m, 1e4)), out_idx)
            buf_1e["dry_pre10_50"][:, c0:c1] = sel_rows(-np.log(np.maximum(a10p, 1e4) / np.maximum(a50l, 1e4)), out_idx)
            buf_1e["dry_turn"][:, c0:c1] = sel_rows(-np.log(np.maximum(t5p, 1e-4) / np.maximum(t60p, 1e-4)), out_idx)
            buf_1e["dry_dn15"][:, c0:c1] = sel_rows(-np.log(np.maximum(dna15, 1e4) / np.maximum(a60m, 1e4)), out_idx)
            buf_1e["dry_5_20"][:, c0:c1] = sel_rows(-np.log(np.maximum(a5p, 1e4) / np.maximum(a20p, 1e4)), out_idx)

            spk = amt_c[i16:] / np.maximum(a20p, 1e4)
            buf_1e["amt_spk20"][:, c0:c1] = sel_rows(spk.astype(np.float32), out_idx)
            r1_ec = r1_c[i16:]
            pbt = np.maximum(lag_mat(ao_c, 1)[i16:], lag_mat(ac_ff, 1)[i16:])
            buf_1e["t0_engulf"][:, c0:c1] = sel_rows(np.where(ac_e > pbt, np.maximum(r1_ec, 0.0) * np.log1p(np.maximum(spk, 0.0)), 0.0).astype(np.float32), out_idx)
            buf_1e["t0_vol_rev"][:, c0:c1] = sel_rows((r1_ec * np.log1p(np.maximum(spk, 0.0))).astype(np.float32), out_idx)
            ma5_all = df_ac.rolling(5, min_periods=3).mean().to_numpy(np.float32)
            ma10_all = df_ac.rolling(10, min_periods=5).mean().to_numpy(np.float32)
            buf_1e["t0_rma5"][:, c0:c1] = sel_rows((((ac_e > ma5_all[i16:]) & (lag_mat(ac_ff, 1)[i16:] < lag_mat(ma5_all, 1)[i16:])).astype(np.float32) * np.log1p(np.maximum(spk, 0.0))).astype(np.float32), out_idx)
            buf_1e["t0_rma10"][:, c0:c1] = sel_rows((((ac_e > ma10_all[i16:]) & (lag_mat(ac_ff, 1)[i16:] < lag_mat(ma10_all, 1)[i16:])).astype(np.float32) * np.log1p(np.maximum(spk, 0.0))).astype(np.float32), out_idx)
            r5p = lag_mat(np.where(lag_mat(ac_ff, 5) > 0, ac_ff / np.maximum(lag_mat(ac_ff, 5), 1e-6) - 1.0, np.nan), 1)[i16:]
            buf_1e["t0_rev_pre5"][:, c0:c1] = sel_rows((r1_ec - np.clip(np.nan_to_num(r5p, nan=0.0), -0.4, 0.4)).astype(np.float32), out_idx)
        del ht_c, ac_ff, ao_c, r1_c, amt_c, amt_tr, turn_tr, ac_e, df_ac, df_amt

    for k, nm in [("dry_5_60", "d1_dry_amt_5_60"), ("dry_10_60", "d1_dry_amt_10_60"), ("dry_pre10_50", "d1_dry_amt_pre10_50"),
                  ("dry_turn", "d1_dry_turn_5_60"), ("dry_dn15", "d1_dry_dn_amt_15_60"), ("dry_5_20", "d1_dry_amt_5_20")]:
        mat = buf_1e["dry_10_60"] if k == "dry_10_60" else buf_1e.pop(k)
        collector.add(nm, "D1_PrevLeader_Wronged", _m(mat))
    for k, nm in [("t0_engulf", "d1_t0_engulf"), ("t0_vol_rev", "d1_t0_vol_reversal"),
                  ("t0_rma5", "d1_t0_reclaim_ma5"), ("t0_rma10", "d1_t0_reclaim_ma10"), ("t0_rev_pre5", "d1_t0_rev_vs_pre5")]:
        mat = buf_1e[k] if k in ("t0_engulf", "t0_vol_rev") else buf_1e.pop(k)
        collector.add(nm, "D1_PrevLeader_Wronged", _m(mat))

    rk_dry = cs_rank_pct(buf_1e.pop("dry_10_60"), trad_e)
    rk_t0rev = cs_rank_pct(buf_1e.pop("t0_vol_rev"), trad_e)
    rk_t0eng = cs_rank_pct(buf_1e.pop("t0_engulf"), trad_e)
    amt_spk20_e = buf_1e.pop("amt_spk20")
    collector.add("d1_ix_mr40_x_dd20_x_dry", "D1_PrevLeader_Wronged", _m(rk_mr40_250 * rk_dd_map[20] * rk_dry))
    collector.add("d1_ix_mr40_x_dd40_x_dry", "D1_PrevLeader_Wronged", _m(rk_mr40_250 * rk_dd_map[40] * rk_dry))
    collector.add("d1_ix_mr40_x_dd40_x_t0rev", "D1_PrevLeader_Wronged", _m(rk_mr40_250 * rk_dd_map[40] * rk_t0rev))
    collector.add("d1_ix_skip180_x_dd20_x_engulf", "D1_PrevLeader_Wronged", _m(rk_skip180_20 * rk_dd_map[20] * rk_t0eng))
    collector.add("d1_ix_mr60_x_sweet_dd120_x_t0rev", "D1_PrevLeader_Wronged", _m(rk_mr60_250 * sweet_bell * rk_t0rev))

    rk_dd60, rk_dd120 = rk_dd_map[60], rk_dd_map[120]
    del rk_dd_map, rk_dry, rk_t0eng, rk_skip180_20, rk_mr60_250, sweet_bell, buf_1e
    del ac_mm, ao_mm, ht_mm, amt_mm, turn_mm, r1_mm
    gc.collect()
    check_mem("Part1_Domain1")
    return {
        "rk_mr40_250": rk_mr40_250, "rk_dd60": rk_dd60, "rk_dd120": rk_dd120,
        "dd60_raw": dd60_raw, "dd120_raw": dd120_raw, "amt_spk20_e": amt_spk20_e, "rk_t0rev": rk_t0rev,
    }


def _build_domain2(ctx: dict, collector: FactorCollector, core: dict, d1c: dict, sw2_e: np.ndarray, unk2: int, l2n: list[str], out_idx: np.ndarray | None) -> dict:
    """Domain 2: Streaming Top50 PM & Mutual Fund Chip (76 factors)."""
    print("[Part1] Building Domain 2 (PM_Top50_And_FundChip, 76 factors)...", flush=True)
    cutoff, dates_all = ctx["cutoff"], ctx["dates_all"]
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    M = len(out_idx) if out_idx is not None else T_ev
    c6_j = ctx["c6_to_j"]
    ht_e, trad_e = core["ht_e"], core["trad_e"]
    fmv_e = load_raw_slice(ctx, "float_mv_yi", eval_only=True, out_idx=out_idx)
    dl_e = load_raw_slice(ctx, "days_listed", eval_only=True, out_idx=out_idx).astype(np.float32)

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    pm = pd.read_parquet(V3_PM_DIR / "top50_pm_quarterly_consensus_2016_2026.parquet")
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["avail"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
    pm = pm[pm["avail"] <= cutoff].copy()
    pm["ai"] = np.searchsorted(dates_all, pm["avail"].to_numpy("<U10"), side="right").astype(np.int32)
    pm["cj"] = pm["stock_code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    pm = pm[(pm["ai"] < T_all) & (pm["cj"] >= 0)].copy()

    q_order = sorted(pm["quarter"].unique())
    q_to_qi = {q: idx for idx, q in enumerate(q_order)}
    pm["qi"] = pm["quarter"].map(q_to_qi).astype(np.int32)
    Q = len(q_order)
    q_hold = np.zeros((Q, N), dtype=np.float32); q_wsum = np.zeros((Q, N), dtype=np.float32)
    q_wavg = np.zeros((Q, N), dtype=np.float32); q_wmax = np.zeros((Q, N), dtype=np.float32)
    q_new = np.zeros((Q, N), dtype=np.float32); q_hvy = np.zeros((Q, N), dtype=np.float32)
    q_nh = np.zeros((Q, N), dtype=np.float32); q_wchg = np.zeros((Q, N), dtype=np.float32)
    q_mv = np.zeros((Q, N), dtype=np.float32)
    q_filed = np.ones(Q, dtype=np.float32) * 50.0
    q_ai = np.full(Q, T_all, dtype=np.int32)

    for r in pm.itertuples(index=False):
        qi, j = int(r.qi), int(r.cj)
        q_hold[qi, j] = float(r.n_top_pm_hold); q_wsum[qi, j] = float(r.sum_nav_weight)
        q_wavg[qi, j] = float(r.avg_nav_weight); q_wmax[qi, j] = float(r.max_nav_weight)
        q_new[qi, j] = float(r.n_top_pm_new_entry); q_hvy[qi, j] = float(r.n_top_pm_heavy_add)
        q_nh[qi, j] = float(r.n_top_pm_new_or_heavy_add); q_wchg[qi, j] = float(r.sum_weight_chg_pp)
        q_mv[qi, j] = float(r.sum_mv_wan) * 1e-4
        q_filed[qi] = max(float(r.n_pool_funds_filed), 1.0)
        q_ai[qi] = min(q_ai[qi], int(r.ai))

    q_hold_p1 = np.vstack([np.zeros((1, N), dtype=np.float32), q_hold[:-1]])
    q_wsum_p1 = np.vstack([np.zeros((1, N), dtype=np.float32), q_wsum[:-1]])
    q_hold_p4 = np.vstack([np.zeros((4, N), dtype=np.float32), q_hold[:-4]]) if Q > 4 else np.zeros((Q, N), dtype=np.float32)
    q_persist4 = pd.DataFrame((q_hold >= 1).astype(np.float32)).rolling(4, min_periods=1).sum().to_numpy(np.float32)
    q_peak4 = pd.DataFrame(q_hold).rolling(4, min_periods=1).max().to_numpy(np.float32)
    valid_q = np.flatnonzero(q_ai < T_all)

    def _bcast_q(qm: np.ndarray) -> np.ndarray:
        mat = np.full((T_ev, N), np.nan, dtype=np.float32)
        for idx_pos, qi in enumerate(valid_q):
            lo = int(q_ai[qi])
            nxt = int(q_ai[valid_q[idx_pos + 1]]) if idx_pos + 1 < len(valid_q) else T_all
            hi = min(nxt, lo + 140)
            if hi <= i16: continue
            mat[max(0, lo - i16):hi - i16] = qm[qi][None, :]
        res = sel_rows(mat, out_idx).copy() if out_idx is not None else mat
        return res

    pm_hold_cnt = _bcast_q(q_hold); pm_sum_w = _bcast_q(q_wsum); pm_nh_cnt = _bcast_q(q_nh)
    pm_trim = _bcast_q(np.maximum(q_peak4 - q_hold, 0.0)); pm_persist = _bcast_q(q_persist4)
    rk_pm_cnt = cs_rank_pct(pm_hold_cnt, trad_e); rk_pm_w = cs_rank_pct(pm_sum_w, trad_e)

    collector.add("d2_pm_hold_cnt", "D2_PM_Top50_And_FundChip", _m(pm_hold_cnt))
    collector.add("d2_pm_hold_cnt_rk", "D2_PM_Top50_And_FundChip", _m(rk_pm_cnt))
    collector.add("d2_pm_sum_weight", "D2_PM_Top50_And_FundChip", _m(pm_sum_w))
    collector.add("d2_pm_sum_weight_rk", "D2_PM_Top50_And_FundChip", _m(rk_pm_w))
    collector.add("d2_pm_nh_cnt", "D2_PM_Top50_And_FundChip", _m(pm_nh_cnt))
    collector.add("d2_pm_trimmed_peak4", "D2_PM_Top50_And_FundChip", _m(pm_trim))
    collector.add("d2_pm_persist_4q", "D2_PM_Top50_And_FundChip", _m(pm_persist))

    for nm, qm in [
        ("pm_hold_cnt_log", np.log1p(q_hold)), ("pm_hold_share", q_hold / q_filed[:, None]),
        ("pm_avg_weight", q_wavg), ("pm_max_weight", q_wmax),
        ("pm_new_cnt", q_new), ("pm_heavy_cnt", q_hvy),
        ("pm_nh_ratio", np.where(q_hold > 0, q_nh / np.maximum(q_hold, 1.0), 0.0)),
        ("pm_wchg_pp", q_wchg), ("pm_cnt_chg_1q", q_hold - q_hold_p1),
        ("pm_cnt_chg_4q", q_hold - q_hold_p4), ("pm_w_chg_1q", q_wsum - q_wsum_p1),
        ("pm_fresh", ((q_hold_p1 <= 2.0) & (q_hold >= 4.0)).astype(np.float32)),
        ("pm_peak4", q_peak4),
    ]:
        mat = _bcast_q(qm)
        collector.add(f"d2_{nm}", "D2_PM_Top50_And_FundChip", _m(mat))
        del mat

    pm_mv = _bcast_q(q_mv)
    collector.add("d2_pm_mv_to_fmv", "D2_PM_Top50_And_FundChip", _m(np.where((fmv_e > 0) & np.isfinite(pm_mv), np.clip(pm_mv / fmv_e, 0.0, 1.0), np.nan)))
    del pm_mv

    pm_wchg_d = _bcast_q(q_wchg)
    max_gid = len(l2n) + 1
    sw2_slots = np.full((M, N), np.nan, dtype=np.float32); sw2_nh = np.full((M, N), np.nan, dtype=np.float32)
    sw2_wchg = np.full((M, N), np.nan, dtype=np.float32); sw2_wsum = np.full((M, N), np.nan, dtype=np.float32)
    stk_vs_sw2 = np.full((M, N), np.nan, dtype=np.float32)
    for t in range(M):
        if not np.isfinite(pm_hold_cnt[t, 0]): continue
        g = sw2_e[t]; ok = (g != unk2) & ht_e[t]
        if not ok.any(): continue
        gi = g[ok].astype(np.int32)
        s_h = np.bincount(gi, weights=pm_hold_cnt[t, ok], minlength=max_gid)
        s_nh = np.bincount(gi, weights=pm_nh_cnt[t, ok], minlength=max_gid)
        s_wc = np.bincount(gi, weights=pm_wchg_d[t, ok], minlength=max_gid)
        s_ws = np.bincount(gi, weights=pm_sum_w[t, ok], minlength=max_gid)
        cnt_g = np.bincount(gi, minlength=max_gid)
        sw2_slots[t] = np.where(g != unk2, s_h[g], np.nan)
        sw2_nh[t] = np.where(g != unk2, s_nh[g], np.nan)
        sw2_wchg[t] = np.where(g != unk2, s_wc[g], np.nan)
        sw2_wsum[t] = np.where(g != unk2, s_ws[g], np.nan)
        mw = np.where(cnt_g > 0, s_ws / np.maximum(cnt_g, 1), np.nan)
        stk_vs_sw2[t] = np.where(g != unk2, pm_sum_w[t] - mw[g], np.nan)

    for nm, mat in [("d2_pm_sw2_slots", sw2_slots), ("d2_pm_sw2_nh", sw2_nh), ("d2_pm_sw2_wchg", sw2_wchg),
                    ("d2_pm_sw2_wsum", sw2_wsum), ("d2_pm_stock_vs_sw2_w", stk_vs_sw2)]:
        collector.add(nm, "D2_PM_Top50_And_FundChip", _m(mat))
    del pm, q_hold, q_wsum, q_wavg, q_wmax, q_new, q_hvy, q_nh, q_wchg, q_mv, q_hold_p1, q_wsum_p1, q_hold_p4, q_persist4, q_peak4, pm_wchg_d
    del sw2_slots, sw2_wchg, sw2_wsum, stk_vs_sw2, fmv_e
    gc.collect()

    quarters = [f"{y}-{md}" for y in range(2014, 2027) for md in ("03-31", "06-30", "09-30", "12-31") if "2014-12-31" <= f"{y}-{md}" <= "2026-09-30"]
    qmap = {q: i for i, q in enumerate(quarters)}
    fh = pd.read_parquet(DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet")
    fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
    fh = fh[fh["pit_avail_date"] <= cutoff].copy()
    fh["_qi"] = fh["report_date"].map(qmap).fillna(-1).astype(np.int32)
    fh = fh[fh["_qi"] >= 0].sort_values(["code", "_qi"]).reset_index(drop=True)
    p2 = fh[["code", "_qi", "fund_cnt", "hold_pct_float"]].copy(); p2["_qi"] += 2
    fh = fh.merge(p2.rename(columns={"fund_cnt": "prev_2q_fc", "hold_pct_float": "prev_2q_hp"}), on=["code", "_qi"], how="left")
    fh["prev_2q_fc"] = fh["prev_2q_fc"].fillna(0.0); fh["prev_2q_hp"] = fh["prev_2q_hp"].fillna(0.0)
    fh["fc_yoy_lchg"] = np.log((fh["fund_cnt"].clip(lower=0) + 5.0) / (fh["prev_yoy_fund_cnt"].clip(lower=0) + 5.0))
    fh["fc_2q_lchg"] = np.log((fh["fund_cnt"].clip(lower=0) + 5.0) / (fh["prev_2q_fc"].clip(lower=0) + 5.0))
    fh["hp_2q_diff"] = fh["hold_pct_float"] - fh["prev_2q_hp"]
    p4_acc = fh[["code", "_qi", "fc_yoy_lchg"]].copy(); p4_acc["_qi"] += 4
    p2_acc = fh[["code", "_qi", "hp_2q_diff"]].copy(); p2_acc["_qi"] += 2
    fh = fh.merge(p4_acc.rename(columns={"fc_yoy_lchg": "_p4"}), on=["code", "_qi"], how="left").merge(p2_acc.rename(columns={"hp_2q_diff": "_p2"}), on=["code", "_qi"], how="left")
    fh["fc_yoy_acc"] = fh["fc_yoy_lchg"] - fh["_p4"]
    fh["hp_2q_acc"] = fh["hp_2q_diff"] - fh["_p2"]
    fh["avg_sz_log"] = np.log1p(np.where(fh["fund_cnt"] > 0, fh["hold_mv"] / np.maximum(fh["fund_cnt"], 1), 0.0) / 1e8)
    stk = np.zeros(len(fh), dtype=np.float32); pc, cur = "", 0
    for i, (c, ok) in enumerate(zip(fh["code"].to_numpy(), ((fh["fund_cnt_yoy"] > 0) & (fh["hold_pct_float_yoy"] > 0)).to_numpy())):
        if c != pc: pc, cur = c, 0
        cur = min(cur + 1, 4) if ok else 0; stk[i] = cur
    fh["consec_yoy_add"] = stk
    fh["ai"] = np.searchsorted(dates_all, fh["pit_avail_date"].to_numpy("<U10"), side="right").astype(np.int32)
    fh["cj"] = fh["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    fh = fh[(fh["ai"] < T_all) & (fh["cj"] >= 0)].sort_values(["cj", "ai", "report_date"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)

    c_arr, a_arr = fh["cj"].to_numpy(np.int32), fh["ai"].to_numpy(np.int32)
    brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts, ends = np.concatenate(([0], brk)), np.concatenate((brk, [len(c_arr)]))
    post_q = dl_e >= 60

    def _fill(col, fill0=True, max_stale=220):
        vals = fh[col].to_numpy(np.float32)
        m = np.full((T_all, N), 0.0 if fill0 else np.nan, dtype=np.float32)
        for s, e in zip(starts, ends):
            j, ais, vs = int(c_arr[s]), a_arr[s:e], vals[s:e]
            for k in range(len(ais)):
                hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, int(ais[k]) + max_stale)
                if np.isfinite(vs[k]): m[int(ais[k]):hi, j] = vs[k]
        sub = sel_rows(m[i16:], out_idx).copy()
        del m
        return np.where(post_q, sub, np.nan).astype(np.float32)

    fc = np.maximum(_fill("fund_cnt"), 0.0)
    hp = np.clip(_fill("hold_pct_float"), 0.0, 100.0)
    collector.add("d2_fund_cnt_log", "D2_PM_Top50_And_FundChip", _m(np.log1p(fc)))
    collector.add("d2_fund_cnt_rk", "D2_PM_Top50_And_FundChip", _m(cs_rank_pct(fc, trad_e)))
    collector.add("d2_fund_hp_flt", "D2_PM_Top50_And_FundChip", _m(hp))
    collector.add("d2_fund_hp_rk", "D2_PM_Top50_And_FundChip", _m(cs_rank_pct(hp, trad_e)))

    fc_yoy_l = _fill("fc_yoy_lchg")
    py_fc = np.maximum(_fill("prev_yoy_fund_cnt"), 0.0)
    lb = np.where(post_q, np.maximum(fc_yoy_l, 0.0) * (0.3 + np.where((py_fc <= 25.0) & (fc >= 15.0), np.clip((fc - py_fc) / 20.0, 0.0, 2.0), 0.0)), np.nan).astype(np.float32)
    collector.add("d2_fund_cnt_yoy_lchg", "D2_PM_Top50_And_FundChip", _m(fc_yoy_l))
    collector.add("d2_fund_lowbase_jump", "D2_PM_Top50_And_FundChip", _m(lb))
    del fc_yoy_l, py_fc, lb

    hp_yoy_d = np.clip(_fill("hold_pct_float_yoy"), -50.0, 50.0)
    hp_2q_d = np.clip(_fill("hp_2q_diff"), -50.0, 50.0)
    collector.add("d2_fund_hp_yoy_diff", "D2_PM_Top50_And_FundChip", _m(hp_yoy_d))
    collector.add("d2_fund_hp_2q_diff", "D2_PM_Top50_And_FundChip", _m(hp_2q_d))

    for nm, col, fill0, clp in [
        ("d2_fund_hp_tot", "hold_pct_total", True, (0, 100)), ("d2_fund_avg_size_log", "avg_sz_log", True, None),
        ("d2_fund_cnt_yoy", "fund_cnt_yoy", True, None), ("d2_fund_cnt_2q_lchg", "fc_2q_lchg", True, None),
        ("d2_fund_cnt_yoy_accel", "fc_yoy_acc", False, None), ("d2_fund_hp_2q_accel", "hp_2q_acc", False, None),
        ("d2_fund_consec_yoy_add", "consec_yoy_add", True, None), ("d2_em_hold_chg_pct", "em_hold_chg_pct", False, (-80, 300)),
    ]:
        arr = _fill(col, fill0)
        if clp: arr = np.clip(arr, clp[0], clp[1])
        collector.add(nm, "D2_PM_Top50_And_FundChip", _m(arr))
        del arr

    sa = fh[fh["report_date"].str.endswith(("-06-30", "-12-31"))].sort_values(["cj", "ai", "report_date"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)
    sa["sa_cnt_chg"] = np.log((sa["fund_cnt"].clip(lower=0) + 5.0) / (sa.groupby("cj")["fund_cnt"].shift(1).fillna(0.0).clip(lower=0) + 5.0))
    sa["sa_hp_chg"] = sa["hold_pct_float"] - sa.groupby("cj")["hold_pct_float"].shift(1).fillna(0.0)
    sa["sa_hp_peak2y"] = sa.groupby("cj")["hold_pct_float"].transform(lambda s: s.rolling(4, min_periods=1).max())
    sa["sa_trimmed"] = np.maximum(sa["sa_hp_peak2y"] - sa["hold_pct_float"], 0.0)
    sa_c, sa_a = sa["cj"].to_numpy(np.int32), sa["ai"].to_numpy(np.int32)
    sb = np.flatnonzero(sa_c[1:] != sa_c[:-1]) + 1
    s_st, s_en = np.concatenate(([0], sb)), np.concatenate((sb, [len(sa_c)]))

    def _fill_sa(col):
        vals = sa[col].to_numpy(np.float32)
        m = np.full((T_all, N), 0.0, dtype=np.float32)
        for s, e in zip(s_st, s_en):
            j, ais, vs = int(sa_c[s]), sa_a[s:e], vals[s:e]
            for k in range(len(ais)):
                hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, int(ais[k]) + 320)
                if np.isfinite(vs[k]): m[int(ais[k]):hi, j] = vs[k]
        sub = sel_rows(m[i16:], out_idx).copy()
        del m
        return np.where(post_q, sub, np.nan).astype(np.float32)

    collector.add("d2_fund_sa_cnt_log", "D2_PM_Top50_And_FundChip", _m(np.log1p(np.maximum(_fill_sa("fund_cnt"), 0.0))))
    collector.add("d2_fund_sa_hp_flt", "D2_PM_Top50_And_FundChip", _m(np.clip(_fill_sa("hold_pct_float"), 0.0, 100.0)))
    collector.add("d2_fund_sa_cnt_chg", "D2_PM_Top50_And_FundChip", _m(_fill_sa("sa_cnt_chg")))
    collector.add("d2_fund_sa_hp_chg", "D2_PM_Top50_And_FundChip", _m(np.clip(_fill_sa("sa_hp_chg"), -50.0, 50.0)))
    collector.add("d2_fund_sa_hp_peak2y", "D2_PM_Top50_And_FundChip", _m(np.clip(_fill_sa("sa_hp_peak2y"), 0.0, 100.0)))
    sa_trim = np.clip(_fill_sa("sa_trimmed"), 0.0, 100.0)
    collector.add("d2_fund_sa_trimmed", "D2_PM_Top50_And_FundChip", _m(sa_trim))
    del fh, sa, dl_e; gc.collect()

    is_light = np.where(np.isfinite(hp), ((hp > 0.0) & (hp < 8.0)).astype(np.float32), np.nan)
    is_sweet = np.where(np.isfinite(hp), ((hp >= 2.0) & (hp < 8.0)).astype(np.float32), np.nan)
    is_mid = np.where(np.isfinite(hp), ((hp >= 8.0) & (hp < 18.0)).astype(np.float32), np.nan)
    is_heavy = np.where(np.isfinite(hp), (hp >= 20.0).astype(np.float32), np.nan)
    anti_crowd = np.where(np.isfinite(hp), -np.maximum(hp - 18.0, 0.0), np.nan).astype(np.float32)
    is_zero_f = np.where(np.isfinite(hp), (fc == 0).astype(np.float32), np.nan)
    bell_5pct = np.where(np.isfinite(hp), np.where(hp > 0, np.exp(-0.5 * ((hp - 5.0) / 4.5) ** 2), 0.0), np.nan).astype(np.float32)
    pm_overlap = np.where(np.isfinite(pm_hold_cnt) & np.isfinite(fc), pm_hold_cnt / np.maximum(fc, 1.0), np.nan).astype(np.float32)

    for nm, mat, gran in [
        ("d2_chip_light_lt8", is_light, "binary"), ("d2_chip_sweet_2_8", is_sweet, "binary"),
        ("d2_chip_mid_8_18", is_mid, "binary"), ("d2_chip_heavy_ge20", is_heavy, "binary"),
        ("d2_chip_anti_crowd_neg", anti_crowd, "continuous"), ("d2_chip_zero_fund", is_zero_f, "binary"),
        ("d2_chip_bell_5pct", bell_5pct, "continuous"), ("d2_pm_overlap_ratio", pm_overlap, "continuous"),
    ]:
        collector.add(nm, "D2_PM_Top50_And_FundChip", _m(mat), granularity=gran)

    rk_spk20 = cs_rank_pct(d1c["amt_spk20_e"], trad_e)
    rk_dd60, rk_dd120 = d1c["rk_dd60"], d1c["rk_dd120"]
    dd120_raw = d1c["dd120_raw"]
    for nm, mat in [
        ("d2_ix_pm_cnt_x_dd60", rk_pm_cnt * rk_dd60), ("d2_ix_pm_cnt_x_dd120", rk_pm_cnt * rk_dd120),
        ("d2_ix_pm_w_x_dd120", rk_pm_w * rk_dd120), ("d2_ix_pm_nh_x_dd60", cs_rank_pct(pm_nh_cnt, trad_e) * rk_dd60),
        ("d2_ix_pm_trim_x_dd120", cs_rank_pct(pm_trim, trad_e) * rk_dd120), ("d2_ix_pm_cnt_x_prev_ldr", rk_pm_cnt * d1c["rk_mr40_250"]),
        ("d2_ix_pm_cnt_x_t0_spk", rk_pm_cnt * rk_spk20), ("d2_ix_pm_sw2_x_dd60", cs_rank_pct(sw2_nh, trad_e) * rk_dd60),
        ("d2_ix_fund_light_x_dd120", is_light * dd120_raw), ("d2_ix_fund_light_x_prev_ldr", is_light * d1c["rk_mr40_250"]),
        ("d2_ix_fund_mid_x_dd120", is_mid * dd120_raw), ("d2_ix_fund_mid_x_prev_ldr", is_mid * d1c["rk_mr40_250"]),
        ("d2_ix_fund_satrim_x_dd120", cs_rank_pct(sa_trim, trad_e) * rk_dd120), ("d2_ix_fund_yoyadd_x_dd60", cs_rank_pct(hp_yoy_d, trad_e) * rk_dd60),
        ("d2_ix_fund_2qadd_x_dd120", cs_rank_pct(hp_2q_d, trad_e) * rk_dd120), ("d2_ix_sweet_chip_x_dd60_x_spk", bell_5pct * rk_dd60 * rk_spk20),
        ("d2_ix_pm_x_light_x_dd120", rk_pm_cnt * is_light * rk_dd120), ("d2_ix_noncrowd_x_prev_ldr", cs_rank_pct(anti_crowd, trad_e) * d1c["rk_mr40_250"]),
        ("d2_ix_pm_persist_x_dd120", cs_rank_pct(pm_persist, trad_e) * rk_dd120), ("d2_ix_fund_bell_x_t0rev", bell_5pct * d1c["rk_t0rev"]),
    ]:
        collector.add(nm, "D2_PM_Top50_And_FundChip", _m(mat))

    del pm_hold_cnt, pm_sum_w, pm_nh_cnt, pm_trim, pm_persist, sw2_nh, rk_pm_cnt, rk_pm_w, hp, is_sweet, is_mid, is_heavy, anti_crowd, is_zero_f, bell_5pct, pm_overlap, sa_trim, hp_yoy_d, hp_2q_d
    gc.collect()
    check_mem("Part1_Domain2")
    return {"is_light": is_light, "fund_cnt_e": fc, "rk_spk20": rk_spk20}


def _build_domain3(ctx: dict, collector: FactorCollector, core: dict, d1c: dict, d2c: dict, out_idx: np.ndarray | None) -> None:
    """Domain 3: Board 20cm, Cap Tiers, Sub-New Age & Chip Peaks (64 factors)."""
    print("[Part1] Building Domain 3 (Board20cm_Cap_IPO_ChipPeak, 64 factors)...", flush=True)
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    M = len(out_idx) if out_idx is not None else T_ev
    dates_ev, tickers, bt, ck = ctx["dates_ev"], ctx["tickers"], ctx["bt"], ctx["col_keep"]
    ht_e, trad_e = core["ht_e"], core["trad_e"]

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    i20_ev = int(np.searchsorted(dates_ev, "2020-08-24"))
    is_20_full = np.broadcast_to(is_kcb[None, :], (T_ev, N)).copy()
    if i20_ev < T_ev:
        is_20_full[i20_ev:, is_cyb] = True
    is_20 = sel_rows(is_20_full, out_idx).copy()
    del is_20_full
    is_10_f = ((bt[None, :] != 2) & (~is_20)).astype(np.float32)
    is_20_f = is_20.astype(np.float32)
    board_lim_e = np.where(bt[None, :] == 2, 0.30, np.where(is_20, 0.20, 0.10)).astype(np.float32)
    r1_e = load_raw_slice(ctx, "ret_1d", eval_only=True, out_idx=out_idx)
    nonzt_t0 = (~core["is_zt_e"]).astype(np.float32)

    collector.add("d3_is_20cm", "D3_Board20cm_Cap_IPO_ChipPeak", _m(is_20_f), granularity="binary")
    collector.add("d3_is_10cm", "D3_Board20cm_Cap_IPO_ChipPeak", _m(is_10_f), granularity="binary")
    collector.add("d3_is_star688", "D3_Board20cm_Cap_IPO_ChipPeak", _m(np.broadcast_to(is_kcb[None, :], (M, N)).astype(np.float32)), granularity="binary")
    collector.add("d3_is_chinext300", "D3_Board20cm_Cap_IPO_ChipPeak", _m(np.broadcast_to(is_cyb[None, :], (M, N)).astype(np.float32)), granularity="binary")
    collector.add("d3_board_lim_pct", "D3_Board20cm_Cap_IPO_ChipPeak", _m(board_lim_e), granularity="discrete")
    collector.add("d3_20cm_x_prev_ldr", "D3_Board20cm_Cap_IPO_ChipPeak", _m(is_20_f * d1c["rk_mr40_250"]))
    collector.add("d3_20cm_x_dd120", "D3_Board20cm_Cap_IPO_ChipPeak", _m(is_20_f * d1c["dd120_raw"]))
    collector.add("d3_20cm_x_t0_ret", "D3_Board20cm_Cap_IPO_ChipPeak", _m(is_20_f * r1_e))
    collector.add("d3_20cm_x_t0_spk", "D3_Board20cm_Cap_IPO_ChipPeak", _m(is_20_f * d2c["rk_spk20"]))
    collector.add("d3_20cm_x_t0_nonzt", "D3_Board20cm_Cap_IPO_ChipPeak", _m(is_20_f * nonzt_t0 * np.maximum(r1_e, 0.0)))
    del is_10_f, board_lim_e, r1_e, nonzt_t0, is_20

    fmv_e = load_raw_slice(ctx, "float_mv_yi", eval_only=True, out_idx=out_idx)
    tmv_e = load_raw_slice(ctx, "total_mv_yi", eval_only=True, out_idx=out_idx)
    amt20_e = load_raw_slice(ctx, "amt20", eval_only=True, out_idx=out_idx)
    fmv_ok = np.where(fmv_e > 0.1, fmv_e, np.nan).astype(np.float32)
    log_fmv = np.log(fmv_ok).astype(np.float32)
    c_30_80 = ((fmv_ok >= 30.0) & (fmv_ok < 80.0)).astype(np.float32)
    c_80_200 = ((fmv_ok >= 80.0) & (fmv_ok < 200.0)).astype(np.float32)
    c_200_500 = ((fmv_ok >= 200.0) & (fmv_ok < 500.0)).astype(np.float32)
    c_sw_50_250 = np.exp(-0.5 * ((log_fmv - np.log(110.0)) / 0.85) ** 2).astype(np.float32)
    for nm, mat, gran in [
        ("d3_log_fmv", log_fmv, "continuous"), ("d3_neg_log_fmv", -log_fmv, "continuous"),
        ("d3_fmv_rk", cs_rank_pct(fmv_ok, trad_e), "continuous"),
        ("d3_float_to_totmv", np.where((tmv_e > 0) & (fmv_ok > 0), np.clip(fmv_ok / tmv_e, 0.0, 1.05), np.nan), "continuous"),
        ("d3_cap_30_80", c_30_80, "binary"), ("d3_cap_80_200", c_80_200, "binary"),
        ("d3_cap_200_500", c_200_500, "binary"), ("d3_cap_500_plus", (fmv_ok >= 500.0).astype(np.float32), "binary"),
        ("d3_cap_sweet_50_250", c_sw_50_250, "continuous"),
        ("d3_cap_sweet_80_400", np.exp(-0.5 * ((log_fmv - np.log(180.0)) / 0.85) ** 2).astype(np.float32), "continuous"),
        ("d3_cap_micro_penalty", (-np.maximum(30.0 - fmv_ok, 0.0) / 30.0).astype(np.float32), "continuous"),
        ("d3_cap30_80_x_20cm", c_30_80 * is_20_f, "binary"), ("d3_cap80_200_x_20cm", c_80_200 * is_20_f, "binary"),
        ("d3_cap200_500_x_dd120", c_200_500 * d1c["dd120_raw"], "continuous"),
        ("d3_cap80_200_x_dd120", c_80_200 * d1c["dd120_raw"], "continuous"),
        ("d3_liq_to_sqrt_fmv", np.where(fmv_ok > 0, (amt20_e / 1e8) / np.sqrt(np.maximum(fmv_ok, 10.0)), np.nan), "continuous"),
        ("d3_amt20_rk_x_sweet_cap", cs_rank_pct(amt20_e, trad_e) * c_sw_50_250, "continuous"),
    ]:
        collector.add(nm, "D3_Board20cm_Cap_IPO_ChipPeak", _m(mat), granularity=gran)
    del fmv_e, tmv_e, amt20_e, fmv_ok, log_fmv, c_30_80, c_80_200, c_200_500, c_sw_50_250; gc.collect()

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ah_mm = np.load(W2B_RAW / "adj_high.npy", mmap_mode="r")
    al_mm = np.load(W2B_RAW / "adj_low.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    turn_mm = np.load(W2B_RAW / "turn.npy", mmap_mode="r")
    wins = (60, 120, 250)

    # Pass 3A: CYQ, VWAP & Concentration (11 keys)
    keys_3a = ["cyq_05", "cyq_10", "cyq_20", "cyq_s10", "cyq_s20", "vw_20", "vw_60", "vw_120", "vw_250", "conc_120", "conc_250"]
    buf_3a = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_3a}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        vw_c = ((ac_ff + ah_mm[:T_all, cols] + al_mm[:T_all, cols]) / 3.0).astype(np.float32)
        vw_clean = np.where(ht_c & np.isfinite(vw_c) & (vw_c > 0), vw_c, ac_ff).astype(np.float32)
        amt0 = np.where(ht_c, amt_mm[:T_all, cols], 0.0).astype(np.float32)
        turn0 = np.where(ht_c & np.isfinite(turn_mm[:T_all, cols]), turn_mm[:T_all, cols], 0.0).astype(np.float32)
        ac_e_c = ac_ff[i16:]

        for d_c, dk in ((0.5, "05"), (1.0, "10"), (2.0, "20")):
            cyq = np.copy(vw_clean)
            cur = np.where(np.isfinite(cyq[0]), cyq[0], 10.0).astype(np.float32)
            for t in range(T_all):
                wt = np.minimum(1.0, d_c * turn0[t])
                v_t = ht_c[t] & np.isfinite(vw_clean[t]) & (vw_clean[t] > 0)
                init_t = v_t & (~np.isfinite(cur) | (cur <= 0))
                cur = np.where(init_t, vw_clean[t], cur)
                cur = np.where(v_t & (~init_t), wt * vw_clean[t] + (1.0 - wt) * cur, cur)
                cyq[t] = cur
            buf_3a[f"cyq_{dk}"][:, c0:c1] = sel_rows(np.where(cyq[i16:] > 0, ac_e_c / cyq[i16:] - 1.0, np.nan).astype(np.float32), out_idx)
            if dk == "10":
                for sw in (10, 20):
                    p = lag_mat(cyq, sw)[i16:]
                    buf_3a[f"cyq_s{sw}"][:, c0:c1] = sel_rows(np.where(p > 0, cyq[i16:] / np.maximum(p, 1e-6) - 1.0, np.nan).astype(np.float32), out_idx)
            del cyq

        vw_ok = np.where(np.isfinite(vw_clean), vw_clean, 0.0).astype(np.float32)
        df_tu, df_am = pd.DataFrame(turn0), pd.DataFrame(amt0)
        df_amvw = pd.DataFrame((amt0 * vw_ok).astype(np.float32))
        tu_cum = {w: df_tu.rolling(w, min_periods=1).sum().shift(1).to_numpy(np.float32) for w in (120, 250)}
        for w in (20, 60, 120, 250):
            am_w = df_am.rolling(w, min_periods=1).sum().shift(1).to_numpy(np.float32)[i16:]
            amvw_w = df_amvw.rolling(w, min_periods=1).sum().shift(1).to_numpy(np.float32)[i16:]
            with np.errstate(divide="ignore", invalid="ignore"):
                vwap_w = amvw_w / np.maximum(am_w, 1.0)
                buf_3a[f"vw_{w}"][:, c0:c1] = sel_rows(np.where((am_w > 1.0) & (vwap_w > 0), ac_e_c / vwap_w - 1.0, np.nan).astype(np.float32), out_idx)
        for w in (120, 250):
            tuvw = pd.DataFrame((turn0 * vw_ok).astype(np.float32)).rolling(w, min_periods=1).sum().shift(1).to_numpy(np.float32)
            tuvw2 = pd.DataFrame((turn0 * (vw_ok ** 2)).astype(np.float32)).rolling(w, min_periods=1).sum().shift(1).to_numpy(np.float32)
            mu_t = tuvw / np.maximum(tu_cum[w], 1e-6)
            var_t = np.maximum(tuvw2 / np.maximum(tu_cum[w], 1e-6) - mu_t ** 2, 0.0)
            buf_3a[f"conc_{w}"][:, c0:c1] = sel_rows(np.where((tu_cum[w] > 1e-6) & (mu_t > 0), -np.sqrt(var_t) / np.maximum(mu_t, 1e-4), np.nan)[i16:].astype(np.float32), out_idx)
        del ht_c, ac_ff, vw_c, vw_clean, amt0, turn0, ac_e_c, vw_ok, df_tu, df_am, df_amvw, tu_cum

    for dk in ("05", "10", "20"):
        collector.add(f"d3_cyq_profit_d{dk}", "D3_Board20cm_Cap_IPO_ChipPeak", _m(buf_3a.pop(f"cyq_{dk}")))
    collector.add("d3_cyq_cost_slope_10d", "D3_Board20cm_Cap_IPO_ChipPeak", _m(buf_3a.pop("cyq_s10")))
    collector.add("d3_cyq_cost_slope_20d", "D3_Board20cm_Cap_IPO_ChipPeak", _m(buf_3a.pop("cyq_s20")))
    for w in (20, 60, 120, 250):
        vwm = buf_3a.pop(f"vw_{w}")
        collector.add(f"d3_vwap_dist_{w}d", "D3_Board20cm_Cap_IPO_ChipPeak", _m(vwm))
        if w in (60, 120, 250):
            collector.add(f"d3_neg_overhead_vwap_{w}d", "D3_Board20cm_Cap_IPO_ChipPeak", _m(np.where(np.isfinite(vwm), -np.maximum(-vwm, 0.0), np.nan)))
        del vwm
    for w in (120, 250):
        collector.add(f"d3_chip_conc_{w}d", "D3_Board20cm_Cap_IPO_ChipPeak", _m(buf_3a.pop(f"conc_{w}")))
    del buf_3a; gc.collect()

    # Pass 3B: Low overhead, Peak-Volume & Unlock Velocity (8 keys)
    keys_3b = ["lo_60", "lo_120", "lo_250", "pk_60", "pk_120", "pk_250", "u10", "u20"]
    buf_3b = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_3b}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        vw_c = ((ac_ff + ah_mm[:T_all, cols] + al_mm[:T_all, cols]) / 3.0).astype(np.float32)
        vw_clean = np.where(ht_c & np.isfinite(vw_c) & (vw_c > 0), vw_c, ac_ff).astype(np.float32)
        amt0 = np.where(ht_c, amt_mm[:T_all, cols], 0.0).astype(np.float32)
        turn0 = np.where(ht_c & np.isfinite(turn_mm[:T_all, cols]), turn_mm[:T_all, cols], 0.0).astype(np.float32)
        ac_e_c = ac_ff[i16:]
        df_tu = pd.DataFrame(turn0)
        tu_cum = {w: df_tu.rolling(w, min_periods=1).sum().shift(1).to_numpy(np.float32) for w in wins}
        acc_tu = np.zeros((T_all, c1 - c0), dtype=np.float32)
        max_a, vw_at_max = amt0.copy(), vw_clean.copy()
        for k in range(1, 251):
            bel = vw_clean[:-k] <= ac_ff[k:]
            acc_tu[k:] += turn0[:-k] * bel
            if k in wins:
                lo_k = np.where(tu_cum[k] > 1e-6, acc_tu / np.maximum(tu_cum[k], 1e-6), np.nan)[i16:].astype(np.float32)
                buf_3b[f"lo_{k}"][:, c0:c1] = sel_rows(lo_k, out_idx)
                if k == 120:
                    buf_3b["u10"][:, c0:c1] = sel_rows(lo_k - lag_mat(lo_k, 10), out_idx)
                if k == 250:
                    buf_3b["u20"][:, c0:c1] = sel_rows(lo_k - lag_mat(lo_k, 20), out_idx)
            if k < 250:
                better = amt0[:-k] > max_a[k:]
                max_a[k:][better] = amt0[:-k][better]
                vw_at_max[k:][better] = vw_clean[:-k][better]
                if (k + 1) in wins:
                    buf_3b[f"pk_{k+1}"][:, c0:c1] = sel_rows(np.where(vw_at_max[i16:] > 0, ac_e_c / np.maximum(vw_at_max[i16:], 1e-4) - 1.0, np.nan).astype(np.float32), out_idx)
        del ht_c, ac_ff, vw_c, vw_clean, amt0, turn0, ac_e_c, df_tu, tu_cum, acc_tu, max_a, vw_at_max

    for w in wins:
        lom = buf_3b["lo_120"] if w == 120 else buf_3b.pop(f"lo_{w}")
        collector.add(f"d3_low_overhead_turn_{w}d", "D3_Board20cm_Cap_IPO_ChipPeak", _m(lom))
        collector.add(f"d3_overhead_trapped_{w}d", "D3_Board20cm_Cap_IPO_ChipPeak", _m(1.0 - lom))
        pkm = buf_3b.pop(f"pk_{w}")
        collector.add(f"d3_peakvol_dist_{w}d", "D3_Board20cm_Cap_IPO_ChipPeak", _m(pkm))
        if w == 120:
            collector.add("d3_peakvol_dist_120_x_t0_spk", "D3_Board20cm_Cap_IPO_ChipPeak", _m(cs_rank_pct(pkm, trad_e) * d2c["rk_spk20"]))
        del pkm
    collector.add("d3_unlock_vel_120_10d", "D3_Board20cm_Cap_IPO_ChipPeak", _m(buf_3b.pop("u10")))
    collector.add("d3_unlock_vel_250_20d", "D3_Board20cm_Cap_IPO_ChipPeak", _m(buf_3b.pop("u20")))

    dl_e = load_raw_slice(ctx, "days_listed", eval_only=True, out_idx=out_idx).astype(np.float32)
    log_dl = np.log1p(np.maximum(dl_e, 0.0)).astype(np.float32)
    sn054 = ((dl_e >= 120.0) & (dl_e <= 1000.0)).astype(np.float32)
    lo120 = buf_3b.pop("lo_120")
    for nm, mat, gran in [
        ("d3_log_days_listed", log_dl, "continuous"), ("d3_neg_log_days_listed", -log_dl, "continuous"),
        ("d3_subnew_05_4y", sn054, "binary"),
        ("d3_subnew_05_2y", ((dl_e >= 120.0) & (dl_e <= 500.0)).astype(np.float32), "binary"),
        ("d3_subnew_1_3y", ((dl_e >= 240.0) & (dl_e <= 750.0)).astype(np.float32), "binary"),
        ("d3_subnew_bell_2y", np.exp(-0.5 * ((log_dl - np.log(480.0)) / 0.70) ** 2).astype(np.float32), "continuous"),
        ("d3_subnew_x_light_chip", sn054 * d2c["is_light"], "binary"),
        ("d3_subnew_x_20cm", sn054 * is_20_f, "binary"),
        ("d3_subnew_x_dd120", sn054 * d1c["dd120_raw"], "continuous"),
        ("d3_subnew_x_low_over120", sn054 * lo120, "continuous"),
        ("d3_subnew_x_t0_spk", sn054 * d2c["rk_spk20"], "continuous"),
    ]:
        collector.add(nm, "D3_Board20cm_Cap_IPO_ChipPeak", _m(mat), granularity=gran)
    del dl_e, log_dl, sn054, lo120, is_20_f, buf_3b, ht_mm, ac_mm, ah_mm, al_mm, amt_mm, turn_mm
    gc.collect()
    check_mem("Part1_Domain3")


def _build_domain4(ctx: dict, collector: FactorCollector, core: dict, d1c: dict, d2c: dict, out_idx: np.ndarray | None) -> None:
    """Domain 4: T0 Tape Microstructure & ZT Micro-Tape (86 factors)."""
    print("[Part1] Building Domain 4 (T0_Tape_And_ZTMicro, 86 factors)...", flush=True)
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    M = len(out_idx) if out_idx is not None else T_ev
    dates_all, dates_ev, tickers, bt, ck = ctx["dates_all"], ctx["dates_ev"], ctx["tickers"], ctx["bt"], ctx["col_keep"]
    ht_e, trad_e, zt_e = core["ht_e"], core["trad_e"], core["is_zt_e"]

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    i20_ev = int(np.searchsorted(dates_ev, "2020-08-24"))
    is_20_full = np.broadcast_to(is_kcb[None, :], (T_ev, N)).copy()
    if i20_ev < T_ev:
        is_20_full[i20_ev:, is_cyb] = True
    is_20 = sel_rows(is_20_full, out_idx).copy()
    del is_20_full
    is_20_f = is_20.astype(np.float32)
    board_lim_e = np.where(bt[None, :] == 2, 0.30, np.where(is_20, 0.20, 0.10)).astype(np.float32)
    del is_20

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    cl_mm = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    op_mm = np.load(W2B_RAW / "open_raw.npy", mmap_mode="r")
    hi_mm = np.load(W2B_RAW / "high_raw.npy", mmap_mode="r")
    lo_mm = np.load(W2B_RAW / "low_raw.npy", mmap_mode="r")
    qf_mm = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ao_mm = np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")
    ah_mm = np.load(W2B_RAW / "adj_high.npy", mmap_mode="r")
    al_mm = np.load(W2B_RAW / "adj_low.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    turn_mm = np.load(W2B_RAW / "turn.npy", mmap_mode="r")
    r1_mm = np.load(W2B_RAW / "ret_1d.npy", mmap_mode="r")

    r1_e = load_raw_slice(ctx, "ret_1d", eval_only=True, out_idx=out_idx)
    amt_e = load_raw_slice(ctx, "amount", eval_only=True, out_idx=out_idx)
    turn_e = load_raw_slice(ctx, "turn", eval_only=True, out_idx=out_idx)
    spk_r20 = d1c["amt_spk20_e"]

    # Pass 4A1: T0 Return, Candle + ZT price flags (11 keys max)
    i20 = int(np.searchsorted(dates_all, "2020-08-24"))
    ist = int(np.searchsorted(dates_all, "2026-07-06"))
    keys_4a1 = ["t0_oc", "t0_gap", "t0_pullup", "clv", "body", "up_w", "lo_w", "c_vwap", "yz_e", "tzt_e", "zt3_e"]
    buf_4a1 = {k: np.zeros((M, N), dtype=bool) if k in ("yz_e", "tzt_e") else np.full((M, N), np.nan, dtype=np.float32) for k in keys_4a1}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        ao_c, ah_c, al_c = ao_mm[:T_all, cols], ah_mm[:T_all, cols], al_mm[:T_all, cols]
        ac_e, ao_e, ah_e, al_e = ac_ff[i16:], ao_c[i16:], ah_c[i16:], al_c[i16:]
        prev_c_e = lag_mat(ac_ff, 1)[i16:]
        vwap_c = ((ac_e + ah_e + al_e) / 3.0).astype(np.float32)

        with np.errstate(divide="ignore", invalid="ignore"):
            buf_4a1["t0_oc"][:, c0:c1] = sel_rows(np.where(ao_e > 0, ac_e / ao_e - 1.0, np.nan), out_idx)
            buf_4a1["t0_gap"][:, c0:c1] = sel_rows(np.where(prev_c_e > 0, ao_e / prev_c_e - 1.0, np.nan), out_idx)
            buf_4a1["t0_pullup"][:, c0:c1] = sel_rows(np.where(al_e > 0, ac_e / al_e - 1.0, np.nan), out_idx)
            rng_c = np.maximum(ah_e - al_e, 1e-5)
            buf_4a1["clv"][:, c0:c1] = sel_rows(np.where(ah_e > al_e, (2.0 * ac_e - ah_e - al_e) / rng_c, 0.0), out_idx)
            buf_4a1["body"][:, c0:c1] = sel_rows(np.where(ah_e > al_e, (ac_e - ao_e) / rng_c, 0.0), out_idx)
            buf_4a1["up_w"][:, c0:c1] = sel_rows(np.where(prev_c_e > 0, (ah_e - np.maximum(ao_e, ac_e)) / prev_c_e, np.nan), out_idx)
            buf_4a1["lo_w"][:, c0:c1] = sel_rows(np.where(prev_c_e > 0, (np.minimum(ao_e, ac_e) - al_e) / prev_c_e, np.nan), out_idx)
            buf_4a1["c_vwap"][:, c0:c1] = sel_rows(np.where(vwap_c > 0, ac_e / vwap_c - 1.0, np.nan), out_idx)

        tks_c, bt_c = tickers[c0:c1], bt[c0:c1]
        lim = np.full((T_all, c1 - c0), 0.10, dtype=np.float32)
        lim[:, np.array([t.startswith(("688", "689")) for t in tks_c])] = 0.20
        if i20 < T_all: lim[i20:, np.array([t.startswith(("300", "301")) for t in tks_c])] = 0.20
        lim[:, bt_c == 2] = 0.30
        if ist > 0:
            es = min(ist, T_all)
            lim[:es] = np.where((bt_c[None, :] == 0) & st_mm[:es, cols], 0.05, lim[:es])
        zt_px = np.round(lag_mat(ac_ff, 1) * qf_mm[:T_all, cols] * (1.0 + lim), 2)
        cl_c, op_c, hi_c, lo_c = cl_mm[:T_all, cols], op_mm[:T_all, cols], hi_mm[:T_all, cols], lo_mm[:T_all, cols]
        izt_c = ht_c & np.isfinite(zt_px) & (cl_c >= zt_px - 0.01)
        tzt_c = ht_c & np.isfinite(zt_px) & (hi_c >= zt_px - 0.01)
        iyz_c = izt_c & (op_c >= zt_px - 0.01) & (lo_c >= hi_c - 0.005)
        zt_f_ev = izt_c[i16:].astype(np.float32)
        zt3_ev = np.zeros_like(zt_f_ev)
        zt3_ev[2:] = zt_f_ev[2:] + zt_f_ev[1:-1] + zt_f_ev[:-2]
        buf_4a1["yz_e"][:, c0:c1] = sel_rows(iyz_c[i16:], out_idx)
        buf_4a1["tzt_e"][:, c0:c1] = sel_rows(tzt_c[i16:], out_idx)
        buf_4a1["zt3_e"][:, c0:c1] = sel_rows(zt3_ev, out_idx)
        del ht_c, ac_ff, ao_c, ah_c, al_c, lim, zt_px, cl_c, op_c, hi_c, lo_c, izt_c, tzt_c, iyz_c, zt_f_ev, zt3_ev

    yz_e = buf_4a1.pop("yz_e"); touched_zt_e = buf_4a1.pop("tzt_e"); zt3_e = buf_4a1.pop("zt3_e")
    t0_gap_e = buf_4a1.pop("t0_gap")
    for nm, mat, gran in [
        ("d4_t0_ret", r1_e, "continuous"), ("d4_t0_oc_ret", buf_4a1["t0_oc"], "continuous"),
        ("d4_t0_gap_open", t0_gap_e, "continuous"), ("d4_t0_intraday_pullup", buf_4a1.pop("t0_pullup"), "continuous"),
        ("d4_t0_ret_rk", cs_rank_pct(r1_e, trad_e), "continuous"),
        ("d4_t0_ret_3_6", ((r1_e >= 0.03) & (r1_e < 0.06)).astype(np.float32), "binary"),
        ("d4_t0_ret_6_9", ((r1_e >= 0.06) & (r1_e < 0.09)).astype(np.float32), "binary"),
        ("d4_t0_ret_9_15", ((r1_e >= 0.09) & (r1_e <= 0.15)).astype(np.float32), "binary"),
        ("d4_t0_nonzt_big3", ((~zt_e) & (r1_e >= 0.03)).astype(np.float32), "binary"),
        ("d4_t0_nonzt_big5", ((~zt_e) & (r1_e >= 0.05)).astype(np.float32), "binary"),
        ("d4_t0_is_zt", zt_e.astype(np.float32), "binary"), ("d4_t0_not_yiziban", (~yz_e).astype(np.float32), "binary"),
        ("d4_t0_ret_norm_lim", (r1_e / np.maximum(board_lim_e, 0.05)).astype(np.float32), "continuous"),
        ("d4_t0_sweet_3_9_nonzt", ((~zt_e) & (r1_e >= 0.03) & (r1_e <= 0.09)).astype(np.float32) * r1_e, "continuous"),
    ]:
        collector.add(nm, "D4_T0_Tape_And_ZTMicro", _m(mat), granularity=gran)
    del board_lim_e, yz_e

    clv_e = buf_4a1.pop("clv"); up_w = buf_4a1.pop("up_w"); lo_w = buf_4a1.pop("lo_w"); t0_oc = buf_4a1.pop("t0_oc")
    gap_dn_rev = ((t0_gap_e < -0.01) & (t0_oc > 0.02)).astype(np.float32) * t0_oc
    del t0_gap_e
    for nm, mat in [
        ("d4_t0_clv", clv_e), ("d4_t0_body_ratio", buf_4a1.pop("body")), ("d4_t0_upper_wick", up_w),
        ("d4_t0_neg_upper_wick", -up_w), ("d4_t0_lower_wick", lo_w), ("d4_t0_wick_asym", lo_w - up_w),
        ("d4_t0_close_vs_vwap", buf_4a1.pop("c_vwap")), ("d4_t0_gap_down_rev", gap_dn_rev),
        ("d4_t0_non_overstretch", np.where(up_w < 0.025, r1_e, r1_e - 1.5 * up_w)),
        ("d4_t0_clv_x_ret", clv_e * np.maximum(r1_e, 0.0)),
    ]:
        collector.add(nm, "D4_T0_Tape_And_ZTMicro", _m(mat))
    del buf_4a1, up_w, lo_w, t0_oc, gap_dn_rev; gc.collect()

    # Pass 4A2 + 4B1a: Spikes & Vol/Turn (9 keys total)
    keys_4a2 = ["spk_r5", "spk_r60", "spk_m20", "spk_m60", "spk_j1", "amt_pct250", "turn_r20", "turn_r60", "amihud_imp"]
    buf_4a2 = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_4a2}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        amt_c, r1_c = amt_mm[:T_all, cols], r1_mm[:T_all, cols]
        amt_tr = np.where(ht_c & (amt_c > 0), amt_c, np.nan).astype(np.float32)
        turn_tr = np.where(ht_c & np.isfinite(turn_mm[:T_all, cols]), turn_mm[:T_all, cols], np.nan).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            df_amt = pd.DataFrame(amt_tr)
            a5p = df_amt.rolling(5, min_periods=3).mean().shift(1).to_numpy(np.float32)[i16:]
            a60p = df_amt.rolling(60, min_periods=20).mean().shift(1).to_numpy(np.float32)[i16:]
            m20p = df_amt.rolling(20, min_periods=10).median().shift(1).to_numpy(np.float32)[i16:]
            m60p = df_amt.rolling(60, min_periods=20).median().shift(1).to_numpy(np.float32)[i16:]
            amt_ec = amt_c[i16:]
            buf_4a2["spk_r5"][:, c0:c1] = sel_rows(amt_ec / np.maximum(a5p, 1e4), out_idx)
            buf_4a2["spk_r60"][:, c0:c1] = sel_rows(amt_ec / np.maximum(a60p, 1e4), out_idx)
            buf_4a2["spk_m20"][:, c0:c1] = sel_rows(amt_ec / np.maximum(m20p, 1e4), out_idx)
            buf_4a2["spk_m60"][:, c0:c1] = sel_rows(amt_ec / np.maximum(m60p, 1e4), out_idx)
            buf_4a2["spk_j1"][:, c0:c1] = sel_rows(amt_ec / np.maximum(lag_mat(amt_tr, 1)[i16:], 1e4), out_idx)
            buf_4a2["amt_pct250"][:, c0:c1] = sel_rows(df_amt.rolling(250, min_periods=40).rank(pct=True).to_numpy(np.float32)[i16:], out_idx)
            df_tu = pd.DataFrame(turn_tr)
            t20p = df_tu.rolling(20, min_periods=10).mean().shift(1).to_numpy(np.float32)[i16:]
            t60p = df_tu.rolling(60, min_periods=20).mean().shift(1).to_numpy(np.float32)[i16:]
            buf_4a2["turn_r20"][:, c0:c1] = sel_rows(turn_tr[i16:] / np.maximum(t20p, 1e-4), out_idx)
            buf_4a2["turn_r60"][:, c0:c1] = sel_rows(turn_tr[i16:] / np.maximum(t60p, 1e-4), out_idx)
            amih = np.where(ht_c & (amt_c > 1e5) & np.isfinite(r1_c), np.abs(r1_c) / (amt_c / 1e8), np.nan).astype(np.float32)
            amih_20p = pd.DataFrame(amih).rolling(20, min_periods=10).mean().shift(1).to_numpy(np.float32)[i16:]
            buf_4a2["amihud_imp"][:, c0:c1] = sel_rows(np.where(amt_ec > 1e5, np.log(np.maximum(amih_20p, 1e-6) / np.maximum(np.abs(r1_c[i16:]) / (amt_ec / 1e8), 1e-6)), np.nan), out_idx)
        del ht_c, amt_c, r1_c, amt_tr, turn_tr, df_amt, df_tu, amih

    with np.errstate(divide="ignore", invalid="ignore"):
        amih_t0 = np.where(amt_e > 1e5, -np.log1p(np.abs(r1_e) / (amt_e / 1e8)), np.nan).astype(np.float32)
        turn_sw = np.exp(-0.5 * ((np.log(np.maximum(turn_e, 1e-4)) - np.log(0.045)) / 0.85) ** 2).astype(np.float32)
        ret_pt = np.where(turn_e > 1e-4, r1_e / np.maximum(turn_e, 0.003), np.nan).astype(np.float32)
    for nm, mat in [
        ("d4_t0_amt_r5", buf_4a2.pop("spk_r5")), ("d4_t0_amt_r20", spk_r20), ("d4_t0_amt_r60", buf_4a2.pop("spk_r60")),
        ("d4_t0_amt_med20", buf_4a2.pop("spk_m20")), ("d4_t0_amt_med60", buf_4a2.pop("spk_m60")), ("d4_t0_amt_jump1", buf_4a2.pop("spk_j1")),
        ("d4_t0_amt_log", np.log1p(np.maximum(amt_e, 0.0) / 1e8)), ("d4_t0_amt_rk", cs_rank_pct(amt_e, trad_e)),
        ("d4_t0_amt_pct250", buf_4a2.pop("amt_pct250")), ("d4_t0_amt_r20_rk", d2c["rk_spk20"]),
        ("d4_t0_turn", turn_e), ("d4_t0_turn_r20", buf_4a2.pop("turn_r20")), ("d4_t0_turn_r60", buf_4a2.pop("turn_r60")),
        ("d4_t0_turn_sweet_bell", turn_sw), ("d4_t0_neg_overturn", -np.maximum(turn_e - 0.15, 0.0)),
        ("d4_t0_ret_per_turn", ret_pt), ("d4_t0_neg_amihud", amih_t0), ("d4_t0_amihud_imp20", buf_4a2.pop("amihud_imp")),
        ("d4_t0_buy_efficiency", clv_e * np.log1p(np.maximum(spk_r20, 0.0)) * (r1_e > 0)),
        ("d4_t0_clv_x_spk20", clv_e * np.log1p(np.maximum(spk_r20, 0.0))),
    ]:
        collector.add(nm, "D4_T0_Tape_And_ZTMicro", _m(mat))
    del buf_4a2, clv_e, amih_t0, turn_sw, ret_pt, turn_e; gc.collect()

    # Pass 4B1b: Multi-day returns & candlesticks (10 keys)
    keys_4b1 = ["r2", "r3", "amt3_r20", "amt5_r60", "clv3", "clv_amt5", "oc3", "hl_up2d", "amt5_e", "amt60_e"]
    buf_4b = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_4b1}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        ao_c, ah_c, al_c = ao_mm[:T_all, cols], ah_mm[:T_all, cols], al_mm[:T_all, cols]
        amt_c = amt_mm[:T_all, cols]
        amt_tr = np.where(ht_c & (amt_c > 0), amt_c, np.nan).astype(np.float32)
        amt0 = np.where(ht_c, amt_c, 0.0).astype(np.float32)
        ac_e, al_e = ac_ff[i16:], al_c[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            df_amt = pd.DataFrame(amt_tr)
            a20p = df_amt.rolling(20, min_periods=10).mean().shift(1).to_numpy(np.float32)[i16:]
            buf_4b["r2"][:, c0:c1] = sel_rows(np.where(lag_mat(ac_ff, 2)[i16:] > 0, ac_e / np.maximum(lag_mat(ac_ff, 2)[i16:], 1e-6) - 1.0, np.nan), out_idx)
            buf_4b["r3"][:, c0:c1] = sel_rows(np.where(lag_mat(ac_ff, 3)[i16:] > 0, ac_e / np.maximum(lag_mat(ac_ff, 3)[i16:], 1e-6) - 1.0, np.nan), out_idx)
            amt3 = df_amt.rolling(3, min_periods=2).mean().to_numpy(np.float32)[i16:]
            amt5 = df_amt.rolling(5, min_periods=3).mean().to_numpy(np.float32)[i16:]
            amt60 = df_amt.rolling(60, min_periods=20).mean().to_numpy(np.float32)[i16:]
            buf_4b["amt3_r20"][:, c0:c1] = sel_rows(amt3 / np.maximum(a20p, 1e4), out_idx)
            buf_4b["amt5_r60"][:, c0:c1] = sel_rows(amt5 / np.maximum(amt60, 1e4), out_idx)
            buf_4b["amt5_e"][:, c0:c1] = sel_rows(amt5, out_idx)
            buf_4b["amt60_e"][:, c0:c1] = sel_rows(amt60, out_idx)
            clv_all = np.where(ht_c & (ah_c > al_c), (2.0 * ac_ff - ah_c - al_c) / np.maximum(ah_c - al_c, 1e-5), np.nan).astype(np.float32)
            buf_4b["clv3"][:, c0:c1] = sel_rows(pd.DataFrame(clv_all).rolling(3, min_periods=2).mean().to_numpy(np.float32)[i16:], out_idx)
            buf_4b["clv_amt5"][:, c0:c1] = sel_rows(pd.DataFrame(np.where(np.isfinite(clv_all) & (amt0 > 0), clv_all * amt0, 0.0).astype(np.float32)).rolling(5, min_periods=2).sum().to_numpy(np.float32)[i16:]
                                                    / np.maximum(pd.DataFrame(amt0).rolling(5, min_periods=2).sum().to_numpy(np.float32)[i16:], 1.0), out_idx)
            oc_all = np.where(ht_c & (ao_c > 0), ac_ff / ao_c - 1.0, np.nan).astype(np.float32)
            buf_4b["oc3"][:, c0:c1] = sel_rows(pd.DataFrame(oc_all).rolling(3, min_periods=2).mean().to_numpy(np.float32)[i16:], out_idx)
            buf_4b["hl_up2d"][:, c0:c1] = sel_rows(((al_e >= lag_mat(al_c, 1)[i16:]) & (ac_e > lag_mat(ac_ff, 1)[i16:])).astype(np.float32), out_idx)
        del ht_c, ac_ff, ao_c, ah_c, al_c, amt_c, amt_tr, amt0, df_amt, clv_all, oc_all

    r3_e = buf_4b.pop("r3"); brk_t0 = (touched_zt_e & (~zt_e)).astype(np.float32)
    amt5_e, amt60_e = buf_4b.pop("amt5_e"), buf_4b.pop("amt60_e")
    for nm, mat in [
        ("d4_ret_2d", buf_4b.pop("r2")), ("d4_ret_3d", r3_e),
        ("d4_amt_3d_r20", buf_4b.pop("amt3_r20")), ("d4_amt_5d_r60", buf_4b.pop("amt5_r60")),
        ("d4_clv_3d", buf_4b.pop("clv3")), ("d4_clv_amt_wt_5d", buf_4b.pop("clv_amt5")),
        ("d4_oc_mean_3d", buf_4b.pop("oc3")), ("d4_higher_low_2d", buf_4b.pop("hl_up2d")),
        ("d4_nonzt_3d_gain", r3_e / (1.0 + zt3_e)),
        ("d4_broken_zt_t0", brk_t0 * np.maximum(r1_e, 0.0)),
        ("d4_broken_zt_absorb_t0", brk_t0 * (r1_e >= 0.03) * (spk_r20 >= 1.5)),
        ("d4_amt_leap_5_60", cs_rank_pct(amt5_e, trad_e) - cs_rank_pct(amt60_e, trad_e)),
    ]:
        collector.add(nm, "D4_T0_Tape_And_ZTMicro", _m(mat))
    del buf_4b, r3_e, zt3_e, amt5_e, amt60_e, r1_e, touched_zt_e, zt_e; gc.collect()

    # Pass 4B2: 10Y Price ZT counts (5 keys only!)
    buf_px = {k: np.full((M, N), np.nan, dtype=np.float32) for k in ("px60", "px120", "px250", "px120_ex20", "brk10")}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        tks_c, bt_c = tickers[c0:c1], bt[c0:c1]
        lim = np.full((T_all, c1 - c0), 0.10, dtype=np.float32)
        lim[:, np.array([t.startswith(("688", "689")) for t in tks_c])] = 0.20
        if i20 < T_all: lim[i20:, np.array([t.startswith(("300", "301")) for t in tks_c])] = 0.20
        lim[:, bt_c == 2] = 0.30
        if ist > 0:
            es = min(ist, T_all)
            lim[:es] = np.where((bt_c[None, :] == 0) & st_mm[:es, cols], 0.05, lim[:es])
        zt_px = np.round(lag_mat(ac_ff, 1) * qf_mm[:T_all, cols] * (1.0 + lim), 2)
        izt = ht_c & np.isfinite(zt_px) & (cl_mm[:T_all, cols] >= zt_px - 0.01)
        tzt = ht_c & np.isfinite(zt_px) & (hi_mm[:T_all, cols] >= zt_px - 0.01)
        df_iz = pd.DataFrame(izt.astype(np.float32))
        for w in (60, 120, 250):
            buf_px[f"px{w}"][:, c0:c1] = sel_rows(df_iz.rolling(w, min_periods=max(5, w // 6)).sum().to_numpy(np.float32)[i16:], out_idx)
        buf_px["px120_ex20"][:, c0:c1] = sel_rows(df_iz.rolling(100, min_periods=20).sum().shift(20).to_numpy(np.float32)[i16:], out_idx)
        buf_px["brk10"][:, c0:c1] = sel_rows(pd.DataFrame((tzt & (~izt)).astype(np.float32)).rolling(10, min_periods=2).sum().to_numpy(np.float32)[i16:], out_idx)
        del ht_c, ac_ff, lim, zt_px, izt, tzt, df_iz

    del ht_mm, cl_mm, op_mm, hi_mm, lo_mm, qf_mm, st_mm, ac_mm, ao_mm, ah_mm, al_mm, amt_mm, turn_mm, r1_mm; gc.collect()

    px120_ex20 = buf_px.pop("px120_ex20"); px250 = buf_px.pop("px250")
    collector.add("d4_px_zt_cnt_60d", "D4_T0_Tape_And_ZTMicro", _m(buf_px.pop("px60")))
    collector.add("d4_px_zt_cnt_120d", "D4_T0_Tape_And_ZTMicro", _m(buf_px.pop("px120")))
    collector.add("d4_px_zt_cnt_250d", "D4_T0_Tape_And_ZTMicro", _m(px250))
    collector.add("d4_px_zt_120_ex20", "D4_T0_Tape_And_ZTMicro", _m(px120_ex20))
    collector.add("d4_px_broken_zt_10d", "D4_T0_Tape_And_ZTMicro", _m(buf_px.pop("brk10")))
    collector.add("d4_px_broken_zt_t0", "D4_T0_Tape_And_ZTMicro", _m(brk_t0))
    rk_px120 = cs_rank_pct(px120_ex20, trad_e)
    collector.add("d4_zt_gene_x_dd120", "D4_T0_Tape_And_ZTMicro", _m(rk_px120 * d1c["dd120_raw"]))
    collector.add("d4_zt_gene_x_t0_spk", "D4_T0_Tape_And_ZTMicro", _m(rk_px120 * d2c["rk_spk20"]))
    collector.add("d4_px_zt_gene_x_dd60", "D4_T0_Tape_And_ZTMicro", _m(cs_rank_pct(px250, trad_e) * d1c["rk_dd60"]))
    del buf_px, brk_t0, px120_ex20, px250, rk_px120; gc.collect()

    # Pass 4C: Ultra-light ZT micro-tape (`zt_micro_tape_5y_pit.db?mode=ro`) using direct mmap lookup
    fmv_mm = np.load(W2B_RAW / "float_mv_yi.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    db_uri = f"file:{DATA_DIR / 'zt_micro_tape_5y_pit.db'}?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)
    df_zt = pd.read_sql_query(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, board_count, open_board_count "
        "FROM zt_micro_tape WHERE trade_date <= ?", conn, params=(ctx["cutoff"],),
    )
    conn.close()

    d_ev_i, c6_j = ctx["d_ev_to_i"], ctx["c6_to_j"]
    i21 = int(np.searchsorted(dates_ev, "2021-01-04"))
    db_av_full = np.zeros((T_ev, 1), dtype=bool)
    if i21 < T_ev: db_av_full[i21:, 0] = True
    db_av = sel_rows(db_av_full, out_idx)

    # Store sparse ZT events as compact vectors (< 3 MB total!) instead of 7 x 62 MB matrices!
    ev_ti, ev_cj, ev_es, ev_sfmv, ev_samt, ev_oc, ev_bc, ev_cs = [], [], [], [], [], [], [], []
    for r in df_zt.itertuples(index=False):
        ti = d_ev_i.get(str(r.trade_date)[:10]); cj = c6_j.get(str(r.sec_code).zfill(6))
        if ti is None or cj is None: continue
        st = r.first_seal_time; mins = 240.0
        if st and len(st) >= 5:
            try:
                hh, mm = int(st[:2]), int(st[3:5])
                mins = float(np.clip((hh * 60 + mm) - 570 - (90 if hh >= 13 else 0), 0.0, 240.0))
            except Exception: pass
        es_v = 1.0 / (1.0 + mins / 30.0)
        sa = float(r.seal_amount) if pd.notna(r.seal_amount) else 0.0
        fv = float(fmv_mm[i16 + ti, ck[cj]]); av = float(amt_mm[i16 + ti, ck[cj]])
        sf_v = float(np.clip(sa / (fv * 1e8), 0.0, 0.5)) if (np.isfinite(fv) and fv > 0) else np.nan
        sa_v = float(np.clip(sa / av, 0.0, 10.0)) if (np.isfinite(av) and av > 0) else np.nan
        oc_v = float(r.open_board_count) if pd.notna(r.open_board_count) else 0.0
        bc_v = float(r.board_count) if pd.notna(r.board_count) else 1.0
        cs_v = (1.0 if oc_v == 0 else 0.0) * float(np.log1p(max(sa, 0.0) / 1e7))
        ev_ti.append(ti); ev_cj.append(cj); ev_es.append(es_v); ev_sfmv.append(sf_v)
        ev_samt.append(sa_v); ev_oc.append(oc_v); ev_bc.append(bc_v); ev_cs.append(cs_v)
    del df_zt, fmv_mm, amt_mm, amt_e; gc.collect()

    ev_ti = np.array(ev_ti, dtype=np.int32); ev_cj = np.array(ev_cj, dtype=np.int32)
    ev_es = np.array(ev_es, dtype=np.float32); ev_sfmv = np.array(ev_sfmv, dtype=np.float32)
    ev_samt = np.array(ev_samt, dtype=np.float32); ev_oc = np.array(ev_oc, dtype=np.float32)
    ev_bc = np.array(ev_bc, dtype=np.float32); ev_cs = np.array(ev_cs, dtype=np.float32)

    def _scatter(vals, fill_val=0.0):
        arr = np.full((T_ev, N), fill_val, dtype=np.float32)
        if len(ev_ti): arr[ev_ti, ev_cj] = vals
        return arr

    # T0 scatter -> immediately slice out_idx (tiny!)
    early_s_o = sel_rows(_scatter(ev_es, np.nan), out_idx).copy()
    clean_s_o = sel_rows(_scatter(ev_cs, np.nan), out_idx).copy()
    sfmv_o = sel_rows(_scatter(ev_sfmv, np.nan), out_idx).copy()
    samt_o = sel_rows(_scatter(ev_samt, np.nan), out_idx).copy()
    oc_o = sel_rows(_scatter(ev_oc, np.nan), out_idx).copy()
    bc_o = sel_rows(_scatter(ev_bc, np.nan), out_idx).copy()

    es_all = np.where(db_av, np.nan_to_num(early_s_o, nan=0.0), np.nan).astype(np.float32)
    cs_all = np.where(db_av, np.nan_to_num(clean_s_o, nan=0.0), np.nan).astype(np.float32)
    collector.add("d4_zt_t0_early_seal_all", "D4_T0_Tape_And_ZTMicro", _m(es_all))
    collector.add("d4_zt_t0_early_seal_cond", "D4_T0_Tape_And_ZTMicro", _m(np.where(db_av, early_s_o, np.nan)))
    collector.add("d4_zt_t0_seal_fmv_all", "D4_T0_Tape_And_ZTMicro", _m(np.where(db_av, np.nan_to_num(sfmv_o, nan=0.0), np.nan)))
    collector.add("d4_zt_t0_seal_fmv_cond", "D4_T0_Tape_And_ZTMicro", _m(np.where(db_av, sfmv_o, np.nan)))
    collector.add("d4_zt_t0_seal_amt_all", "D4_T0_Tape_And_ZTMicro", _m(np.where(db_av, np.nan_to_num(samt_o, nan=0.0), np.nan)))
    collector.add("d4_zt_t0_clean_seal_all", "D4_T0_Tape_And_ZTMicro", _m(cs_all))
    collector.add("d4_zt_t0_first_board_all", "D4_T0_Tape_And_ZTMicro", _m(np.where(db_av, np.where(bc_o == 1, 1.0, 0.0), np.nan)))
    collector.add("d4_zt_t0_neg_open_cond", "D4_T0_Tape_And_ZTMicro", _m(np.where(db_av, -oc_o, np.nan)))
    collector.add("d4_zt_t0_neg_board_cnt", "D4_T0_Tape_And_ZTMicro", _m(np.where(db_av, -np.nan_to_num(bc_o, nan=0.0), np.nan)))
    collector.add("d4_zt_t0_early_clean_score", "D4_T0_Tape_And_ZTMicro", _m(es_all * cs_all))
    collector.add("d4_zt_t0_x_prev_ldr", "D4_T0_Tape_And_ZTMicro", _m(es_all * d1c["rk_mr40_250"]))
    del es_all, cs_all, early_s_o, clean_s_o, sfmv_o, samt_o, oc_o, bc_o; gc.collect()

    # Rolling ZT DB stats ONE sparse scatter at a time!
    is_hit = _scatter(np.ones(len(ev_ti), dtype=np.float32), 0.0)
    cnt60 = np.where(db_av, sel_rows(rolling_sum(is_hit, 60, min_p=1), out_idx), np.nan).astype(np.float32)
    cnt120 = np.where(db_av, sel_rows(rolling_sum(is_hit, 120, min_p=1), out_idx), np.nan).astype(np.float32)
    cnt250 = np.where(db_av, sel_rows(rolling_sum(is_hit, 250, min_p=1), out_idx), np.nan).astype(np.float32)
    del is_hit
    collector.add("d4_zt_db_cnt_60d", "D4_T0_Tape_And_ZTMicro", _m(cnt60))
    collector.add("d4_zt_db_cnt_120d", "D4_T0_Tape_And_ZTMicro", _m(cnt120))
    collector.add("d4_zt_db_cnt_250d", "D4_T0_Tape_And_ZTMicro", _m(cnt250))

    s_cnt120 = np.maximum(cnt120, 1.0)
    hit_early = _scatter(np.nan_to_num(ev_es, nan=0.0), 0.0)
    collector.add("d4_zt_db_early_rate_120d", "D4_T0_Tape_And_ZTMicro", _m(np.where(db_av & (cnt120 >= 1), sel_rows(rolling_sum(hit_early, 120, min_p=1), out_idx) / s_cnt120, np.where(db_av, 0.0, np.nan))))
    es250 = np.where(db_av, sel_rows(rolling_sum(hit_early, 250, min_p=1), out_idx), np.nan).astype(np.float32)
    del hit_early
    collector.add("d4_zt_db_early_score_250d", "D4_T0_Tape_And_ZTMicro", _m(es250))
    collector.add("d4_zt_early_x_20cm", "D4_T0_Tape_And_ZTMicro", _m(es250 * is_20_f))
    del es250

    hit_clean = _scatter((ev_oc == 0).astype(np.float32), 0.0)
    collector.add("d4_zt_db_clean_rate_120d", "D4_T0_Tape_And_ZTMicro", _m(np.where(db_av & (cnt120 >= 1), sel_rows(rolling_sum(hit_clean, 120, min_p=1), out_idx) / s_cnt120, np.where(db_av, 0.0, np.nan))))
    del hit_clean

    hit_first = _scatter((ev_bc == 1).astype(np.float32), 0.0)
    collector.add("d4_zt_db_first_share_120d", "D4_T0_Tape_And_ZTMicro", _m(np.where(db_av & (cnt120 >= 1), sel_rows(rolling_sum(hit_first, 120, min_p=1), out_idx) / s_cnt120, np.where(db_av, 0.0, np.nan))))
    del hit_first

    hit_sfmv = _scatter(np.nan_to_num(ev_sfmv, nan=0.0), 0.0)
    avg_sfmv = np.where(db_av & (cnt120 >= 1), sel_rows(rolling_sum(hit_sfmv, 120, min_p=1), out_idx) / s_cnt120, np.where(db_av, 0.0, np.nan)).astype(np.float32)
    del hit_sfmv
    collector.add("d4_zt_db_avg_seal_fmv_120d", "D4_T0_Tape_And_ZTMicro", _m(avg_sfmv))
    fc = d2c["fund_cnt_e"]
    collector.add("d4_zt_seal_x_light_chip", "D4_T0_Tape_And_ZTMicro", _m(avg_sfmv * np.where(np.isfinite(fc), ((fc > 0) & (fc <= 25)).astype(np.float32), np.nan)))
    del avg_sfmv, cnt60, cnt120, cnt250, s_cnt120, db_av_full, ev_ti, ev_cj, ev_es, ev_sfmv, ev_samt, ev_oc, ev_bc, ev_cs
    gc.collect()
    check_mem("Part1_Domain4")


def generate_part1(ctx: dict, collector: FactorCollector, out_idx: np.ndarray | None = None,
                   stage: str = "all", deps_dir: Path | None = None) -> None:
    t0 = time.time()
    if stage == "all":
        sw2_e, unk2, l2n = _compute_sw_l2(ctx, out_idx)
        core = _compute_core_light(ctx, out_idx)
        d1c = _build_domain1(ctx, collector, core, sw2_e, unk2, out_idx)
        d2c = _build_domain2(ctx, collector, core, d1c, sw2_e, unk2, l2n, out_idx)
        del sw2_e; gc.collect()
        _build_domain3(ctx, collector, core, d1c, d2c, out_idx)
        _build_domain4(ctx, collector, core, d1c, d2c, out_idx)
    elif stage == "1":
        assert deps_dir is not None
        deps_dir.mkdir(parents=True, exist_ok=True)
        sw2_e, unk2, l2n = _compute_sw_l2(ctx, out_idx)
        core = _compute_core_light(ctx, out_idx)
        d1c = _build_domain1(ctx, collector, core, sw2_e, unk2, out_idx)
        d2c = _build_domain2(ctx, collector, core, d1c, sw2_e, unk2, l2n, out_idx)
        for k in ("ht_e", "trad_e", "is_zt_e"): np.save(deps_dir / f"core_{k}.npy", core[k])
        for k in ("rk_mr40_250", "rk_dd60", "dd120_raw", "amt_spk20_e"): np.save(deps_dir / f"d1_{k}.npy", d1c[k])
        for k in ("is_light", "fund_cnt_e", "rk_spk20"): np.save(deps_dir / f"d2_{k}.npy", d2c[k])
    elif stage in ("2", "3"):
        assert deps_dir is not None
        core = {k: np.load(deps_dir / f"core_{k}.npy") for k in ("ht_e", "trad_e", "is_zt_e")}
        d1c = {k: np.load(deps_dir / f"d1_{k}.npy") for k in ("rk_mr40_250", "rk_dd60", "dd120_raw", "amt_spk20_e")}
        d2c = {k: np.load(deps_dir / f"d2_{k}.npy") for k in ("is_light", "fund_cnt_e", "rk_spk20")}
        if stage == "2":
            _build_domain3(ctx, collector, core, d1c, d2c, out_idx)
        else:
            _build_domain4(ctx, collector, core, d1c, d2c, out_idx)
    print(f"[Part1 DONE stage={stage}] Built {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", default="slice", choices=["slice", "cache_selected"])
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--stage", default="all", choices=["all", "1", "2", "3"])
    ap.add_argument("--deps-dir", default="")
    ap.add_argument("--t-start", type=int, default=-1)
    ap.add_argument("--t-end", type=int, default=-1)
    args = ap.parse_args()

    cutoff = args.cutoff.strip() or None
    ctx = load_grid_context(cutoff=cutoff)

    if args.mode == "slice":
        base = np.load(W2A_DIR / "w2a_eval_base.npz")
        u_dates = [str(d) for d in base["union_dates"]]
        if cutoff is not None:
            u_dates = [d for d in u_dates if d <= cutoff]
        ev_idxs = np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
        out_dir = Path(args.out_dir) if args.out_dir else TMP_SLICE_DIR
    else:
        if args.t_start >= 0:
            t0_i = max(0, args.t_start)
            t1_i = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
            ev_idxs = np.arange(t0_i, t1_i, dtype=np.int32)
        else:
            ev_idxs = None
        out_dir = Path(args.out_dir)

    keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
    deps_dir = Path(args.deps_dir) if args.deps_dir else None
    collector = FactorCollector(mode=args.mode, out_dir=out_dir, eval_ev_indices=ev_idxs, keep_names=keep_names)
    generate_part1(ctx, collector, out_idx=ev_idxs, stage=args.stage, deps_dir=deps_dir)
    if args.mode == "slice" and cutoff is None and args.stage == "all":
        with open(W2A_DIR / "_part1_manifest.json", "w", encoding="utf-8") as f:
            json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

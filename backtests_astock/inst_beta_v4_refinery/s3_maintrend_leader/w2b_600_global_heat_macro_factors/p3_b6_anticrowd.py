#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p3_b6_anticrowd.py
Domain 6 (`B6_AntiCrowding_Blowoff_Shield`, 66 factors):
  - Tier 1 (`FULL_10Y_2016_2026`, 38 factors):
    * Top50 PM consensus (`prev_year_top50_pit`, `pit_avail_date <= T-1`): 3-5 PM sweet zone vs >=8 crowding retreat
    * All mutual fund holdings (`a_fund_holdings_pit_2015_2026`, `<= T-1`): institutional accumulation vs >50 hugging
    * Margin leverage crowding (`a_margin_pit_2015_2026`, `pit_avail_date <= T`): 250d margin pct bell vs >90% squeeze
    * Chip lockup & blowoff shields: uptrend shrink-vol consolidation vs high-pos giant-vol upper-shadow distribution
  - Tier 2 (`ALT_5Y_2021_2026`, 28 factors, 2016-2020 strictly NaN):
    * Xueqiu & Guba social heat (`xueqiu_guba_5y_pit.db`): STRICTLY `created_time_str / pub_time <= T 15:00`
      (NEVER `d1_date`!), 20d/60d rolling percentiles & cross-sectional relative buzz against retail euphoria!
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2b_common import (
    DATA_DIR,
    PM_DIR,
    RAW_CACHE_FULL,
    S3_W2B_DIR,
    TMP_SLICE_DIR,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    load_arr,
    load_raw_ctx,
    map_pub_dt_to_idx,
    rolling_mean,
    rolling_rank_pct,
    rolling_sum,
    sqlite_ro,
    within_group_rank_pct,
)

EUPHORIA_RE = re.compile(r"涨停|连板|起飞|牛市|翻倍|暴涨|爆发|龙头|冲冲冲|满仓|全仓|梭哈|发财|主力抢筹|必涨|封板|十倍")


def _ffill_event_table(
    dates_ev: np.ndarray,
    c6_map: dict[str, int],
    df: pd.DataFrame,
    code_col: str,
    date_col: str,
    val_cols: list[str],
    cutoff: str,
    strict_t_minus_1: bool = True,
) -> dict[str, np.ndarray]:
    T_ev = len(dates_ev)
    N = len(c6_map)
    d_sub = df[df[date_col].astype(str).str.slice(0, 10) <= cutoff].copy()
    d_sub["d_str"] = d_sub[date_col].astype(str).str.slice(0, 10)
    d_sub["ji"] = d_sub[code_col].astype(str).str.zfill(6).map(c6_map).fillna(-1).astype(np.int32)
    d_sub = d_sub[d_sub["ji"] >= 0].copy()
    side = "right" if strict_t_minus_1 else "left"
    d_sub["ti"] = np.searchsorted(dates_ev, d_sub["d_str"].to_numpy(dtype=str), side=side).astype(np.int32)
    d_sub = d_sub.sort_values(["ji", "ti"])

    out = {c: np.full((T_ev, N), np.nan, dtype=np.float32) for c in val_cols}
    for j_val, grp in d_sub.groupby("ji", sort=False):
        j = int(j_val)
        grp_u = grp.drop_duplicates("ti", keep="last")
        ts = grp_u["ti"].to_numpy(np.int32)
        for idx_r in range(len(ts)):
            t0_r = int(ts[idx_r])
            t1_r = int(ts[idx_r + 1]) if idx_r + 1 < len(ts) else T_ev
            t0_c = max(0, t0_r)
            t1_c = min(T_ev, t1_r)
            if t0_c >= t1_c:
                continue
            for c in val_cols:
                v = grp_u[c].iloc[idx_r]
                if pd.notna(v) and np.isfinite(float(v)):
                    out[c][t0_c:t1_c, j] = float(v)
    return out


def _build_pm_and_fund_slices(ctx: dict, req_idx: np.ndarray) -> dict[str, np.ndarray]:
    dates_ev, c6_map, cutoff = ctx["dates_ev"], ctx["c6_to_j"], str(ctx["cutoff"])

    df_pm = pd.read_parquet(PM_DIR / "top50_pm_quarterly_consensus_2016_2026.parquet")
    df_pm = df_pm[df_pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm_cols = ["n_top_pm_hold", "n_top_pm_new_entry", "n_top_pm_heavy_add", "sum_nav_weight", "sum_weight_chg_pp"]
    pm_full = _ffill_event_table(dates_ev, c6_map, df_pm, "stock_code", "pit_avail_date", pm_cols, cutoff, strict_t_minus_1=True)
    res = {f"pm_{k}": pm_full[k][req_idx] for k in pm_cols}
    del df_pm, pm_full
    gc.collect()

    df_fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "pit_avail_date", "fund_cnt", "hold_pct_float", "fund_cnt_qoq", "hold_pct_float_qoq", "new_inst_entry"],
    )
    fh_cols = ["fund_cnt", "hold_pct_float", "fund_cnt_qoq", "hold_pct_float_qoq", "new_inst_entry"]
    fh_full = _ffill_event_table(dates_ev, c6_map, df_fh, "code", "pit_avail_date", fh_cols, cutoff, strict_t_minus_1=True)
    for k in fh_cols:
        res[f"fh_{k}"] = fh_full[k][req_idx]
    del df_fh, fh_full
    gc.collect()
    return res


def _build_margin_slices(ctx: dict, req_idx: np.ndarray) -> dict[str, np.ndarray]:
    dates_ev, c6_map, cutoff = ctx["dates_ev"], ctx["c6_to_j"], str(ctx["cutoff"])
    T_ev, N = ctx["T_ev"], ctx["N"]
    d_ev_map = ctx["d_ev_to_i"]

    rzye = np.full((T_ev, N), np.nan, dtype=np.float32)
    rzjme = np.full((T_ev, N), np.nan, dtype=np.float32)
    rzrq = np.full((T_ev, N), np.nan, dtype=np.float32)

    pf = pq.ParquetFile(DATA_DIR / "a_margin_pit_2015_2026.parquet")
    for b in pf.iter_batches(batch_size=80_000, columns=["pit_avail_date", "code", "rzye", "rzjme", "rzrqye"]):
        df = b.to_pandas()
        df["d"] = df["pit_avail_date"].astype(str).str.slice(0, 10)
        df = df[(df["d"] >= "2016-01-01") & (df["d"] <= cutoff)]
        if df.empty:
            continue
        ti = df["d"].map(d_ev_map).fillna(-1).to_numpy(np.int32)
        ji = df["code"].astype(str).str.zfill(6).map(c6_map).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (ji >= 0)
        if not ok.any():
            continue
        t_o, j_o = ti[ok], ji[ok]
        rzye[t_o, j_o] = (df["rzye"].iloc[ok].to_numpy(np.float32) / 1e8).astype(np.float32)
        rzjme[t_o, j_o] = (df["rzjme"].iloc[ok].to_numpy(np.float32) / 1e8).astype(np.float32)
        rzrq[t_o, j_o] = (df["rzrqye"].iloc[ok].to_numpy(np.float32) / 1e8).astype(np.float32)
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    rz_ma60 = rolling_mean(rzye, 60, min_p=20)[req_idx]
    rz_pct250 = rolling_rank_pct(rzye, 250, min_p=40)[req_idx]
    rz_now = rzye[req_idx]
    rzrq_now = rzrq[req_idx]
    del rzye, rzrq
    gc.collect()
    rz_net5 = rolling_sum(np.nan_to_num(rzjme, nan=0.0), 5, min_p=1)[req_idx]
    rz_net20 = rolling_sum(np.nan_to_num(rzjme, nan=0.0), 20, min_p=1)[req_idx]
    del rzjme
    gc.collect()
    return {
        "rz_now": rz_now, "rzrq_now": rzrq_now, "rz_ma60": rz_ma60,
        "rz_pct250": rz_pct250, "rz_net5": rz_net5, "rz_net20": rz_net20,
    }


def _build_social_slices(ctx: dict, req_idx: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Strictly PIT `created_time_str / pub_time <= T 15:00` (NEVER d1_date!) sliced immediately to req_idx."""
    cutoff = str(ctx["cutoff"])
    dates_ev = ctx["dates_ev"]
    i21 = ctx["i21_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    c6_map = ctx["c6_to_j"]

    buf_i0 = max(0, i21 - 260)
    dates_buf = dates_ev[buf_i0:]
    T_buf = len(dates_buf)
    sl_21 = i21 - buf_i0
    cut_ts = f"{cutoff} 15:00:00"

    M = len(req_idx)
    mask21 = req_idx >= i21
    rel_idx = req_idx[mask21] - i21
    out: dict[str, np.ndarray] = {k: np.full((M, N), np.nan, dtype=np.float32) for k in (
        "xq_5", "xq_20", "xq_60", "xq_pct250", "gb_5", "gb_20", "gb_60", "gb_pct250", "gb_euph5", "gb_euph20"
    )}
    if not mask21.any():
        return mask21, out

    xq_d = np.zeros((T_buf, N), dtype=np.float32)
    conn = sqlite_ro(DATA_DIR / "xueqiu_guba_5y_pit.db")
    cur_x = conn.execute(
        "SELECT symbol, created_time_str FROM xueqiu_posts "
        "WHERE created_time_str >= '2019-11-01 00:00:00' AND created_time_str <= ?",
        (cut_ts,),
    )
    rows = cur_x.fetchmany(10000)
    while rows:
        pdts = np.array([r[1] or "" for r in rows], dtype=object)
        bis = map_pub_dt_to_idx(pdts, dates_buf, "15:00:00")
        for i, (sym, _ts) in enumerate(rows):
            bi = int(bis[i])
            if 0 <= bi < T_buf:
                cj = c6_map.get(str(sym or "")[-6:].zfill(6))
                if cj is not None:
                    xq_d[bi, cj] += 1.0
        rows = cur_x.fetchmany(10000)

    xq_active = (pd.Series(xq_d.sum(axis=1)).rolling(5, min_periods=1).sum().to_numpy() >= 5.0)[sl_21:][rel_idx]
    xq_5 = rolling_sum(xq_d, 5, min_p=1)[sl_21:][rel_idx]
    xq_20_full = rolling_sum(xq_d, 20, min_p=1)
    xq_20 = xq_20_full[sl_21:][rel_idx]
    xq_pct250 = rolling_rank_pct(xq_20_full, 250, min_p=30)[sl_21:][rel_idx]
    del xq_20_full
    xq_60 = rolling_sum(xq_d, 60, min_p=1)[sl_21:][rel_idx]
    del xq_d
    for arr in (xq_5, xq_20, xq_60, xq_pct250):
        arr[~xq_active] = np.nan
    out["xq_5"][mask21], out["xq_20"][mask21], out["xq_60"][mask21], out["xq_pct250"][mask21] = xq_5, xq_20, xq_60, xq_pct250
    del xq_5, xq_20, xq_60, xq_pct250
    gc.collect()

    gb_d = np.zeros((T_buf, N), dtype=np.float32)
    gb_euph_d = np.zeros((T_buf, N), dtype=np.float32)
    cur_g = conn.execute(
        "SELECT sec_code, pub_time, title FROM guba_posts "
        "WHERE pub_time >= '2019-11-01 00:00:00' AND pub_time <= ?",
        (cut_ts,),
    )
    rows = cur_g.fetchmany(25000)
    while rows:
        pdts = np.array([r[1] or "" for r in rows], dtype=object)
        bis = map_pub_dt_to_idx(pdts, dates_buf, "15:00:00")
        for i, (sc, _ts, title) in enumerate(rows):
            bi = int(bis[i])
            if 0 <= bi < T_buf:
                cj = c6_map.get(str(sc or "").zfill(6))
                if cj is not None:
                    gb_d[bi, cj] += 1.0
                    if title and EUPHORIA_RE.search(str(title)):
                        gb_euph_d[bi, cj] += 1.0
        rows = cur_g.fetchmany(25000)
    conn.close()

    gb_active = (pd.Series(gb_d.sum(axis=1)).rolling(5, min_periods=1).sum().to_numpy() >= 20.0)[sl_21:][rel_idx]
    gb_5 = rolling_sum(gb_d, 5, min_p=1)[sl_21:][rel_idx]
    gb_20_full = rolling_sum(gb_d, 20, min_p=1)
    gb_20 = gb_20_full[sl_21:][rel_idx]
    gb_pct250 = rolling_rank_pct(gb_20_full, 250, min_p=30)[sl_21:][rel_idx]
    del gb_20_full
    gb_60 = rolling_sum(gb_d, 60, min_p=1)[sl_21:][rel_idx]
    del gb_d
    gb_euph5 = rolling_sum(gb_euph_d, 5, min_p=1)[sl_21:][rel_idx]
    gb_euph20 = rolling_sum(gb_euph_d, 20, min_p=1)[sl_21:][rel_idx]
    del gb_euph_d
    for arr in (gb_5, gb_20, gb_60, gb_pct250, gb_euph5, gb_euph20):
        arr[~gb_active] = np.nan
    out["gb_5"][mask21], out["gb_20"][mask21], out["gb_60"][mask21], out["gb_pct250"][mask21] = gb_5, gb_20, gb_60, gb_pct250
    out["gb_euph5"][mask21], out["gb_euph20"][mask21] = gb_euph5, gb_euph20
    del gb_5, gb_20, gb_60, gb_pct250, gb_euph5, gb_euph20
    gc.collect()
    return mask21, out


def build_domain6_anticrowd(
    ctx: dict,
    collector: FactorCollector,
    req_idx: np.ndarray,
) -> None:
    t0 = time.time()
    T_ev, i21 = ctx["T_ev"], ctx["i21_ev"]
    M = len(req_idx)
    print(f"[S3-W2B-B6] Building Domain 6 (B6_AntiCrowding_Blowoff_Shield, 66 factors, M={M})...", flush=True)

    ht = load_arr(ctx, "has_trade", out_idx=req_idx) > 0
    is_st = load_arr(ctx, "is_st", out_idx=req_idx) > 0
    dl = load_arr(ctx, "days_listed", out_idx=req_idx) >= 60
    rc = load_arr(ctx, "raw_close", out_idx=req_idx)
    a20 = load_arr(ctx, "amt20_yi", out_idx=req_idx)
    trad = ht & (~is_st) & dl & (rc >= 1.2) & np.isfinite(a20) & (a20 >= 2.0)
    del ht, is_st, dl, rc

    sw2 = load_arr(ctx, "sw2_id", out_idx=req_idx).astype(np.int32)
    fmv = load_arr(ctx, "float_mv_yi", out_idx=req_idx)
    ac = load_arr(ctx, "adj_close", out_idx=req_idx)
    ma20 = load_arr(ctx, "ma20", out_idx=req_idx)
    ma60 = load_arr(ctx, "ma60", out_idx=req_idx)
    p120 = load_arr(ctx, "pos_120d", out_idx=req_idx)
    p250 = load_arr(ctx, "pos_250d", out_idx=req_idx)
    dhi120 = load_arr(ctx, "dist_high_120d", out_idx=req_idx)
    r5 = load_arr(ctx, "ret_5d", out_idx=req_idx)
    r20 = load_arr(ctx, "ret_20d", out_idx=req_idx)
    r60 = load_arr(ctx, "ret_60d", out_idx=req_idx)
    amtr = load_arr(ctx, "amt_ratio_20d", out_idx=req_idx)
    a5v20 = load_arr(ctx, "amt5_vs_amt20", out_idx=req_idx)
    trn20 = load_arr(ctx, "turn_20d", out_idx=req_idx)
    trn60 = load_arr(ctx, "turn_60d", out_idx=req_idx)
    vol60 = load_arr(ctx, "vol_60d", out_idx=req_idx)
    upsh = load_arr(ctx, "upper_shadow_5d", out_idx=req_idx)
    wash = load_arr(ctx, "washout_dn_up_10d", out_idx=req_idx)

    bull_20_60 = np.where(trad & np.isfinite(ma20) & np.isfinite(ma60) & (ma20 > ma60) & (ac > ma60), 1.0, 0.0).astype(np.float32)
    del ac, ma20, ma60

    low_120 = np.clip(1.0 - p120, 0.0, 1.0).astype(np.float32)
    rk_low_vol = np.nan_to_num(1.0 - cs_rank_pct(vol60, trad), nan=0.5).astype(np.float32)
    rk_low_trn = np.nan_to_num(1.0 - cs_rank_pct(trn20, trad), nan=0.5).astype(np.float32)
    rk_shrink = np.nan_to_num(1.0 - cs_rank_pct(a5v20, trad), nan=0.5).astype(np.float32)
    rk_wash = np.nan_to_num(cs_rank_pct(1.0 / np.clip(wash, 0.2, 5.0), trad), nan=0.5).astype(np.float32)
    rk_clean_k = np.nan_to_num(1.0 - cs_rank_pct(upsh, trad), nan=0.5).astype(np.float32)
    rk_r60 = np.nan_to_num(cs_rank_pct(r60, trad), nan=0.5).astype(np.float32)
    rk_dhi120 = np.nan_to_num(cs_rank_pct(dhi120, trad), nan=0.5).astype(np.float32)
    rk_r60_in = np.nan_to_num(within_group_rank_pct(r60, sw2, trad, unk_id=-1), nan=0.5).astype(np.float32)
    rk_trn_in = np.nan_to_num(1.0 - within_group_rank_pct(trn20, sw2, trad, unk_id=-1), nan=0.5).astype(np.float32)

    def _emit10(nm: str, raw_mat: np.ndarray, desc: str) -> None:
        arr = np.where(trad, raw_mat, np.nan).astype(np.float32)
        collector.add(nm, "B6_AntiCrowding_Blowoff_Shield", arr, desc=desc, coverage_tier="FULL_10Y_2016_2026", coverage_start_date="2016-01-04")

    # =========================================================================
    # Part 1 (38 factors, FULL_10Y_2016_2026): PM/Fund Crowding + Margin + Chip Lockup
    # =========================================================================
    pf_d = _build_pm_and_fund_slices(ctx, req_idx)
    pm_cnt = np.nan_to_num(pf_d["pm_n_top_pm_hold"], nan=0.0)
    pm_new = np.nan_to_num(pf_d["pm_n_top_pm_new_entry"], nan=0.0)
    pm_add = np.nan_to_num(pf_d["pm_n_top_pm_heavy_add"], nan=0.0)
    pm_wt = np.nan_to_num(pf_d["pm_sum_nav_weight"], nan=0.0)
    pm_chg = np.nan_to_num(pf_d["pm_sum_weight_chg_pp"], nan=0.0)

    fh_cnt = np.nan_to_num(pf_d["fh_fund_cnt"], nan=0.0)
    fh_pct = np.nan_to_num(pf_d["fh_hold_pct_float"], nan=0.0)
    fh_cq = np.nan_to_num(pf_d["fh_fund_cnt_qoq"], nan=0.0)
    fh_pq = np.nan_to_num(pf_d["fh_hold_pct_float_qoq"], nan=0.0)
    fh_new = np.nan_to_num(pf_d["fh_new_inst_entry"], nan=0.0)

    pm_sweet = np.exp(-0.5 * ((pm_cnt - 4.0) / 1.8) ** 2).astype(np.float32) * (pm_cnt > 0).astype(np.float32)
    pm_zone_3_5 = ((pm_cnt >= 3) & (pm_cnt <= 5)).astype(np.float32)
    fh_sweet = np.exp(-0.5 * ((np.log1p(fh_cnt) - 2.3) / 1.0) ** 2).astype(np.float32) * (fh_cnt > 0).astype(np.float32)

    _emit10("b6_s01_pm_cnt_3_5_sweet_bell", pm_sweet, "Top50 PM holder count inverted-U sweet zone (center=4, 3-5 sweet)")
    _emit10("b6_s02_pm_zone_3_5_x_lowpos", pm_zone_3_5 * low_120, "Top50 PM 3-5 sweet zone x 120d low-pos")
    _emit10("b6_s03_pm_zone_3_5_x_trend", pm_zone_3_5 * bull_20_60 * rk_r60_in, "Top50 PM 3-5 sweet zone x uptrend intra-SW2 leader")
    _emit10("b6_s04_anti_pm_overcrowd_ge8", -np.maximum(0.0, pm_cnt - 7.0) * (0.5 + np.nan_to_num(p120, nan=0.5)), "Retreat shield: Top50 PM >=8 crowded hug x high-pos")
    _emit10("b6_s05_anti_pm_wt_overcrowd", -np.maximum(0.0, pm_wt - 20.0) * np.clip(-pm_chg, 0.0, 10.0), "Shield: extreme PM weight >20% with net reduction")
    _emit10("b6_s06_pm_fresh_build_uncrowded", (pm_new + pm_add) * (pm_cnt <= 6).astype(np.float32) * low_120, "Top50 PM new entry / heavy add while still <=6 holders")
    _emit10("b6_s07_pm_wt_chg_x_lowcrowd", pm_chg * (pm_cnt <= 6).astype(np.float32) * bull_20_60, "Top50 PM weight increase in uncrowded uptrend")
    _emit10("b6_s08_fh_cnt_sweet_bell", fh_sweet, "All-fund holder count log inverted-U sweet zone (~5-18 funds)")
    _emit10("b6_s09_fh_sweet_x_lowpos", fh_sweet * low_120, "Fund holder sweet zone x 120d low-pos")
    _emit10("b6_s10_fh_sweet_x_qoq_add", fh_sweet * np.clip(fh_cq, 0.0, 30.0), "Fund holder sweet zone x positive QoQ fund addition")
    _emit10("b6_s11_fh_new_inst_entry_low", fh_new * low_120 * (fh_cnt <= 25).astype(np.float32), "New institutional fund entry at uncrowded <=25 funds")
    _emit10("b6_s12_anti_fh_crowd_p95", -(cs_rank_pct(fh_pct, trad) > 0.90).astype(np.float32) * (fh_pq < 0).astype(np.float32), "Shield: top-10% fund ownership start of QoQ trimming")
    _emit10("b6_s13_anti_fh_extreme_pct", -np.maximum(0.0, fh_pct - 15.0) * cs_rank_pct(trn20, trad), "Shield: >15% float held by funds with high turnover")
    _emit10("b6_s14_pm_minus_fh_stealth", pm_sweet * (1.0 - cs_rank_pct(fh_cnt, trad)), "Smart Top50 PM conviction ahead of broad mutual fund hug")

    mg_d = _build_margin_slices(ctx, req_idx)
    rz_rat = (mg_d["rz_now"] / np.maximum(fmv, 1.0)).astype(np.float32)
    rz_acc = ((mg_d["rz_now"] + 0.1) / np.maximum(mg_d["rz_ma60"] + 0.1, 0.1) - 1.0).astype(np.float32)
    rz_net5_amt = (mg_d["rz_net5"] / np.maximum(a20 * 5.0, 0.5)).astype(np.float32)
    rz_net20_amt = (mg_d["rz_net20"] / np.maximum(a20 * 20.0, 1.0)).astype(np.float32)
    rz_pct = np.nan_to_num(mg_d["rz_pct250"], nan=0.5).astype(np.float32)
    rz_bell = np.exp(-0.5 * ((rz_pct - 0.55) / 0.25) ** 2).astype(np.float32) * np.isfinite(mg_d["rz_now"]).astype(np.float32)

    _emit10("b6_s15_margin_pct250_bell", rz_bell, "Margin balance 250d pct inverted-U sweet zone (mu=0.55)")
    _emit10("b6_s16_anti_margin_p90_hi", -(rz_pct > 0.90).astype(np.float32) * np.nan_to_num(p120, nan=0.5), "Leverage crowding shield: margin >90th pct x high stock pos")
    _emit10("b6_s17_anti_margin_mcap_spike", -cs_rank_pct(rz_rat, trad) * (rz_pct > 0.85).astype(np.float32), "Shield: elevated margin/float_mv at 250d high")
    _emit10("b6_s18_margin_bell_x_trend", rz_bell * bull_20_60 * rk_r60_in, "Margin sweet zone x uptrend intra-SW2 leader")
    _emit10("b6_s19_margin_net5_contra_dip", -rz_net5_amt * np.maximum(0.0, -r5), "Anti-leveraged dip chasing vs clean margin reset")
    _emit10("b6_s20_margin_calm_x_brk120", (1.0 - np.clip(rz_acc, -0.5, 1.5)) * rk_dhi120 * bull_20_60, "Low-leverage non-crowded 120d trend breakout")
    _emit10("b6_s21_margin_net20_sweet_low", np.exp(-0.5 * ((np.clip(rz_net20_amt, -0.1, 0.2) - 0.02) / 0.04) ** 2) * low_120, "Modest steady margin inflow at low position")

    # Chip lockup vs high-pos giant-vol blowoff distribution (100% FULL_10Y)
    trn_rat = (trn20 / np.maximum(trn60, 0.05)).astype(np.float32)
    rk_a5v20 = np.nan_to_num(cs_rank_pct(a5v20, trad), nan=0.5).astype(np.float32)
    rk_amtr = np.nan_to_num(cs_rank_pct(amtr, trad), nan=0.5).astype(np.float32)
    rk_upsh = np.nan_to_num(cs_rank_pct(upsh, trad), nan=0.5).astype(np.float32)
    rk_trn_hi = np.nan_to_num(cs_rank_pct(trn20, trad), nan=0.5).astype(np.float32)
    p120_fill = np.nan_to_num(p120, nan=0.5).astype(np.float32)
    p250_fill = np.nan_to_num(p250, nan=0.5).astype(np.float32)

    _emit10("b6_s22_chip_lockup_up_shrink", bull_20_60 * rk_shrink * rk_dhi120, "Chip lockup: uptrend shrink-volume near 120d high")
    _emit10("b6_s23_chip_lockup_consol_dry", (a5v20 < 0.70).astype(np.float32) * (1.0 - np.abs(np.clip(r20, -0.2, 0.3))) * rk_r60, "Extreme volume dry-up consolidation inside 60d leader")
    _emit10("b6_s24_chip_lockup_lowtrn_in_sw2", rk_trn_in * rk_r60_in * bull_20_60, "Intra-SW2 low-turnover locked-up trend leader")
    _emit10("b6_s25_chip_lockup_washout", rk_wash * rk_shrink * (p250_fill >= 0.35).astype(np.float32), "Shrink-vol washout (low down-vol/up-vol) above base")
    _emit10("b6_s26_anti_blowoff_hi_vol_shdw", -(p120_fill * rk_amtr * rk_upsh), "Blowoff shield: high-pos x huge-vol x long upper shadow")
    _emit10("b6_s27_anti_blowoff_trn_spike_hi", -(np.maximum(0.0, trn_rat - 1.3) * np.maximum(0.0, p120_fill - 0.65) * rk_upsh), "Blowoff shield: >1.3x turnover spike + >65% pos + upper shadow")
    _emit10("b6_s28_anti_churn_no_gain", -(rk_trn_hi * (1.0 - rk_r60) * p120_fill), "Stalling high-turnover distribution at high pos")
    _emit10("b6_s29_anti_giant_amt_top", -((amtr >= 2.0).astype(np.float32) * (p250_fill >= 0.80).astype(np.float32) * rk_upsh), "Giant >=2x volume at >=80% 250d top with upper shadow")
    _emit10("b6_s30_clean_advance_lockup", rk_clean_k * rk_low_trn * rk_r60, "Clean candle + low turnover + 60d steady advance")
    _emit10("b6_s31_anti_hi_vol60_trn_crowd", -(cs_rank_pct(vol60, trad) * rk_trn_hi), "Double crowding shield: high vol60 x high turnover")
    _emit10("b6_s32_anti_5d_blowoff_chase", -(np.maximum(0.0, np.nan_to_num(r5, nan=0.0) - 0.10) * rk_upsh * rk_trn_hi), "Short-term >10% 5d blowoff spike with upper shadow")
    _emit10("b6_s33_lockup_trend_vs_crowd", 0.5 * bull_20_60 * rk_low_trn - 0.5 * p120_fill * rk_amtr * rk_upsh, "Net chip lockup score minus high-pos blowoff risk")
    _emit10("b6_s34_stealth_high_breakout", rk_dhi120 * rk_shrink * rk_clean_k, "Breakout to 120d high with shrink volume and clean candles")
    _emit10("b6_s35_anti_crowded_leader_top", -(np.maximum(0.0, p250_fill - 0.75) * cs_rank_pct(pm_cnt + fh_cnt * 0.1, trad) * rk_trn_hi), "Crowded institutional top + high turnover exit alert")
    _emit10("b6_s36_pm_sweet_x_lockup", pm_sweet * rk_shrink * rk_clean_k, "Top50 PM 3-5 sweet zone x locked-up clean price action")
    _emit10("b6_s37_uncrowded_lowvol_trend", rk_low_vol * rk_low_trn * bull_20_60 * rk_r60_in, "Low-vol + low-turn + uptrend intra-SW2 leader")
    _emit10("b6_s38_s3_anticrowd_10y_master", (0.25 * pm_sweet + 0.25 * fh_sweet + 0.25 * rk_shrink * rk_clean_k * bull_20_60 - 0.25 * p120_fill * rk_amtr * rk_upsh).astype(np.float32), "S3 10Y institutional anti-crowding & chip-lockup master")

    del pf_d, mg_d, rz_rat, rz_acc, rz_net5_amt, rz_net20_amt, rz_pct, rz_bell
    gc.collect()

    # =========================================================================
    # Part 2 (28 factors, ALT_5Y_2021_2026): Xueqiu & Guba (<= T 15:00 strictly!)
    # =========================================================================
    mask21, soc_s = _build_social_slices(ctx, req_idx)
    xq5, xq20, xq60, xq_p = soc_s["xq_5"], soc_s["xq_20"], soc_s["xq_60"], soc_s["xq_pct250"]
    gb5, gb20, gb60, gb_p = soc_s["gb_5"], soc_s["gb_20"], soc_s["gb_60"], soc_s["gb_pct250"]
    gbe5, gbe20 = soc_s["gb_euph5"], soc_s["gb_euph20"]
    del soc_s
    gc.collect()

    # Cross-sectional rank ONLY among rows where social feed is active
    rk_xq20 = cs_rank_pct(np.where(xq20 >= 0, np.log1p(xq20), np.nan), trad)
    rk_xq5 = cs_rank_pct(np.where(xq5 >= 0, np.log1p(xq5), np.nan), trad)
    rk_gb20 = cs_rank_pct(np.where(gb20 >= 0, np.log1p(gb20), np.nan), trad)
    rk_gb5 = cs_rank_pct(np.where(gb5 >= 0, np.log1p(gb5), np.nan), trad)
    euph_shr20 = np.where(gb20 > 0, gbe20 / np.maximum(gb20, 1.0), np.where(np.isfinite(gb20), 0.0, np.nan)).astype(np.float32)
    euph_shr5 = np.where(gb5 > 0, gbe5 / np.maximum(gb5, 1.0), np.where(np.isfinite(gb5), 0.0, np.nan)).astype(np.float32)
    xq_surge = np.where(np.isfinite(xq20), np.log1p(xq5 / 5.0) - np.log1p(xq60 / 60.0), np.nan).astype(np.float32)
    gb_surge = np.where(np.isfinite(gb20), np.log1p(gb5 / 5.0) - np.log1p(gb60 / 60.0), np.nan).astype(np.float32)

    def _emit21(nm: str, raw_mat: np.ndarray, desc: str) -> None:
        arr = np.where(trad & mask21[:, None], raw_mat, np.nan).astype(np.float32)
        collector.add(nm, "B6_AntiCrowding_Blowoff_Shield", arr, desc=desc, coverage_tier="ALT_5Y_2021_2026", coverage_start_date="2021-01-04")

    _emit21("b6_s39_anti_xq_20d_cs_rank", -rk_xq20, "Contrarian: low Xueqiu 20d cross-sectional attention")
    _emit21("b6_s40_anti_xq_60d_cs_rank", -cs_rank_pct(np.where(xq60 >= 0, np.log1p(xq60), np.nan), trad), "Contrarian: low Xueqiu 60d cross-sectional attention")
    _emit21("b6_s41_anti_xq_roll250_pct", -(xq_p - 0.5), "Contrarian: Xueqiu 20d own 250d rolling percentile anti-chase")
    _emit21("b6_s42_anti_xq_p90_hi_pos", -(rk_xq20 > 0.90).astype(np.float32) * p120_fill, "Shield: Xueqiu >90th pct crowd frenzy at high stock pos")
    _emit21("b6_s43_anti_xq_5d_surge", -cs_rank_pct(xq_surge, trad), "Shield against Xueqiu 5v60 viral buzz spike")
    _emit21("b6_s44_xq_quiet_trend_leader", (1.0 - np.nan_to_num(rk_xq20, nan=0.5)) * rk_r60 * bull_20_60, "Quiet Xueqiu stealth 60d trend leader")
    _emit21("b6_s45_xq_quiet_in_sw2", (1.0 - np.nan_to_num(rk_xq20, nan=0.5)) * rk_r60_in, "Low Xueqiu attention among intra-SW2 leaders")
    _emit21("b6_s46_xq_sweet_mid_zone", np.exp(-0.5 * ((np.nan_to_num(rk_xq20, nan=0.5) - 0.45) / 0.22) ** 2) * bull_20_60 * (np.isfinite(rk_xq20)).astype(np.float32), "Xueqiu moderate attention sweet zone (p45) x uptrend")
    _emit21("b6_s47_anti_gb_20d_cs_rank", -rk_gb20, "Contrarian: low Guba 20d retail board noise")
    _emit21("b6_s48_anti_gb_60d_cs_rank", -cs_rank_pct(np.where(gb60 >= 0, np.log1p(gb60), np.nan), trad), "Contrarian: low Guba 60d retail board noise")
    _emit21("b6_s49_anti_gb_roll250_pct", -(gb_p - 0.5), "Contrarian: Guba 20d own 250d rolling percentile")
    _emit21("b6_s50_anti_gb_p90_hi_pos", -(rk_gb20 > 0.90).astype(np.float32) * p120_fill, "Shield: Guba >90th pct retail frenzy at high pos")
    _emit21("b6_s51_anti_gb_5d_surge", -cs_rank_pct(gb_surge, trad), "Shield against Guba 5v60 retail sentiment spike")
    _emit21("b6_s52_anti_gb_euphoria_shr20", -cs_rank_pct(euph_shr20, trad), "Shield against Guba 20d euphoria-keyword share")
    _emit21("b6_s53_anti_gb_euphoria_5d_hi", -cs_rank_pct(euph_shr5, trad) * p120_fill, "Shield: Guba 5d euphoria keywords at high pos")
    _emit21("b6_s54_gb_quiet_brk120", (1.0 - np.nan_to_num(rk_gb20, nan=0.5)) * rk_dhi120 * bull_20_60 * np.isfinite(rk_gb20).astype(np.float32), "Low Guba noise 120d trend breakout")
    _emit21("b6_s55_gb_quiet_shrink", (1.0 - np.nan_to_num(rk_gb20, nan=0.5)) * rk_shrink * np.isfinite(rk_gb20).astype(np.float32), "Quiet Guba + volume-dry consolidation")
    _emit21("b6_s56_anti_dual_social_crowd", -(0.5 * np.nan_to_num(rk_xq20, nan=0.5) + 0.5 * np.nan_to_num(rk_gb20, nan=0.5)) * np.where(np.isfinite(rk_xq20) | np.isfinite(rk_gb20), 1.0, np.nan), "Dual Xueqiu+Guba retail crowding rank penalty")
    _emit21("b6_s57_anti_dual_social_p95_top", -((np.nan_to_num(rk_xq20, nan=0.0) > 0.85) & (np.nan_to_num(rk_gb20, nan=0.0) > 0.85)).astype(np.float32) * p120_fill * np.where(np.isfinite(rk_xq20) & np.isfinite(rk_gb20), 1.0, np.nan), "Dual social >85th pct retail climax shield at top")
    _emit21("b6_s58_social_stealth_leader", (1.0 - 0.5 * np.nan_to_num(rk_xq20, nan=0.5) - 0.5 * np.nan_to_num(rk_gb20, nan=0.5)) * rk_r60_in * np.where(np.isfinite(rk_xq20) | np.isfinite(rk_gb20), 1.0, np.nan), "Stealth trend leader ignored by both Xueqiu and Guba")
    _emit21("b6_s59_inst_over_retail_xq_gap", (pm_sweet + fh_sweet) * 0.5 - np.nan_to_num(rk_xq20, nan=0.5) + np.where(np.isfinite(rk_xq20), 0.0, np.nan), "Institutional sweet-zone minus Xueqiu buzz spread")
    _emit21("b6_s60_inst_over_retail_gb_gap", (pm_sweet + fh_sweet) * 0.5 - np.nan_to_num(rk_gb20, nan=0.5) + np.where(np.isfinite(rk_gb20), 0.0, np.nan), "Institutional sweet-zone minus Guba noise spread")
    _emit21("b6_s61_anti_xq_roll_x_trn", -(np.maximum(0.0, xq_p - 0.70) * rk_trn_hi), "Own-history Xueqiu spike >p70 x high turnover")
    _emit21("b6_s62_anti_gb_roll_x_upsh", -(np.maximum(0.0, gb_p - 0.70) * rk_upsh), "Own-history Guba spike >p70 x upper-shadow distribution")
    _emit21("b6_s63_anti_euph_x_vol_surge", -(np.nan_to_num(euph_shr5, nan=0.0) * rk_amtr * p120_fill) + np.where(np.isfinite(euph_shr5), 0.0, np.nan), "Guba euphoria x volume surge at high pos shield")
    _emit21("b6_s64_xq_minus_gb_quality", (np.nan_to_num(rk_xq20, nan=0.5) - np.nan_to_num(rk_gb20, nan=0.5)) * rk_low_vol * np.where(np.isfinite(rk_xq20) & np.isfinite(rk_gb20), 1.0, np.nan), "Xueqiu-over-Guba institutional/retail mix x low vol")
    _emit21("b6_s65_gb_quiet_lowpos_rev", (1.0 - np.nan_to_num(rk_gb20, nan=0.5)) * low_120 * rk_wash * np.where(np.isfinite(rk_gb20), 1.0, np.nan), "Dead Guba board + low-pos washout absorption")
    _emit21("b6_s66_s3_social_anticrowd_5y", ((1.0 - 0.5 * np.nan_to_num(rk_xq20, nan=0.5) - 0.5 * np.nan_to_num(rk_gb20, nan=0.5)) * 0.4 + rk_shrink * rk_clean_k * 0.3 + rk_low_vol * 0.3) * np.where(np.isfinite(rk_xq20) | np.isfinite(rk_gb20), 1.0, np.nan), "S3 5Y social anti-crowding & quiet trend composite")

    del trad, sw2, fmv, p120, p250, dhi120, r5, r20, r60, amtr, a5v20, trn20, trn60, vol60, upsh, wash
    gc.collect()
    check_mem("b6_anticrowd_done")
    print(f"[S3-W2B-B6] Done 66 factors in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--raw-dir", default=str(RAW_CACHE_FULL))
    ap.add_argument("--eval-npz", default=str(S3_W2B_DIR / "s3_w2b_eval_base.npz"))
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--t-start", type=int, default=0)
    ap.add_argument("--t-end", type=int, default=-1)
    ap.add_argument("--manifest-out", default=str(S3_W2B_DIR / "_manifest_B6.json"))
    args = ap.parse_args()

    ctx = load_raw_ctx(Path(args.raw_dir))
    if args.mode == "slice":
        req_idx = np.load(args.eval_npz)["eval_ev_indices"]
    else:
        te = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
        req_idx = np.arange(args.t_start, te, dtype=np.int32)
    keep_names = set(json.loads(Path(args.keep_json).read_text())) if args.keep_json else None

    collector = FactorCollector(
        mode=args.mode, out_dir=Path(args.out_dir),
        eval_ev_indices=req_idx if args.mode == "slice" else None,
        keep_names=keep_names, i21_ev=ctx["i21_ev"], t_start=args.t_start,
    )
    build_domain6_anticrowd(ctx, collector, req_idx)
    if args.mode == "slice":
        Path(args.manifest_out).write_text(json.dumps(collector.registry, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_cap_funnel_v2.py
Exact ex_top3 SW1 (>=5%) -> SW2 (>=1.5%, n_2yi>=8) -> CoreDragon 4-stage capacity funnel vs Skip-SW1,
comparing Macro Gates, Anti-Blowoff guard, PM Dialectical Ablations, and EX3 vs EX3+MultiDayBelow across 2016-2026.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from nofin_sources import assert_hygiene_and_rss  # noqa: E402
from v51_s3_audit import run_static_zero_fin_audit  # noqa: E402
from v51_s3_engine import NofinStore, V51Config, simulate_v51_nofin, summarize_window  # noqa: E402

CACHE_DIR = CUR_DIR / "_panel_cache"
PANEL_PATH = CACHE_DIR / "nofin_panel.parquet"
MACRO_PATH = CACHE_DIR / "nofin_macro.parquet"

SLIM_STORE_COLS = [
    "is_liq_2yi", "is_non_st", "is_listed_60d", "has_trade",
    "unbuyable_open", "unsellable_open", "isST", "reg_risk_60d", "is_20cm",
    "adj_open", "adj_high", "adj_low", "adj_close",
    "ma10", "ma20", "ma30", "ma60", "ma20_slope5", "ma30_slope5",
    "ret_1d", "ret_20d", "amt_ratio_20d",
    "pm_cnt", "pm_net_reduce_cnt",
    "xq_cnt_5d", "xq_cnt_60d", "xq_1d_p95_pit", "gb_euph_5d", "indrep_30d_p95",
    "sw2_pct_ab20", "sw2_mainline_sc", "sw2_retail_lag_rk",
]


def _rank01_by_day(d_i: np.ndarray, vals: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float32)
    m = np.isfinite(vals)
    if valid_mask is not None:
        m &= valid_mask
    if not m.any():
        return out
    sub = pd.DataFrame({"d_i": d_i[m], "v": vals[m].astype(np.float64)})
    rk = sub.groupby("d_i", sort=False)["v"].rank(pct=True, na_option="keep").to_numpy(np.float32)
    out[m] = rk
    return out


def compute_exact_cap_funnel() -> dict:
    macro_df = pd.read_parquet(MACRO_PATH).sort_values("date").reset_index(drop=True)
    dates_trade = macro_df["date"].to_numpy(dtype=object)
    date_to_di = {str(d): i for i, d in enumerate(dates_trade)}
    n_t = len(dates_trade)
    pf = pq.ParquetFile(PANEL_PATH)
    avail = set(pf.schema_arrow.names)

    p1_cols = [
        "date", "sw1", "sw2", "is_liq_2yi", "is_non_st", "days_listed", "has_trade", "reg_risk_60d",
        "adj_close", "ma20", "dist_hi60", "ret_1d", "ret_5d", "ret_20d", "amp_20d",
        "float_cap_yi", "amt_yi", "amt5_yi", "amt20_yi", "amt60_yi", "pm_cnt",
        "sw2_inst_minus_retail3", "indrep_30d_p95",
    ]
    p1_cols = [c for c in p1_cols if c in avail]

    sw1_vocab, sw1_to_i = ["未知"], {"未知": 0}
    sw2_vocab, sw2_to_i = ["未知"], {"未知": 0}
    sw2_parent_sw1: dict[int, int] = {}

    day_tot_amt1 = np.zeros(n_t, dtype=np.float64)
    day_tot_amt5 = np.zeros(n_t, dtype=np.float64)
    day_tot_amt60 = np.zeros(n_t, dtype=np.float64)
    day_mkt_r1_sum = np.zeros(n_t, dtype=np.float64)
    day_mkt_r5_sum = np.zeros(n_t, dtype=np.float64)
    day_mkt_cnt = np.zeros(n_t, dtype=np.int32)
    day_mkt_up = np.zeros(n_t, dtype=np.int32)
    day_mkt_zt = np.zeros(n_t, dtype=np.int32)

    b_di, b_s1, b_s2 = [], [], []
    b_f: dict[str, list[np.ndarray]] = {
        k: [] for k in ("fcap", "amt_yi", "amt5_yi", "amt60_yi", "ret_5d", "ret_20d", "amp_20d", "ab20", "nh20", "up5", "imr", "irp", "pm")
    }

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=p1_cols).to_pandas()
        ok_t = df["has_trade"].to_numpy(bool) & df["is_non_st"].to_numpy(bool) & (df["days_listed"].to_numpy(np.int32) >= 120)
        d_all = df["date"].map(date_to_di).to_numpy(np.int16)
        amt1 = df["amt_yi"].fillna(0.0).to_numpy(np.float32)
        amt5 = df["amt5_yi"].fillna(0.0).to_numpy(np.float32)
        amt60 = df["amt60_yi"].fillna(0.0).to_numpy(np.float32)
        r1 = df["ret_1d"].to_numpy(np.float32)
        r5 = df["ret_5d"].to_numpy(np.float32)

        # Liquid market stats for ReboundThrust matching research_4layer_capacity_gated
        liq = (
            ok_t & df["is_liq_2yi"].to_numpy(bool) & (~df["reg_risk_60d"].to_numpy(bool))
            & (df["amt20_yi"].to_numpy(np.float32) >= 2.0)
        )
        m_mkt = ok_t & np.isfinite(r1) & np.isfinite(r5)
        if m_mkt.any():
            dm = d_all[m_mkt]
            np.add.at(day_tot_amt1, dm, amt1[m_mkt])
            np.add.at(day_mkt_zt, dm, (r1[m_mkt] >= 0.095).astype(np.int32))
        if liq.any():
            sub_d = d_all[liq]
            np.add.at(day_tot_amt5, sub_d, amt5[liq])
            np.add.at(day_tot_amt60, sub_d, amt60[liq])
            r1l = r1[liq]; r5l = r5[liq]
            ok_r = np.isfinite(r1l) & np.isfinite(r5l)
            if ok_r.any():
                np.add.at(day_mkt_r1_sum, sub_d[ok_r], r1l[ok_r])
                np.add.at(day_mkt_r5_sum, sub_d[ok_r], r5l[ok_r])
                np.add.at(day_mkt_cnt, sub_d[ok_r], 1)
                np.add.at(day_mkt_up, sub_d[ok_r], (r1l[ok_r] > 0).astype(np.int32))

            def _enc(cn, vv, cm):
                cats = pd.Categorical(df[cn].iloc[liq].astype(str))
                lm = np.empty(len(cats.categories), dtype=np.int16)
                for k, cv in enumerate(cats.categories):
                    ci = cm.get(cv)
                    if ci is None:
                        ci = len(vv); vv.append(cv); cm[cv] = ci
                    lm[k] = ci
                return lm[cats.codes]

            s1a = _enc("sw1", sw1_vocab, sw1_to_i)
            s2a = _enc("sw2", sw2_vocab, sw2_to_i)
            for k2_v, k1_v in zip(s2a, s1a):
                if k2_v > 0 and k1_v > 0:
                    sw2_parent_sw1[int(k2_v)] = int(k1_v)

            ac_v = df["adj_close"].iloc[liq].to_numpy(np.float32)
            ma20_v = df["ma20"].iloc[liq].to_numpy(np.float32)
            dh60_v = df["dist_hi60"].iloc[liq].to_numpy(np.float32)
            b_di.append(sub_d); b_s1.append(s1a); b_s2.append(s2a)
            b_f["fcap"].append(df["float_cap_yi"].iloc[liq].fillna(0.0).to_numpy(np.float32))
            b_f["amt_yi"].append(amt1[liq]); b_f["amt5_yi"].append(amt5[liq]); b_f["amt60_yi"].append(amt60[liq])
            b_f["ret_5d"].append(r5l); b_f["ret_20d"].append(df["ret_20d"].iloc[liq].to_numpy(np.float32))
            b_f["amp_20d"].append(df["amp_20d"].iloc[liq].to_numpy(np.float32))
            b_f["ab20"].append((ac_v > ma20_v).astype(np.float32))
            b_f["nh20"].append((dh60_v >= 0.98).astype(np.float32))
            b_f["up5"].append((r1l >= 0.05).astype(np.float32))
            b_f["imr"].append(df["sw2_inst_minus_retail3"].iloc[liq].to_numpy(np.float32))
            b_f["irp"].append(df["indrep_30d_p95"].iloc[liq].to_numpy(np.float32))
            b_f["pm"].append(df["pm_cnt"].iloc[liq].to_numpy(np.float32))
        del df

    p1 = pd.DataFrame({"d_i": np.concatenate(b_di), "s1_i": np.concatenate(b_s1), "s2_i": np.concatenate(b_s2), **{k: np.concatenate(v) for k, v in b_f.items()}})
    del b_di, b_s1, b_s2, b_f
    gc.collect()

    def _agg_ex_top3(col_i: str, n_cat: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Compute rank within (d_i, sector) by fcap descending so top-3 mega-caps are excluded from sector ew_r5/ew_r20!
        sub = p1[p1[col_i] > 0].copy()
        sub["fcap_rk"] = sub.groupby(["d_i", col_i], sort=False)["fcap"].rank(ascending=False, method="first")
        n_grp = sub.groupby(["d_i", col_i], sort=False)["amt_yi"].transform("size")
        keep_ex3 = (n_grp <= 5) | (sub["fcap_rk"] > 3)
        sub["r5_ex3"] = np.where(keep_ex3, sub["ret_5d"], np.nan)
        sub["r20_ex3"] = np.where(keep_ex3, sub["ret_20d"], np.nan)

        g = sub.groupby(["d_i", col_i], sort=False).agg(
            n_liq=("amt_yi", "size"),
            amt1=("amt_yi", "sum"), amt5=("amt5_yi", "sum"), amt60=("amt60_yi", "sum"),
            r5=("r5_ex3", "mean"), r20=("r20_ex3", "mean"),
            ab20=("ab20", "mean"), nh20=("nh20", "mean"), amp=("amp_20d", "mean"),
            up5=("up5", "mean"), imr=("imr", "mean"), irp=("irp", "max"), pm_med=("pm", "median"),
        ).reset_index()
        del sub

        di_g = g["d_i"].to_numpy(np.int32)
        amt_sh = (g["amt1"].to_numpy(np.float64) / np.maximum(day_tot_amt1[di_g], 1.0)).astype(np.float32)
        as5 = g["amt5"].to_numpy(np.float64) / np.maximum(day_tot_amt5[di_g], 1.0)
        as60 = g["amt60"].to_numpy(np.float64) / np.maximum(day_tot_amt60[di_g], 1.0)
        as5v60 = (as5 / np.maximum(as60, 1e-6)).astype(np.float32)
        valid = (g["n_liq"].to_numpy(np.int32) >= 5) & np.isfinite(g["r5"].to_numpy()) & np.isfinite(g["r20"].to_numpy())

        rk_r5 = _rank01_by_day(di_g, g["r5"].to_numpy(np.float32), valid)
        rk_r20 = _rank01_by_day(di_g, g["r20"].to_numpy(np.float32), valid)
        rk_br = 0.5 * _rank01_by_day(di_g, g["ab20"].to_numpy(np.float32), valid) + 0.5 * _rank01_by_day(di_g, g["nh20"].to_numpy(np.float32), valid)
        rk_amt = _rank01_by_day(di_g, as5v60, valid)
        rk_el = 0.5 * _rank01_by_day(di_g, g["amp"].to_numpy(np.float32), valid) + 0.5 * _rank01_by_day(di_g, g["up5"].to_numpy(np.float32), valid)
        imr_v = np.where(np.isfinite(g["imr"].to_numpy()), g["imr"].to_numpy(np.float32), 0.0)
        rk_inst = _rank01_by_day(di_g, imr_v, valid)
        esc_pen = np.where(np.nan_to_num(g["irp"].to_numpy(np.float32), nan=0.0) > 0.5, 0.15, 0.0).astype(np.float32)
        dead_pen = np.where(np.nan_to_num(rk_el, nan=0.0) < 0.25, 0.25, 0.0).astype(np.float32)
        sc = np.where(valid, (rk_r5 + rk_r20 + rk_br + rk_amt + rk_el + rk_inst) / 6.0 - esc_pen - dead_pen, np.nan).astype(np.float32)

        c_sc = np.full((n_t, n_cat), np.nan, dtype=np.float32)
        c_ash = np.zeros((n_t, n_cat), dtype=np.float32)
        c_nliq = np.zeros((n_t, n_cat), dtype=np.int32)
        c_pm = np.zeros((n_t, n_cat), dtype=np.float32)
        ci_g = g[col_i].to_numpy(np.int32)
        c_sc[di_g, ci_g] = sc; c_ash[di_g, ci_g] = amt_sh; c_nliq[di_g, ci_g] = g["n_liq"].to_numpy(np.int32); c_pm[di_g, ci_g] = g["pm_med"].fillna(0.0).to_numpy(np.float32)
        return c_sc, c_ash, c_nliq, c_pm

    sw1_sc, sw1_ash, sw1_nliq, _ = _agg_ex_top3("s1_i", len(sw1_vocab))
    sw2_sc, sw2_ash, sw2_nliq, sw2_pm = _agg_ex_top3("s2_i", len(sw2_vocab))
    del p1
    gc.collect()

    top_sw1_sw2_arr = np.full(n_t, -1, dtype=np.int16)
    top2_sw1_sw2_arr = np.full((n_t, 2), -1, dtype=np.int16)
    skip_sw2_arr = np.full(n_t, -1, dtype=np.int16)
    for di in range(n_t):
        s1_cands = [k1 for k1 in range(1, len(sw1_vocab)) if np.isfinite(sw1_sc[di, k1]) and sw1_ash[di, k1] >= 0.05]
        s2_cands = [k2 for k2 in range(1, len(sw2_vocab)) if np.isfinite(sw2_sc[di, k2]) and sw2_ash[di, k2] >= 0.015 and sw2_nliq[di, k2] >= 8]
        s2_cands.sort(key=lambda k: -float(sw2_sc[di, k]))
        if s2_cands:
            skip_sw2_arr[di] = s2_cands[0]
        s1_cands.sort(key=lambda k: -float(sw1_sc[di, k]))
        for k1 in s1_cands:
            kids = [k2 for k2 in s2_cands if sw2_parent_sw1.get(k2) == k1]
            if kids:
                top_sw1_sw2_arr[di] = kids[0]
                top2_sw1_sw2_arr[di, 0] = kids[0]
                if len(kids) > 1:
                    top2_sw1_sw2_arr[di, 1] = kids[1]
                break

    # Pass 2: Read CoreDragon columns keeping ONLY rows in target Top SW2 buckets (~70K rows)
    p2_cols = [
        "date", "ticker", "sw2", "is_liq_2yi", "is_non_st", "days_listed", "has_trade",
        "unbuyable_open", "reg_risk_60d", "is_20cm", "adj_close", "ma20", "ma10_slope5",
        "ret_5d", "ret_20d", "ret_60d", "pos_120d", "dist_hi60", "amt20_yi", "amt_5v20",
        "amp_20d", "max_washout_120", "pm_cnt", "pm_new_cnt", "pm_cnt_qoq", "pm_is_fresh_face", "sw2_pct_ab60",
    ]
    p2_cols = [c for c in p2_cols if c in avail]
    chunks = []
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=p2_cols).to_pandas()
        elig = (
            df["is_liq_2yi"].to_numpy(bool) & df["is_non_st"].to_numpy(bool)
            & (df["days_listed"].to_numpy(np.int32) >= 120) & df["has_trade"].to_numpy(bool)
            & (~df["reg_risk_60d"].to_numpy(bool)) & (~df["unbuyable_open"].to_numpy(bool))
            & (df["amt20_yi"].to_numpy(np.float32) >= 2.0)
            & np.isfinite(df["ret_20d"].to_numpy(np.float32)) & np.isfinite(df["ma20"].to_numpy(np.float32))
            & np.isfinite(df["ma10_slope5"].to_numpy(np.float32)) & np.isfinite(df["amt_5v20"].to_numpy(np.float32))
        )
        if elig.any():
            di_e = df["date"].iloc[elig].map(date_to_di).to_numpy(np.int32)
            s2_e = df["sw2"].iloc[elig].astype(str).map(sw2_to_i).fillna(0).to_numpy(np.int16)
            in_bkt = (s2_e > 0) & ((s2_e == top_sw1_sw2_arr[di_e]) | (s2_e == top2_sw1_sw2_arr[di_e, 1]) | (s2_e == skip_sw2_arr[di_e]))
            if in_bkt.any():
                idx_keep = np.flatnonzero(elig)[in_bkt]
                s = df.iloc[idx_keep].copy()
                s["d_i"] = di_e[in_bkt].astype(np.int16)
                s["s2_i"] = s2_e[in_bkt]
                s.drop(columns=["date", "sw2", "is_liq_2yi", "is_non_st", "has_trade", "reg_risk_60d", "unbuyable_open"], inplace=True)
                chunks.append(s)
        del df
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()
    el = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()

    el_di = el["d_i"].to_numpy(np.int32)
    el_s2 = el["s2_i"].to_numpy(np.int32)

    def _score_bucket(mask: np.ndarray, mode: str, pm_mode: str = "P0") -> dict[int, list[tuple[str, float]]]:
        sub = el.loc[mask].copy()
        if sub.empty:
            return {}
        d_a = sub["d_i"].to_numpy(np.int32)
        r20 = sub["ret_20d"].to_numpy(np.float32)
        pos120 = sub["pos_120d"].to_numpy(np.float32)
        ac = sub["adj_close"].to_numpy(np.float32)
        ma20 = sub["ma20"].to_numpy(np.float32)

        if mode == "NoBlowoff45":
            # Keep trend leaders while rejecting extreme late-parabolic climax blowoffs
            keep = (r20 <= 0.45) & (ac > ma20)
            sub = sub.iloc[keep].copy()
            if sub.empty:
                return {}
            d_a = sub["d_i"].to_numpy(np.int32)
            r20 = sub["ret_20d"].to_numpy(np.float32)
            ac = sub["adj_close"].to_numpy(np.float32)
            ma20 = sub["ma20"].to_numpy(np.float32)
        elif mode == "NoBlowoff35":
            keep = (r20 <= 0.35) & (ac > ma20) & (sub["pos_120d"].to_numpy(np.float32) <= 0.93)
            sub = sub.iloc[keep].copy()
            if sub.empty:
                return {}
            d_a = sub["d_i"].to_numpy(np.int32)
            r20 = sub["ret_20d"].to_numpy(np.float32)
            ac = sub["adj_close"].to_numpy(np.float32)
            ma20 = sub["ma20"].to_numpy(np.float32)

        rk_r20 = _rank01_by_day(d_a, r20)
        rk_a20 = _rank01_by_day(d_a, sub["amt20_yi"].to_numpy(np.float32))
        rk_vr = _rank01_by_day(d_a, sub["amt_5v20"].to_numpy(np.float32))
        rk_el = 0.5 * _rank01_by_day(d_a, sub["amp_20d"].to_numpy(np.float32)) + 0.5 * sub["is_20cm"].to_numpy(np.float32)
        r_tr = 0.5 * (ac > ma20).astype(np.float32) + 0.5 * (sub["ma10_slope5"].to_numpy(np.float32) > 0).astype(np.float32)
        base = (0.30 * rk_r20 + 0.25 * rk_a20 + 0.20 * rk_vr + 0.15 * rk_el + 0.10 * r_tr).astype(np.float32)

        pm_cnt = sub["pm_cnt"].to_numpy(np.float32)
        pm_qoq = sub["pm_cnt_qoq"].to_numpy(np.float32)
        pm_new = sub["pm_new_cnt"].to_numpy(np.float32)
        pm_fresh = sub["pm_is_fresh_face"].to_numpy(np.float32)
        w120 = sub["max_washout_120"].fillna(0.0).to_numpy(np.float32)
        p60 = sub["sw2_pct_ab60"].fillna(0.5).to_numpy(np.float32)
        s2_med = sw2_pm[d_a, sub["s2_i"].to_numpy(np.int32)]

        if pm_mode == "P1":
            sc = base + np.where(((pm_cnt >= 1) & (pm_cnt <= 6)) | (pm_fresh > 0.5), 0.08, np.where(pm_cnt >= 35, -0.08, 0.0)).astype(np.float32)
        elif pm_mode == "P2":
            wave2 = (w120 >= 0.35) & (p60 <= 0.55)
            light = pm_cnt <= np.maximum(3.0, 0.50 * s2_med)
            sc = base + np.where(pm_cnt >= 45, -0.15, np.where(wave2 & light & ((pm_new > 0) | (pm_qoq < 0) | (pm_cnt <= 5)), 0.10, 0.0)).astype(np.float32)
        else:
            sc = base

        sub["sc"] = sc
        sub = sub.sort_values(["d_i", "sc"], ascending=[True, False])
        top3 = sub.groupby("d_i", sort=False).head(3)
        return {int(dv): list(zip(g["ticker"].astype(str), g["sc"].to_numpy(float))) for dv, g in top3.groupby("d_i", sort=False)}

    m_a1 = (el_s2 > 0) & (el_s2 == top_sw1_sw2_arr[el_di])
    m_b1 = (el_s2 > 0) & (el_s2 == skip_sw2_arr[el_di])

    raw_maps = {
        "A1_Raw_P0": _score_bucket(m_a1, "Raw", "P0"),
        "A1_NoBlow45_P0": _score_bucket(m_a1, "NoBlowoff45", "P0"),
        "A1_NoBlow45_P1": _score_bucket(m_a1, "NoBlowoff45", "P1"),
        "A1_NoBlow45_P2": _score_bucket(m_a1, "NoBlowoff45", "P2"),
        "A1_NoBlow35_P0": _score_bucket(m_a1, "NoBlowoff35", "P0"),
        "A1_NoBlow35_P2": _score_bucket(m_a1, "NoBlowoff35", "P2"),
        "B1_SkipSW1_NoBlow45_P0": _score_bucket(m_b1, "NoBlowoff45", "P0"),
    }

    # Exact ReboundThrust + ChiNext/EW MA20 ignition matching run_4layer_capacity_gated lines 412-432!
    ew_r1 = np.where(day_mkt_cnt > 0, day_mkt_r1_sum / np.maximum(day_mkt_cnt, 1), 0.0)
    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_s = pd.Series(ew_idx)
    ew_ma10 = ew_s.rolling(10).mean().to_numpy()
    ew_ma20 = ew_s.rolling(20).mean().to_numpy()
    ew_max20 = ew_s.rolling(20).max().to_numpy()

    cx_c = macro_df["chinext_close"].to_numpy(np.float64)
    cx_ma10 = pd.Series(cx_c).rolling(10).mean().to_numpy()
    cx_ma20 = pd.Series(cx_c).rolling(20).mean().to_numpy()
    mkt_a1 = np.where(day_tot_amt1 > 0, day_tot_amt1, 1.0)
    mkt_ar = (pd.Series(mkt_a1).rolling(5).mean() / pd.Series(mkt_a1).rolling(20).mean().clip(lower=1.0)).fillna(1.0).to_numpy()
    up_ratio = np.where(day_mkt_cnt > 0, day_mkt_up / np.maximum(day_mkt_cnt, 1), 0.0)
    ew_r5 = np.where(day_mkt_cnt > 0, day_mkt_r5_sum / np.maximum(day_mkt_cnt, 1), 0.0)

    thrust_vec = np.zeros(n_t, dtype=np.float32)
    cool = -1
    for t in range(25, n_t):
        if t <= cool:
            continue
        prior_dd = (ew_idx[t - 1] / max(ew_max20[t - 1], 1e-9) - 1.0) <= -0.025
        cross_ma = (ew_idx[t] > ew_ma10[t]) or (ew_idx[t] > ew_ma20[t])
        cond_reb = (up_ratio[t] >= 0.72) and (ew_r5[t] >= 0.03) and (prior_dd or cross_ma)
        cond_cx = (cx_c[t] > cx_ma20[t]) and (cx_c[t - 1] <= cx_ma20[t - 1]) and (cx_ma10[t] > cx_ma20[t]) and (mkt_ar[t] >= 1.10) and (day_mkt_zt[t] >= 50)
        cond_ew = (ew_idx[t] > ew_ma20[t]) and (ew_idx[t - 1] <= ew_ma20[t - 1]) and (ew_ma10[t] > ew_ma20[t]) and (mkt_ar[t] >= 1.10) and (day_mkt_zt[t] >= 50)
        if cond_reb or cond_cx or cond_ew:
            thrust_vec[t] = 1.0
            cool = t + 15

    return {"raw_maps": raw_maps, "thrust_vec": thrust_vec}


def phase_score(out_pkl: Path) -> None:
    sa = run_static_zero_fin_audit(CUR_DIR)
    assert sa["pass"], f"Static audit failed: {sa}"
    res = compute_exact_cap_funnel()
    rss = assert_hygiene_and_rss(tag="phase_score")
    res["rss"] = rss
    with open(out_pkl, "wb") as f:
        pickle.dump(res, f)
    print(f"[Phase Score] RSS={rss} MB", flush=True)


def phase_sim(in_pkl: Path) -> None:
    with open(in_pkl, "rb") as f:
        d = pickle.load(f)
    raw_maps, thrust_vec = d["raw_maps"], d["thrust_vec"]
    store = NofinStore.from_parquet(PANEL_PATH, MACRO_PATH, cols_needed=SLIM_STORE_COLS)
    mdf = store.macro_df
    ab20 = mdf["all_a_ab20"].fillna(0.5).to_numpy(np.float32)
    ab60 = mdf["all_a_ab60"].fillna(0.5).to_numpy(np.float32)
    c_ab20 = mdf["c300_ab20"].fillna(0).to_numpy(int) == 1
    c_ab60 = mdf["c300_ab60"].fillna(0).to_numpy(int) == 1
    x_ab20 = mdf["chx_ab20"].fillna(0).to_numpy(int) == 1
    x_ab60 = mdf["chx_ab60"].fillna(0).to_numpy(int) == 1
    c60 = mdf["c300_ma60"].fillna(0).to_numpy(np.float32)
    c_sl = (c60 - pd.Series(c60).shift(10).fillna(c60[0]).to_numpy(np.float32)) > 0
    x60 = mdf["chx_ma60"].fillna(0).to_numpy(np.float32)
    x_sl = (x60 - pd.Series(x60).shift(10).fillna(x60[0]).to_numpy(np.float32)) > 0
    up_r = mdf["mkt_up_ratio"].fillna(0.5).to_numpy(np.float32)
    c_r1 = mdf["c300_r1"].fillna(0.0).to_numpy(np.float32)
    c_r20 = mdf["c300_r20"].fillna(0.0).to_numpy(np.float32)

    idx_bull = ((c_ab20 & c_ab60 & c_sl) | (x_ab20 & x_ab60 & x_sl)) & (ab20 <= 0.85)
    gates = {
        "T1_ExactThrust": thrust_vec,
        "T2_Thrust_NoBear": ((thrust_vec > 0.5) & ((c_ab60 | x_ab60) | (ab20 >= 0.35) | (up_r >= 0.85))).astype(np.float32),
        "T3_Thrust_And_Constructive": ((thrust_vec > 0.5) & ((c_ab20 & c_ab60) | (x_ab20 & x_ab60) | (up_r >= 0.85))).astype(np.float32),
        "T4_IdxBull60_Cont": (idx_bull & (ab20 >= 0.40)).astype(np.float32),
        "T5_Thrust_Plus_IdxBull": (((thrust_vec > 0.5) & ((ab20 >= 0.35) | (up_r >= 0.80))) | (idx_bull & (ab20 >= 0.42))).astype(np.float32),
    }

    import ablation_v51_s3 as ab
    res_maps = {vn: ab.resolve_by_day(store, rm) for vn, rm in raw_maps.items()}
    print(f"[Phase Sim] RSS={assert_hygiene_and_rss(tag='sim_ready')} MB", flush=True)

    for vn in raw_maps:
        for gn, gv in gates.items():
            if gn not in ("T1_ExactThrust", "T2_Thrust_NoBear", "T3_Thrust_And_Constructive", "T4_IdxBull60_Cont") and vn not in ("A1_Raw_P0", "A1_NoBlow45_P0"):
                continue
            cfg = V51Config(
                config_id=f"{vn}|{gn}", score_min=0.0, cooldown_days=3,
                exit_ma_mode="MA20_SLOPE_NEG", min_hold_trend_days=3,
                enable_euphoria_exit=False, enable_pm_crowd_exit=False,
                trail_unlock_gain=9.9, trail_dd_pct=0.99, enable_sector_collapse_exit=False,
            )
            tr, nav = simulate_v51_nofin(store, res_maps[vn], cfg, macro_gate_vec=gv)
            is_m = summarize_window(nav, tr, "2016-01-04", "2023-12-31")
            y5_m = summarize_window(nav, tr, "2022-01-01", "2026-11-27")
            o25 = summarize_window(nav, tr, "2025-01-01", "2026-11-27")
            ann = {yr: summarize_window(nav, tr, f"{yr}-01-01", f"{yr}-12-31") for yr in range(2022, 2027)}
            print(
                f"{vn:22s} | {gn:26s} | "
                f"IS: n={str(is_m.get('n_trades')):>2} wr={str(is_m.get('wr_pct')):>5}% ret={str(is_m.get('ret_pct')):>7}% exc={str(is_m.get('excess_pct')):>7}% mdd={str(is_m.get('mdd_pct')):>6}% | "
                f"5Y: n={str(y5_m.get('n_trades')):>2} wr={str(y5_m.get('wr_pct')):>5}% ret={str(y5_m.get('ret_pct')):>7}% exc={str(y5_m.get('excess_pct')):>7}% mdd={str(y5_m.get('mdd_pct')):>6}% cal={y5_m.get('calmar')} | "
                f"O25={o25.get('ret_pct')}% | 22={ann[2022].get('ret_pct')}% 23={ann[2023].get('ret_pct')}% 24={ann[2024].get('ret_pct')}% 25={ann[2025].get('ret_pct')}% 26={ann[2026].get('ret_pct')}%"
            )

    # Print trades of A1_Raw_P0 | T1_ExactThrust and A1_NoBlow45_P2 | T2_Thrust_NoBear
    for show_vn, show_gn in [("A1_Raw_P0", "T1_ExactThrust"), ("A1_NoBlow45_P0", "T2_Thrust_NoBear"), ("A1_NoBlow45_P2", "T2_Thrust_NoBear")]:
        cfg = V51Config(
            config_id=show_vn, score_min=0.0, cooldown_days=3,
            exit_ma_mode="MA20_SLOPE_NEG", min_hold_trend_days=3,
            enable_euphoria_exit=False, enable_pm_crowd_exit=False,
            trail_unlock_gain=9.9, trail_dd_pct=0.99, enable_sector_collapse_exit=False,
        )
        tr, _ = simulate_v51_nofin(store, res_maps[show_vn], cfg, macro_gate_vec=gates[show_gn])
        print(f"\n=== Trades {show_vn} | {show_gn} (2022-2026) ===")
        for r in tr[tr["entry_date"] >= "2022-01-01"].itertuples(index=False):
            print(f"  {r.entry_date}->{r.exit_date} ({r.hold_days:2d}d) {r.ticker} {r.name:8s} [{r.sw1}/{r.sw2}] ret={r.ret*100:+6.1f}% pk={r.peak_gain*100:+5.1f}% {r.reason}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "score", "sim"])
    args = ap.parse_args()
    pkl = Path("/tmp/_cap_funnel_v2.pkl")
    if args.phase == "score":
        phase_score(pkl)
    elif args.phase == "sim":
        phase_sim(pkl)
    else:
        subprocess.run([sys.executable, __file__, "--phase", "score"], check=True)
        subprocess.run([sys.executable, __file__, "--phase", "sim"], check=True)
        if pkl.exists():
            pkl.unlink()


if __name__ == "__main__":
    main()

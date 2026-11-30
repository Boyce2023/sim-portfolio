#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_cap_funnel_ablation.py
100% Zero-Financial Empirical Comparison of Capacity-Gated 4-Stage Funnel (SW1>=5% -> SW2>=1.5% -> CoreDragon)
vs Skip-SW1 vs Flat, with Macro Regime Gates & Top-50 PM Dialectical Ablations across 2016-2026.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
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


def compute_cap_funnel_candidates() -> tuple[dict[str, dict[int, list[tuple[str, float]]]], np.ndarray]:
    """
    Reproduce capacity-gated SW1 (>=5%) -> SW2 (>=1.5%, n_2yi>=8) -> CoreDragon across 2016-2026 (<650 MB RSS),
    plus Skip-SW1 and PM ablation variants.
    """
    macro_df = pd.read_parquet(MACRO_PATH).sort_values("date").reset_index(drop=True)
    dates_trade = macro_df["date"].to_numpy(dtype=object)
    date_to_di = {str(d): i for i, d in enumerate(dates_trade)}
    n_t = len(dates_trade)
    pf = pq.ParquetFile(PANEL_PATH)

    # Pass 1: Build exact causal SW1 and SW2 daily capacity + 6-pillar scores using slim columns
    p1_cols = [
        "date", "sw1", "sw2", "is_liq_2yi", "is_non_st", "days_listed", "has_trade", "reg_risk_60d",
        "adj_close", "ma20", "dist_hi60", "ret_1d", "ret_5d", "ret_20d", "amp_20d",
        "amt_yi", "amt5_yi", "amt20_yi", "amt60_yi", "pm_cnt",
        "sw2_inst_minus_retail3", "indrep_30d_p95", "sw1_zt_pct_5d", "sw2_zt_pct_5d",
    ]
    avail = set(pf.schema_arrow.names)
    p1_cols = [c for c in p1_cols if c in avail]

    sw1_vocab, sw1_to_i = ["未知"], {"未知": 0}
    sw2_vocab, sw2_to_i = ["未知"], {"未知": 0}
    sw2_parent_sw1: dict[int, int] = {}

    day_tot_amt1 = np.zeros(n_t, dtype=np.float64)
    day_tot_amt5 = np.zeros(n_t, dtype=np.float64)
    day_tot_amt60 = np.zeros(n_t, dtype=np.float64)
    day_mkt_r5_sum = np.zeros(n_t, dtype=np.float64)
    day_mkt_cnt = np.zeros(n_t, dtype=np.int32)
    day_mkt_up = np.zeros(n_t, dtype=np.int32)
    day_mkt_zt = np.zeros(n_t, dtype=np.int32)

    b_di, b_s1, b_s2 = [], [], []
    b_f: dict[str, list[np.ndarray]] = {k: [] for k in ("amt_yi", "amt5_yi", "amt60_yi", "ret_5d", "ret_20d", "amp_20d", "ab20", "nh20", "up5", "imr", "irp", "zt1", "pm")}

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=p1_cols).to_pandas()
        ok_t = df["has_trade"].to_numpy(bool) & df["is_non_st"].to_numpy(bool) & (df["days_listed"].to_numpy(np.int32) >= 120)
        d_all = df["date"].map(date_to_di).to_numpy(np.int16)
        amt1 = df["amt_yi"].fillna(0.0).to_numpy(np.float32)
        amt5 = df["amt5_yi"].fillna(0.0).to_numpy(np.float32)
        amt60 = df["amt60_yi"].fillna(0.0).to_numpy(np.float32)
        r1 = df["ret_1d"].to_numpy(np.float32)
        r5 = df["ret_5d"].to_numpy(np.float32)

        # Market breadth & thrust stats (purely causal)
        m_mkt = ok_t & np.isfinite(r1) & np.isfinite(r5)
        if m_mkt.any():
            dm = d_all[m_mkt]
            np.add.at(day_tot_amt1, dm, amt1[m_mkt])
            np.add.at(day_tot_amt5, dm, amt5[m_mkt])
            np.add.at(day_tot_amt60, dm, amt60[m_mkt])
            np.add.at(day_mkt_r5_sum, dm, r5[m_mkt])
            np.add.at(day_mkt_cnt, dm, 1)
            np.add.at(day_mkt_up, dm, (r1[m_mkt] > 0).astype(np.int32))
            np.add.at(day_mkt_zt, dm, (r1[m_mkt] >= 0.095).astype(np.int32))

        liq = (
            ok_t & df["is_liq_2yi"].to_numpy(bool) & (~df["reg_risk_60d"].to_numpy(bool))
            & (df["amt20_yi"].to_numpy(np.float32) >= 2.0)
        )
        if liq.any():
            sub_d = d_all[liq]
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
            r1_v = r1[liq]
            b_di.append(sub_d); b_s1.append(s1a); b_s2.append(s2a)
            b_f["amt_yi"].append(amt1[liq])
            b_f["amt5_yi"].append(amt5[liq])
            b_f["amt60_yi"].append(amt60[liq])
            b_f["ret_5d"].append(r5[liq])
            b_f["ret_20d"].append(df["ret_20d"].iloc[liq].to_numpy(np.float32))
            b_f["amp_20d"].append(df["amp_20d"].iloc[liq].to_numpy(np.float32))
            b_f["ab20"].append((ac_v > ma20_v).astype(np.float32))
            b_f["nh20"].append((dh60_v >= 0.97).astype(np.float32))
            b_f["up5"].append((r1_v >= 0.05).astype(np.float32))
            b_f["zt1"].append((r1_v >= 0.095).astype(np.float32))
            b_f["imr"].append(df["sw2_inst_minus_retail3"].iloc[liq].to_numpy(np.float32))
            b_f["irp"].append(df["indrep_30d_p95"].iloc[liq].to_numpy(np.float32))
            b_f["pm"].append(df["pm_cnt"].iloc[liq].to_numpy(np.float32))
        del df

    p1 = pd.DataFrame({"d_i": np.concatenate(b_di), "s1_i": np.concatenate(b_s1), "s2_i": np.concatenate(b_s2), **{k: np.concatenate(v) for k, v in b_f.items()}})
    del b_di, b_s1, b_s2, b_f
    gc.collect()

    def _agg_sector(col_i: str, n_cat: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sub = p1[p1[col_i] > 0]
        g = sub.groupby(["d_i", col_i], sort=False).agg(
            n_liq=("amt_yi", "size"),
            amt1=("amt_yi", "sum"),
            amt5=("amt5_yi", "sum"),
            amt60=("amt60_yi", "sum"),
            r5=("ret_5d", "mean"),
            r20=("ret_20d", "mean"),
            ab20=("ab20", "mean"),
            nh20=("nh20", "mean"),
            amp=("amp_20d", "mean"),
            up5=("up5", "mean"),
            zt1=("zt1", "mean"),
            imr=("imr", "mean"),
            irp=("irp", "max"),
            pm_med=("pm", "median"),
        ).reset_index()
        di_g = g["d_i"].to_numpy(np.int32)
        amt_sh = (g["amt1"].to_numpy(np.float64) / np.maximum(day_tot_amt1[di_g], 1.0)).astype(np.float32)
        as5 = (g["amt5"].to_numpy(np.float64) / np.maximum(day_tot_amt5[di_g], 1.0))
        as60 = (g["amt60"].to_numpy(np.float64) / np.maximum(day_tot_amt60[di_g], 1.0))
        as5v60 = (as5 / np.maximum(as60, 1e-6)).astype(np.float32)
        a20_sh_chg = np.where(as60 > 1e-6, as5v60, 1.0).astype(np.float32)
        valid = (g["n_liq"].to_numpy(np.int32) >= 3) & np.isfinite(g["r5"].to_numpy()) & np.isfinite(g["r20"].to_numpy())

        rk_r5 = _rank01_by_day(di_g, g["r5"].to_numpy(np.float32), valid)
        rk_r20 = _rank01_by_day(di_g, g["r20"].to_numpy(np.float32), valid)
        rk_br = 0.5 * _rank01_by_day(di_g, g["ab20"].to_numpy(np.float32), valid) + 0.5 * _rank01_by_day(di_g, g["nh20"].to_numpy(np.float32), valid)
        rk_amt = _rank01_by_day(di_g, a20_sh_chg, valid)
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
        c_sc[di_g, ci_g] = sc
        c_ash[di_g, ci_g] = amt_sh
        c_nliq[di_g, ci_g] = g["n_liq"].to_numpy(np.int32)
        c_pm[di_g, ci_g] = g["pm_med"].fillna(0.0).to_numpy(np.float32)
        return c_sc, c_ash, c_nliq, c_pm

    sw1_sc, sw1_ash, sw1_nliq, _ = _agg_sector("s1_i", len(sw1_vocab))
    sw2_sc, sw2_ash, sw2_nliq, sw2_pm = _agg_sector("s2_i", len(sw2_vocab))
    del p1
    gc.collect()

    # Precompute daily top SW1 (amt_share >= 5%) and top SW2 (amt_share >= 1.5%, n_2yi >= 8) BEFORE Pass 2
    top_sw1_arr = np.full(n_t, -1, dtype=np.int16)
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
                if top_sw1_arr[di] < 0:
                    top_sw1_arr[di] = k1
                    top_sw1_sw2_arr[di] = kids[0]
                    top2_sw1_sw2_arr[di, 0] = kids[0]
                    if len(kids) > 1:
                        top2_sw1_sw2_arr[di, 1] = kids[1]
                break

    # Pass 2: Read CoreDragon columns keeping ONLY rows in target Top SW2 buckets (~70K rows instead of 3.2M!)
    p2_cols = [
        "date", "ticker", "sw1", "sw2", "is_liq_2yi", "is_non_st", "days_listed", "has_trade",
        "unbuyable_open", "reg_risk_60d", "is_20cm", "adj_close", "ma20", "ma10_slope5",
        "ret_5d", "ret_20d", "ret_60d", "amt20_yi", "amt_5v20", "amp_20d", "max_washout_120",
        "pm_cnt", "pm_new_cnt", "pm_cnt_qoq", "pm_is_fresh_face", "sw2_pct_ab60",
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
            & np.isfinite(df["ret_20d"].to_numpy(np.float32))
            & np.isfinite(df["ma20"].to_numpy(np.float32))
            & np.isfinite(df["ma10_slope5"].to_numpy(np.float32))
            & np.isfinite(df["amt_5v20"].to_numpy(np.float32))
        )
        if elig.any():
            di_e = df["date"].iloc[elig].map(date_to_di).to_numpy(np.int32)
            s2_e = df["sw2"].iloc[elig].astype(str).map(sw2_to_i).fillna(0).to_numpy(np.int16)
            in_bkt = (s2_e > 0) & (
                (s2_e == top_sw1_sw2_arr[di_e])
                | (s2_e == top2_sw1_sw2_arr[di_e, 1])
                | (s2_e == skip_sw2_arr[di_e])
            )
            if in_bkt.any():
                idx_keep = np.flatnonzero(elig)[in_bkt]
                s = df.iloc[idx_keep].copy()
                s["d_i"] = di_e[in_bkt].astype(np.int16)
                s["s1_i"] = s["sw1"].astype(str).map(sw1_to_i).fillna(0).to_numpy(np.int16)
                s["s2_i"] = s2_e[in_bkt]
                s.drop(columns=["date", "sw1", "sw2", "is_liq_2yi", "is_non_st", "has_trade", "reg_risk_60d", "unbuyable_open"], inplace=True)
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

    def _score_bucket(mask: np.ndarray, pm_mode: str) -> dict[int, list[tuple[str, float]]]:
        sub = el.loc[mask].copy()
        if sub.empty:
            return {}
        d_a = sub["d_i"].to_numpy(np.int32)
        rk_r20 = _rank01_by_day(d_a, sub["ret_20d"].to_numpy(np.float32))
        rk_a20 = _rank01_by_day(d_a, sub["amt20_yi"].to_numpy(np.float32))
        rk_vr = _rank01_by_day(d_a, sub["amt_5v20"].to_numpy(np.float32))
        rk_el = 0.5 * _rank01_by_day(d_a, sub["amp_20d"].to_numpy(np.float32)) + 0.5 * sub["is_20cm"].to_numpy(np.float32)
        r_tr = 0.5 * (sub["adj_close"].to_numpy(np.float32) > sub["ma20"].to_numpy(np.float32)).astype(np.float32) + 0.5 * (sub["ma10_slope5"].to_numpy(np.float32) > 0).astype(np.float32)
        base = (0.30 * rk_r20 + 0.25 * rk_a20 + 0.20 * rk_vr + 0.15 * rk_el + 0.10 * r_tr).astype(np.float32)

        pm_cnt = sub["pm_cnt"].to_numpy(np.float32)
        pm_qoq = sub["pm_cnt_qoq"].to_numpy(np.float32)
        pm_new = sub["pm_new_cnt"].to_numpy(np.float32)
        pm_fresh = sub["pm_is_fresh_face"].to_numpy(np.float32)
        w120 = sub["max_washout_120"].fillna(0.0).to_numpy(np.float32)
        p60 = sub["sw2_pct_ab60"].fillna(0.5).to_numpy(np.float32)
        s2_med = sw2_pm[d_a, sub["s2_i"].to_numpy(np.int32)]

        if pm_mode == "P0":
            sc = base
        elif pm_mode == "P1_Fresh1_6":
            adj = np.where(((pm_cnt >= 1) & (pm_cnt <= 6)) | (pm_fresh > 0.5), 0.08, np.where(pm_cnt >= 35, -0.08, 0.0)).astype(np.float32)
            sc = base + adj
        elif pm_mode == "P2_AntiCrowdWave2":
            # Penalize heavily crowded (>=45 PM or >=15 with net reduction without deep washout), reward Wave-2 light-PM leaders
            wave2 = (w120 >= 0.35) & (p60 <= 0.55)
            light = pm_cnt <= np.maximum(3.0, 0.50 * s2_med)
            adj = np.where(pm_cnt >= 45, -0.15, np.where(wave2 & light & ((pm_new > 0) | (pm_qoq < 0) | (pm_cnt <= 5)), 0.10, 0.0)).astype(np.float32)
            sc = base + adj
        elif pm_mode == "P3_HardCap30":
            sc = np.where(pm_cnt < 30, base, -1.0).astype(np.float32)
        else:
            sc = base

        sub["sc"] = sc
        sub = sub[sub["sc"] > 0].sort_values(["d_i", "sc"], ascending=[True, False])
        top3 = sub.groupby("d_i", sort=False).head(3)
        return {int(dv): list(zip(g["ticker"].astype(str), g["sc"].to_numpy(float))) for dv, g in top3.groupby("d_i", sort=False)}

    m_a1 = (el_s2 > 0) & (el_s2 == top_sw1_sw2_arr[el_di])
    m_a1_t2 = (el_s2 > 0) & ((el_s2 == top2_sw1_sw2_arr[el_di, 0]) | (el_s2 == top2_sw1_sw2_arr[el_di, 1]))
    m_b1 = (el_s2 > 0) & (el_s2 == skip_sw2_arr[el_di])

    out_maps = {
        "A1_Cap_P0_NoPM": _score_bucket(m_a1, "P0"),
        "A1_Cap_P1_Fresh": _score_bucket(m_a1, "P1_Fresh1_6"),
        "A1_Cap_P2_AntiCrowd": _score_bucket(m_a1, "P2_AntiCrowdWave2"),
        "A1_Cap_P3_Cap30": _score_bucket(m_a1, "P3_HardCap30"),
        "A1_Top2SW2_P0": _score_bucket(m_a1_t2, "P0"),
        "B1_SkipSW1_P0": _score_bucket(m_b1, "P0"),
        "B1_SkipSW1_P2": _score_bucket(m_b1, "P2_AntiCrowdWave2"),
    }

    # Build exact ReboundThrust vector matching research_4layer_capacity_gated (up_ratio>=0.72, ew_r5>=0.03)
    up_ratio = np.where(day_mkt_cnt > 0, day_mkt_up / np.maximum(day_mkt_cnt, 1), 0.0).astype(np.float32)
    ew_r5 = np.where(day_mkt_cnt > 0, day_mkt_r5_sum / np.maximum(day_mkt_cnt, 1), 0.0).astype(np.float32)
    thrust_raw = (up_ratio >= 0.72) & (ew_r5 >= 0.03)
    # Apply 15d causal cooldown on thrust triggers
    thrust_vec = np.zeros(n_t, dtype=np.float32)
    cool_until = -1
    for di in range(n_t):
        if di > cool_until and thrust_raw[di]:
            thrust_vec[di] = 1.0
            cool_until = di + 15

    del el
    gc.collect()
    return out_maps, thrust_vec


import argparse, pickle, subprocess

def phase_score(out_pkl: Path) -> None:
    sa = run_static_zero_fin_audit(CUR_DIR)
    assert sa["pass"], f"Static audit failed: {sa}"
    raw_maps, thrust_vec = compute_cap_funnel_candidates()
    rss = assert_hygiene_and_rss(tag="phase_score")
    with open(out_pkl, "wb") as f:
        pickle.dump({"raw_maps": raw_maps, "thrust_vec": thrust_vec, "rss": rss}, f)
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

    idx_bull = ((c_ab20 & c_ab60 & c_sl) | (x_ab20 & x_ab60 & x_sl)) & (ab20 <= 0.85)
    idx_constructive = ((c_ab20 & c_ab60) | (x_ab20 & x_ab60)) & (ab20 >= 0.35) & (ab20 <= 0.86)
    gates = {
        "T1_ThrustOnly": thrust_vec,
        "T2_Thrust_Or_IdxBull": (((thrust_vec > 0.5) & ((ab20 >= 0.30) | (c_ab20 | x_ab20))) | (idx_bull & (ab20 >= 0.42))).astype(np.float32),
        "T3_Thrust_Plus_Constructive": ((thrust_vec > 0.5) & (idx_constructive | (up_r >= 0.80))).astype(np.float32),
        "T4_Cont_IdxBull60": (idx_bull & (ab20 >= 0.40)).astype(np.float32),
        "T5_Cont_IdxBull_Or_StrongThrust": ((idx_bull & (ab20 >= 0.40)) | ((thrust_vec > 0.5) & (c_r1 >= 0.015) & (ab60 >= 0.30))).astype(np.float32),
    }

    import ablation_v51_s3 as ab
    res_maps = {vn: ab.resolve_by_day(store, rm) for vn, rm in raw_maps.items()}
    print(f"[Phase Sim] RSS={assert_hygiene_and_rss(tag='sim_ready')} MB", flush=True)

    for vn in raw_maps:
        for gn, gv in gates.items():
            if gn not in ("T1_ThrustOnly", "T4_Cont_IdxBull60", "T3_Thrust_Plus_Constructive") and vn not in ("A1_Cap_P0_NoPM", "A1_Cap_P2_AntiCrowd", "B1_SkipSW1_P0"):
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
                f"{vn:20s} | {gn:30s} | "
                f"IS: n={str(is_m.get('n_trades')):>2} wr={str(is_m.get('wr_pct')):>5}% ret={str(is_m.get('ret_pct')):>7}% exc={str(is_m.get('excess_pct')):>7}% mdd={str(is_m.get('mdd_pct')):>6}% | "
                f"5Y: n={str(y5_m.get('n_trades')):>2} wr={str(y5_m.get('wr_pct')):>5}% ret={str(y5_m.get('ret_pct')):>7}% exc={str(y5_m.get('excess_pct')):>7}% mdd={str(y5_m.get('mdd_pct')):>6}% cal={y5_m.get('calmar')} | "
                f"OOS25-26={o25.get('ret_pct')}% | 22={ann[2022].get('ret_pct')}% 23={ann[2023].get('ret_pct')}% 24={ann[2024].get('ret_pct')}% 25={ann[2025].get('ret_pct')}% 26={ann[2026].get('ret_pct')}%"
            )

    print("\n=== Exit Refinements (Pure EX3 vs +Euphoria vs +PMCrowd vs +HighTrail) ===")
    for vn in ("A1_Cap_P0_NoPM", "A1_Cap_P2_AntiCrowd"):
        for gn in ("T1_ThrustOnly", "T3_Thrust_Plus_Constructive", "T4_Cont_IdxBull60"):
            for tag_ex, e_euph, e_pm, e_sec, tug, tdd in [
                ("PureEX3", False, False, False, 9.9, 0.99),
                ("EX3+Euph45", True, False, False, 9.9, 0.99),
                ("EX3+Euph+PM+Sec", True, True, True, 9.9, 0.99),
                ("EX3+Trail60/20", True, True, True, 0.60, 0.20),
            ]:
                cfg = V51Config(
                    config_id=f"{vn}|{gn}|{tag_ex}", score_min=0.0, cooldown_days=3,
                    exit_ma_mode="MA20_SLOPE_NEG", min_hold_trend_days=3,
                    enable_euphoria_exit=e_euph, euphoria_gain_min=0.45,
                    enable_pm_crowd_exit=e_pm, trail_unlock_gain=tug, trail_dd_pct=tdd,
                    enable_sector_collapse_exit=e_sec,
                )
                tr, nav = simulate_v51_nofin(store, res_maps[vn], cfg, macro_gate_vec=gates[gn])
                is_m = summarize_window(nav, tr, "2016-01-04", "2023-12-31")
                y5_m = summarize_window(nav, tr, "2022-01-01", "2026-11-27")
                ann = {yr: summarize_window(nav, tr, f"{yr}-01-01", f"{yr}-12-31") for yr in range(2022, 2027)}
                print(
                    f"{vn:19s} | {gn:28s} | {tag_ex:15s} | "
                    f"IS: n={str(is_m.get('n_trades')):>2} wr={str(is_m.get('wr_pct')):>5}% ret={str(is_m.get('ret_pct')):>7}% mdd={str(is_m.get('mdd_pct')):>6}% | "
                    f"5Y: n={str(y5_m.get('n_trades')):>2} wr={str(y5_m.get('wr_pct')):>5}% ret={str(y5_m.get('ret_pct')):>7}% exc={str(y5_m.get('excess_pct')):>7}% mdd={str(y5_m.get('mdd_pct')):>6}% cal={y5_m.get('calmar')} | "
                    f"22={ann[2022].get('ret_pct')}% 23={ann[2023].get('ret_pct')}% 24={ann[2024].get('ret_pct')}% 25={ann[2025].get('ret_pct')}% 26={ann[2026].get('ret_pct')}%"
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "score", "sim"])
    args = ap.parse_args()
    pkl = Path("/tmp/_cap_funnel_maps.pkl")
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

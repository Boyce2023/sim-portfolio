#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
ablation_v51_s3.py
Systematic IS (2016-2023) + 5Y (2022-2026) Ablation Suite for V5.1-S3 Pure Non-Financial Strategy.

Two-pass memory-safe scoring (<550 MB RSS) + slim NofinStore simulation (<1.25 GB Peak RSS).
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

SCORE_COLS = [
    "date", "ticker", "sw1", "sw2", "sw3",
    "is_liq_2yi", "is_non_st", "days_listed", "has_trade",
    "unbuyable_open", "reg_risk_60d", "is_20cm",
    "adj_close", "ma10", "ma20", "ma20_slope5",
    "ret_5d", "ret_20d", "ret_60d",
    "dist_hi60", "pos_120d", "max_washout_120", "amp_20d",
    "amt20_yi", "amt_5v20", "up_dn_amt_20", "upside_asym_20", "trend_eff_20",
    "pm_cnt", "pm_new_cnt", "pm_cnt_qoq", "pm_is_fresh_face",
    "broker_accel", "broker_first_cov_30d", "kpl_add_60d", "ir_mention_30d",
    "sw2_inst_minus_retail3", "sw2_retail_lag_rk",
    "us_sw1_r20", "us_sw1_ab20",
    "sw1_mainline_sc", "sw1_elast_sc",
    "sw2_n_liq", "sw2_mainline_sc", "sw2_elast_sc", "sw2_pct_ab20", "sw2_pct_ab60",
    "sw3_mainline_sc", "sw3_elast_sc",
    "in_sw2_rk_r20",
]


def _cs_rank01(df: pd.DataFrame, col: str, direction: int = 1) -> np.ndarray:
    arr = df[col].to_numpy(np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float32)
    valid = np.isfinite(arr)
    if not valid.any():
        return out
    sub = pd.DataFrame({"d_i": df["d_i"].to_numpy()[valid], "v": arr[valid]})
    rk = sub.groupby("d_i", sort=False)["v"].rank(pct=True, na_option="keep").to_numpy(np.float32)
    if direction < 0:
        rk = np.float32(1.0) - rk
    out[valid] = rk
    return out


def compute_macro_gates(macro_df: pd.DataFrame) -> dict[str, np.ndarray]:
    ab20 = macro_df["all_a_ab20"].fillna(0.5).to_numpy(np.float32)
    ab20_prev5 = pd.Series(ab20).shift(5).fillna(ab20[0]).to_numpy(np.float32)
    c_ab20 = macro_df["c300_ab20"].fillna(0).to_numpy(np.int8) == 1
    x_ab20 = macro_df["chx_ab20"].fillna(0).to_numpy(np.int8) == 1
    c_ab60 = macro_df["c300_ab60"].fillna(0).to_numpy(np.int8) == 1
    x_ab60 = macro_df["chx_ab60"].fillna(0).to_numpy(np.int8) == 1
    up_r = macro_df["mkt_up_ratio"].fillna(0.5).to_numpy(np.float32)
    c_r1 = macro_df["c300_r1"].fillna(0.0).to_numpy(np.float32)
    amt_r = macro_df["mkt_amt_ratio60"].fillna(1.0).to_numpy(np.float32)
    pol_r = macro_df["pol_rescue_20d"].fillna(0).to_numpy(np.int8) == 1

    g1_sweet = ((ab20 >= 0.35) & (ab20 <= 0.85) & (c_ab20 | x_ab20)).astype(np.float32)
    g2_trend_thrust = (
        ((ab20 >= 0.32) & (c_ab20 | x_ab20) & (ab20 <= 0.88))
        | ((up_r >= 0.65) & (c_r1 >= 0.012) & (ab20 > ab20_prev5))
        | (pol_r & (up_r >= 0.55) & (ab20 >= 0.15))
    ).astype(np.float32)
    g3_strict = (
        ((ab20 >= 0.38) & (ab20 <= 0.84) & ((c_ab20 & c_ab60) | (x_ab20 & x_ab60)))
        | ((amt_r >= 1.15) & (up_r >= 0.65) & (c_r1 >= 0.015))
    ).astype(np.float32)
    return {
        "G1_SweetBull": g1_sweet,
        "G2_TrendOrThrust": g2_trend_thrust,
        "G3_StrictImpulse": g3_strict,
    }


def load_sw2_cap_and_candidates() -> pd.DataFrame:
    """Two ultra-light passes over parquet keeping only ~650K cand_ok rows (<450 MB RSS)."""
    macro_df = pd.read_parquet(MACRO_PATH).sort_values("date").reset_index(drop=True)
    dates_trade = macro_df["date"].to_numpy(dtype=object)
    date_to_di = {str(d): i for i, d in enumerate(dates_trade)}
    n_t = len(dates_trade)
    pf = pq.ParquetFile(PANEL_PATH)

    # Pass 1: tiny 9-column scan to build causal SW2 turnover share, n_2yi, amt_rk, and median PM
    p1_cols = ["date", "sw2", "is_liq_2yi", "is_non_st", "days_listed", "has_trade", "reg_risk_60d", "amt_yi", "amt20_yi", "pm_cnt"]
    sw2_vocab = ["未知"]
    sw2_to_i = {"未知": 0}
    day_tot_amt = np.zeros(n_t, dtype=np.float64)
    # Accumulate (d_i, sw2_i, amt_yi, pm_cnt) ONLY for liquid eligible rows
    b_di, b_s2, b_amt, b_pm = [], [], [], []
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=p1_cols).to_pandas()
        m = (
            df["is_liq_2yi"].to_numpy(bool)
            & df["is_non_st"].to_numpy(bool)
            & (df["days_listed"].to_numpy(np.int32) >= 120)
            & df["has_trade"].to_numpy(bool)
            & (~df["reg_risk_60d"].to_numpy(bool))
            & (df["amt20_yi"].to_numpy(np.float32) >= 2.0)
        )
        if m.any():
            sub_d = df["date"].iloc[m].map(date_to_di).to_numpy(np.int16)
            cats = pd.Categorical(df["sw2"].iloc[m].astype(str))
            lm = np.empty(len(cats.categories), dtype=np.int16)
            for k, cv in enumerate(cats.categories):
                ci = sw2_to_i.get(cv)
                if ci is None:
                    ci = len(sw2_vocab)
                    sw2_vocab.append(cv)
                    sw2_to_i[cv] = ci
                lm[k] = ci
            s2_arr = lm[cats.codes]
            amt_arr = df["amt_yi"].iloc[m].to_numpy(np.float32)
            pm_arr = df["pm_cnt"].iloc[m].to_numpy(np.float32)
            np.add.at(day_tot_amt, sub_d, amt_arr)
            b_di.append(sub_d)
            b_s2.append(s2_arr)
            b_amt.append(amt_arr)
            b_pm.append(pm_arr)
        del df
    pa.default_memory_pool().release_unused()

    p1_df = pd.DataFrame({
        "d_i": np.concatenate(b_di),
        "s2_i": np.concatenate(b_s2),
        "amt": np.concatenate(b_amt),
        "pm": np.concatenate(b_pm),
    })
    del b_di, b_s2, b_amt, b_pm
    g2 = p1_df.groupby(["d_i", "s2_i"], sort=False).agg(
        amt_sum=("amt", "sum"),
        n_2yi=("amt", "size"),
        pm_med=("pm", "median"),
    ).reset_index()
    del p1_df
    g2["amt_rk"] = g2.groupby("d_i", sort=False)["amt_sum"].rank(ascending=False, method="min").astype(np.int32)
    n_s2 = len(sw2_vocab)
    cube_amt_share = np.zeros((n_t, n_s2), dtype=np.float32)
    cube_n_2yi = np.zeros((n_t, n_s2), dtype=np.int32)
    cube_amt_rk = np.full((n_t, n_s2), 999, dtype=np.int32)
    cube_pm_med = np.zeros((n_t, n_s2), dtype=np.float32)
    gdi = g2["d_i"].to_numpy(np.int32)
    gs2 = g2["s2_i"].to_numpy(np.int32)
    cube_amt_share[gdi, gs2] = (g2["amt_sum"].to_numpy(np.float64) / np.maximum(day_tot_amt[gdi], 1.0)).astype(np.float32)
    cube_n_2yi[gdi, gs2] = g2["n_2yi"].to_numpy(np.int32)
    cube_amt_rk[gdi, gs2] = g2["amt_rk"].to_numpy(np.int32)
    cube_pm_med[gdi, gs2] = g2["pm_med"].fillna(0.0).to_numpy(np.float32)
    del g2
    gc.collect()

    # Pass 2: filter EACH row-group down to cand_ok (~10% of eligible!) BEFORE keeping columns
    avail = set(pf.schema_arrow.names)
    cols = [c for c in SCORE_COLS if c in avail]
    sw1_vocab, sw1_to_i = ["未知"], {"未知": 0}
    sw3_vocab, sw3_to_i = ["未知"], {"未知": 0}
    chunks: list[pd.DataFrame] = []

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        ac = df["adj_close"].to_numpy(np.float32)
        ma10 = df["ma10"].to_numpy(np.float32)
        ma20 = df["ma20"].to_numpy(np.float32)
        m20_sl = df["ma20_slope5"].to_numpy(np.float32)
        r5 = df["ret_5d"].to_numpy(np.float32)
        r20 = df["ret_20d"].to_numpy(np.float32)
        dh60 = df["dist_hi60"].to_numpy(np.float32)
        pos120 = df["pos_120d"].to_numpy(np.float32)
        wash120 = df["max_washout_120"].to_numpy(np.float32)
        amp20 = df["amp_20d"].to_numpy(np.float32)
        amt520 = df["amt_5v20"].to_numpy(np.float32)
        updn = df["up_dn_amt_20"].to_numpy(np.float32)

        elig = (
            df["is_liq_2yi"].to_numpy(bool)
            & df["is_non_st"].to_numpy(bool)
            & (df["days_listed"].to_numpy(np.int32) >= 120)
            & df["has_trade"].to_numpy(bool)
            & (~df["reg_risk_60d"].to_numpy(bool))
            & (~df["unbuyable_open"].to_numpy(bool))
            & (df["amt20_yi"].to_numpy(np.float32) >= 2.0)
        )
        trend_ok = np.isfinite(ma20) & np.isfinite(m20_sl) & (ac > ma20) & (m20_sl > 0.0) & (r5 > 0.0)
        wave2_ok = np.isfinite(ma10) & np.isfinite(ma20) & (wash120 >= 0.30) & (r5 >= 0.04) & (amt520 >= 1.30) & (ac > ma10) & (ac > ma20)
        anti_chase = np.isfinite(pos120) & (pos120 >= 0.35) & (pos120 <= 0.91) & np.isfinite(r20) & (r20 <= 0.55) & np.isfinite(dh60) & (dh60 >= 0.72)
        elastic_alive = np.isfinite(amp20) & (amp20 >= 0.025) & np.isfinite(updn) & (updn >= 1.02)
        m = elig & (trend_ok | wave2_ok) & anti_chase & elastic_alive

        if m.any():
            sub = df.iloc[m].copy()
            di_a = sub["date"].map(date_to_di).to_numpy(np.int16)
            sub["d_i"] = di_a

            def _enc(col_nm, vocab, cmap):
                cats = pd.Categorical(sub[col_nm].astype(str))
                lm = np.empty(len(cats.categories), dtype=np.int16)
                for k, cv in enumerate(cats.categories):
                    ci = cmap.get(cv)
                    if ci is None:
                        ci = len(vocab)
                        vocab.append(cv)
                        cmap[cv] = ci
                    lm[k] = ci
                return lm[cats.codes]

            s1_a = _enc("sw1", sw1_vocab, sw1_to_i)
            s2_a = _enc("sw2", sw2_vocab, sw2_to_i)
            s3_a = _enc("sw3", sw3_vocab, sw3_to_i)
            sub["sw1_i"] = s1_a
            sub["sw2_i"] = s2_a
            sub["sw3_i"] = s3_a
            sub["sw2_amt_share"] = cube_amt_share[di_a, s2_a]
            sub["sw2_n_2yi"] = cube_n_2yi[di_a, s2_a]
            sub["sw2_amt_rk"] = cube_amt_rk[di_a, s2_a]
            sub["sw2_pm_med"] = cube_pm_med[di_a, s2_a]
            sub.drop(columns=["date", "sw1", "sw2", "sw3", "is_liq_2yi", "is_non_st", "has_trade", "reg_risk_60d", "unbuyable_open"], inplace=True)
            chunks.append(sub)
        del df
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()
    cand = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()
    return cand


def build_base_signals(sub: pd.DataFrame) -> pd.DataFrame:
    pos120 = sub["pos_120d"].to_numpy(np.float32)
    dh60 = sub["dist_hi60"].to_numpy(np.float32)
    sweet_p120 = np.clip(1.0 - np.abs(np.nan_to_num(pos120, nan=0.5) - 0.74) / 0.36, 0.0, 1.0).astype(np.float32)
    sweet_dh60 = np.clip(1.0 - np.abs(np.nan_to_num(dh60, nan=0.80) - 0.92) / 0.18, 0.0, 1.0).astype(np.float32)
    sweet_zone = (0.55 * sweet_p120 + 0.45 * sweet_dh60).astype(np.float32)

    rk_r20 = _cs_rank01(sub, "ret_20d", 1)
    rk_r60 = _cs_rank01(sub, "ret_60d", 1)
    rk_a520 = _cs_rank01(sub, "amt_5v20", 1)
    rk_asym = _cs_rank01(sub, "upside_asym_20", 1)
    rk_amp = _cs_rank01(sub, "amp_20d", 1)
    rk_teff = _cs_rank01(sub, "trend_eff_20", 1)
    rk_in2 = sub["in_sw2_rk_r20"].fillna(0.5).to_numpy(np.float32)

    # 100% Cap-size agnostic pure PV score! Institutional dragons NEVER penalized by cap/amt!
    pv_core = (
        0.16 * np.nan_to_num(rk_r20, nan=0.5)
        + 0.10 * np.nan_to_num(rk_r60, nan=0.5)
        + 0.18 * sweet_zone
        + 0.18 * np.nan_to_num(rk_a520, nan=0.5)
        + 0.12 * np.nan_to_num(rk_asym, nan=0.5)
        + 0.12 * (0.70 * np.nan_to_num(rk_amp, nan=0.5) + 0.30 * sub["is_20cm"].to_numpy(np.float32))
        + 0.06 * np.nan_to_num(rk_teff, nan=0.5)
        + 0.08 * rk_in2
    ).astype(np.float32)

    rk_inst = _cs_rank01(sub, "sw2_inst_minus_retail3", 1)
    rk_ba = _cs_rank01(sub, "broker_accel", 1)
    bfirst = np.where(np.isfinite(sub["broker_first_cov_30d"].to_numpy()), (sub["broker_first_cov_30d"].to_numpy() > 0).astype(np.float32), np.nan)
    kpl_f = np.where(np.isfinite(sub["kpl_add_60d"].to_numpy()), np.clip(sub["kpl_add_60d"].to_numpy() / 2.0, 0.0, 1.0), np.nan)
    ir_f = np.where(np.isfinite(sub["ir_mention_30d"].to_numpy()), np.clip(sub["ir_mention_30d"].to_numpy() / 2.0, 0.0, 1.0), np.nan)
    cat_f = np.where(np.isfinite(kpl_f) | np.isfinite(ir_f), np.maximum(np.nan_to_num(kpl_f, nan=0.0), np.nan_to_num(ir_f, nan=0.0)), np.nan)
    rk_usr20 = _cs_rank01(sub, "us_sw1_r20", 1)
    us_tail = (0.60 * np.nan_to_num(rk_usr20, nan=0.5) + 0.40 * sub["us_sw1_ab20"].fillna(0.5).to_numpy(np.float32)).astype(np.float32)

    att_comps = [(rk_inst, 0.35), (rk_ba, 0.20), (bfirst, 0.15), (cat_f, 0.15), (us_tail, 0.15)]
    att_num = np.zeros(len(sub), dtype=np.float32)
    att_den = np.zeros(len(sub), dtype=np.float32)
    for arr_c, wt_c in att_comps:
        fin = np.isfinite(arr_c)
        att_num += np.where(fin, np.nan_to_num(arr_c, nan=0.0) * wt_c, 0.0)
        att_den += np.where(fin, wt_c, 0.0)
    att_sc = np.where(att_den > 0.05, att_num / np.maximum(att_den, 1e-6), 0.5).astype(np.float32)

    rlag = sub["sw2_retail_lag_rk"].to_numpy(np.float32)
    crowd_pen = np.where(np.isfinite(rlag) & (rlag >= 0.85), -0.06, 0.0).astype(np.float32)
    sc_stock_nopm = np.clip(0.72 * pv_core + 0.28 * att_sc + crowd_pen, 0.0, 1.0).astype(np.float32)

    sw2_pm_med = sub["sw2_pm_med"].to_numpy(np.float32)
    pm_cnt = sub["pm_cnt"].to_numpy(np.float32)
    pm_qoq = sub["pm_cnt_qoq"].to_numpy(np.float32)
    pm_new = sub["pm_new_cnt"].to_numpy(np.float32)
    pm_fresh = sub["pm_is_fresh_face"].to_numpy(np.float32)
    w_depth = sub["max_washout_120"].to_numpy(np.float32)
    sw2_pab60 = sub["sw2_pct_ab60"].fillna(0.5).to_numpy(np.float32)
    in_sw2_r20 = sub["in_sw2_rk_r20"].fillna(0.5).to_numpy(np.float32)

    pm_p1_adj = np.where(
        ((pm_cnt >= 1.0) & (pm_cnt <= 6.0)) | (pm_fresh > 0.5),
        0.07,
        np.where(pm_cnt >= 35.0, -0.08, 0.0),
    ).astype(np.float32)

    is_wave2_env = (w_depth >= 0.35) & (sw2_pab60 <= 0.55)
    rel_light = pm_cnt <= np.maximum(3.0, 0.50 * np.nan_to_num(sw2_pm_med, nan=0.0))
    pm_p2_adj = np.where(
        pm_cnt >= 45.0,
        -0.12,
        np.where(
            is_wave2_env & rel_light & ((pm_new > 0) | (pm_qoq < 0) | (pm_cnt <= 5)) & (in_sw2_r20 >= 0.70),
            0.09,
            np.where((pm_cnt >= 1.0) & (pm_cnt <= 8.0), 0.04, 0.0),
        ),
    ).astype(np.float32)

    pm_p3_ok = pm_cnt < 40.0

    s_sw1 = (0.55 * sub["sw1_mainline_sc"].fillna(0.5).to_numpy(np.float32) + 0.45 * sub["sw1_elast_sc"].fillna(0.5).to_numpy(np.float32)).astype(np.float32)
    s_sw2 = (0.55 * sub["sw2_mainline_sc"].fillna(0.5).to_numpy(np.float32) + 0.45 * sub["sw2_elast_sc"].fillna(0.5).to_numpy(np.float32)).astype(np.float32)
    s_sw3 = (0.55 * sub["sw3_mainline_sc"].fillna(0.5).to_numpy(np.float32) + 0.45 * sub["sw3_elast_sc"].fillna(0.5).to_numpy(np.float32)).astype(np.float32)
    sw2_p20 = sub["sw2_pct_ab20"].fillna(0.5).to_numpy(np.float32)
    sw2_exh = np.where(sw2_p20 >= 0.90, -0.08, 0.0).astype(np.float32)
    s_sec_sw23 = np.clip(0.58 * s_sw2 + 0.42 * s_sw3 + sw2_exh, 0.0, 1.0).astype(np.float32)
    s_sec_all = np.clip(0.20 * s_sw1 + 0.45 * s_sw2 + 0.35 * s_sw3 + sw2_exh, 0.0, 1.0).astype(np.float32)

    sub["sc_stock_nopm"] = sc_stock_nopm
    sub["sc_stock_pm1"] = np.clip(sc_stock_nopm + pm_p1_adj, 0.0, 1.0)
    sub["sc_stock_pm2"] = np.clip(sc_stock_nopm + pm_p2_adj, 0.0, 1.0)
    sub["pm_p3_ok"] = pm_p3_ok
    sub["s_sw1"] = s_sw1
    sub["s_sw2"] = s_sw2
    sub["s_sw3"] = s_sw3
    sub["s_sec_sw23"] = s_sec_sw23
    sub["s_sec_all"] = s_sec_all
    return sub


def build_by_day_for_variant(
    sub: pd.DataFrame,
    arch: str,
    pm_mode: str,
    k1_sw1: int = 4,
    k2_sw2: int = 5,
    use_cap_floor: bool = True,
    sw2_p20_lo: float = 0.30,
    sw2_p20_hi: float = 0.88,
) -> dict[int, list[tuple[str, float]]]:
    st_col = {"P0": "sc_stock_nopm", "P1": "sc_stock_pm1", "P2": "sc_stock_pm2", "P3": "sc_stock_nopm"}[pm_mode]
    m = np.ones(len(sub), dtype=bool)
    if pm_mode == "P3":
        m &= sub["pm_p3_ok"].to_numpy(bool)

    sw2_p20 = sub["sw2_pct_ab20"].fillna(0.5).to_numpy(np.float32)
    m &= (sw2_p20 >= sw2_p20_lo) & (sw2_p20 <= sw2_p20_hi)
    if use_cap_floor:
        cap_ok = (sub["sw2_n_2yi"].to_numpy(np.int32) >= 6) & (
            (sub["sw2_amt_share"].to_numpy(np.float32) >= 0.012) | (sub["sw2_amt_rk"].to_numpy(np.int32) <= 22)
        )
        m &= cap_ok
    else:
        m &= (sub["sw2_n_liq"].fillna(0).to_numpy(np.int32) >= 3)

    need_cols = ["d_i", "ticker", "sw1_i", "sw2_i", "sw3_i", "s_sw1", "s_sw2", "s_sw3", "s_sec_sw23", "s_sec_all", st_col]
    df = sub.loc[m, need_cols].copy()

    if arch == "A1_Funnel4Stage":
        sw1_day = df[["d_i", "sw1_i", "s_sw1"]].drop_duplicates(["d_i", "sw1_i"])
        sw1_day["rk1"] = sw1_day.groupby("d_i", sort=False)["s_sw1"].rank(ascending=False, method="first")
        df = df.merge(sw1_day[sw1_day["rk1"] <= k1_sw1][["d_i", "sw1_i"]], on=["d_i", "sw1_i"], how="inner")

        sw2_day = df[["d_i", "sw2_i", "s_sw2"]].drop_duplicates(["d_i", "sw2_i"])
        sw2_day["rk2"] = sw2_day.groupby("d_i", sort=False)["s_sw2"].rank(ascending=False, method="first")
        df = df.merge(sw2_day[sw2_day["rk2"] <= k2_sw2][["d_i", "sw2_i"]], on=["d_i", "sw2_i"], how="inner")
        df["final_sc"] = (0.20 * df["s_sec_all"] + 0.80 * df[st_col]).astype(np.float32)

    elif arch == "A4_SkipSW1_SW2Funnel":
        sw2_day = df[["d_i", "sw2_i", "s_sw2"]].drop_duplicates(["d_i", "sw2_i"])
        sw2_day["rk2"] = sw2_day.groupby("d_i", sort=False)["s_sw2"].rank(ascending=False, method="first")
        df = df.merge(sw2_day[sw2_day["rk2"] <= k2_sw2][["d_i", "sw2_i"]], on=["d_i", "sw2_i"], how="inner")
        df["final_sc"] = (0.22 * df["s_sec_sw23"] + 0.78 * df[st_col]).astype(np.float32)

    elif arch == "A5_SkipSW1_SW2SW3":
        sw2_day = df[["d_i", "sw2_i", "s_sw2"]].drop_duplicates(["d_i", "sw2_i"])
        sw2_day["rk2"] = sw2_day.groupby("d_i", sort=False)["s_sw2"].rank(ascending=False, method="first")
        df = df.merge(sw2_day[sw2_day["rk2"] <= 6][["d_i", "sw2_i"]], on=["d_i", "sw2_i"], how="inner")
        sw3_day = df[["d_i", "sw3_i", "s_sw3"]].drop_duplicates(["d_i", "sw3_i"])
        sw3_day["rk3"] = sw3_day.groupby("d_i", sort=False)["s_sw3"].rank(ascending=False, method="first")
        df = df.merge(sw3_day[sw3_day["rk3"] <= 5][["d_i", "sw3_i"]], on=["d_i", "sw3_i"], how="inner")
        df["final_sc"] = (0.25 * df["s_sec_sw23"] + 0.75 * df[st_col]).astype(np.float32)

    elif arch == "A2_FlatCross":
        df["final_sc"] = (0.38 * df["s_sec_sw23"] + 0.62 * df[st_col]).astype(np.float32)

    elif arch == "A3_Hybrid":
        sw2_day = df[["d_i", "sw2_i", "s_sw2"]].drop_duplicates(["d_i", "sw2_i"])
        sw2_day["p2"] = sw2_day.groupby("d_i", sort=False)["s_sw2"].rank(pct=True)
        df = df.merge(sw2_day[sw2_day["p2"] >= 0.70][["d_i", "sw2_i"]], on=["d_i", "sw2_i"], how="inner")
        df["final_sc"] = (0.30 * df["s_sec_sw23"] + 0.70 * df[st_col]).astype(np.float32)

    df = df.sort_values(["d_i", "final_sc"], ascending=[True, False])
    top5 = df.groupby("d_i", sort=False).head(5)
    out: dict[int, list[tuple[str, float]]] = {}
    for di_v, grp in top5.groupby("d_i", sort=False):
        out[int(di_v)] = list(zip(grp["ticker"].astype(str).tolist(), grp["final_sc"].to_numpy(float).tolist()))
    return out


def resolve_by_day(store: NofinStore, raw_by_day: dict[int, list[tuple[str, float]]]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    d_idx_arr = store.d_idx
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for di_v, pairs in raw_by_day.items():
        rows, scs = [], []
        for tkr, sc in pairs:
            sl = store.ticker_slices.get(tkr)
            if sl is None:
                continue
            s_r, e_r = sl
            sub_d = d_idx_arr[s_r:e_r]
            pos = int(np.searchsorted(sub_d, di_v))
            if pos < len(sub_d) and int(sub_d[pos]) == di_v:
                rows.append(s_r + pos)
                scs.append(sc)
        if rows:
            out[di_v] = (np.asarray(rows, dtype=np.int32), np.asarray(scs, dtype=np.float32))
    return out


def main() -> None:
    t0 = time.time()
    sa = run_static_zero_fin_audit(CUR_DIR)
    print(f"[Static Audit] n_hits={sa['n_hits']} pass={sa['pass']}", flush=True)
    assert sa["pass"], f"Static zero-fin audit failed: {sa}"

    cand = load_sw2_cap_and_candidates()
    sub = build_base_signals(cand)
    del cand
    gc.collect()
    print(f"[Scoring] cand_rows={len(sub)} RSS={assert_hygiene_and_rss(tag='scoring_sub')} MB", flush=True)

    variant_defs = [
        ("A1_SW1Funnel_P0", "A1_Funnel4Stage", "P0", 4, 5, True),
        ("A1_SW1Funnel_P2", "A1_Funnel4Stage", "P2", 4, 5, True),
        ("A4_SkipSW1_SW2_P0", "A4_SkipSW1_SW2Funnel", "P0", 4, 5, True),
        ("A4_SkipSW1_SW2_P1", "A4_SkipSW1_SW2Funnel", "P1", 4, 5, True),
        ("A4_SkipSW1_SW2_P2", "A4_SkipSW1_SW2Funnel", "P2", 4, 5, True),
        ("A4_SkipSW1_SW2_P3", "A4_SkipSW1_SW2Funnel", "P3", 4, 5, True),
        ("A4_NoCapFloor_P2", "A4_SkipSW1_SW2Funnel", "P2", 4, 5, False),
        ("A5_SkipSW1_SW23_P0", "A5_SkipSW1_SW2SW3", "P0", 4, 5, True),
        ("A5_SkipSW1_SW23_P2", "A5_SkipSW1_SW2SW3", "P2", 4, 5, True),
        ("A2_Flat_P0", "A2_FlatCross", "P0", 4, 5, True),
        ("A2_Flat_P2", "A2_FlatCross", "P2", 4, 5, True),
        ("A3_Hybrid_P2", "A3_Hybrid", "P2", 4, 5, True),
    ]
    raw_maps = {vn: build_by_day_for_variant(sub, ar, pm, k1_sw1=k1, k2_sw2=k2, use_cap_floor=cf) for vn, ar, pm, k1, k2, cf in variant_defs}
    del sub
    pa.default_memory_pool().release_unused()
    gc.collect()

    store = NofinStore.from_parquet(PANEL_PATH, MACRO_PATH, cols_needed=SLIM_STORE_COLS)
    rss_store = assert_hygiene_and_rss(tag="store_loaded")
    print(f"[Store] rows={store.n_rows} dates={store.n_dates} RSS={rss_store} MB", flush=True)

    gates = compute_macro_gates(store.macro_df)
    resolved_maps = {vn: resolve_by_day(store, rm) for vn, rm in raw_maps.items()}
    del raw_maps
    gc.collect()

    results = []
    for g_name in ("G1_SweetBull", "G2_TrendOrThrust", "G3_StrictImpulse"):
        for s_min in (0.60, 0.66, 0.72):
            for v_name, _, _, _, _, _ in variant_defs:
                if g_name != "G2_TrendOrThrust" and v_name not in ("A4_SkipSW1_SW2_P2", "A5_SkipSW1_SW23_P2", "A1_SW1Funnel_P2", "A2_Flat_P2"):
                    continue
                if s_min != 0.66 and v_name not in ("A4_SkipSW1_SW2_P2", "A5_SkipSW1_SW23_P2"):
                    continue
                cfg = V51Config(
                    config_id=f"{v_name}__{g_name}__s{int(s_min*100)}",
                    score_min=s_min,
                    cooldown_days=3,
                    exit_ma_mode="MA20_SLOPE_NEG",
                    min_hold_trend_days=5,
                    trail_unlock_gain=0.40,
                    trail_dd_pct=0.18,
                )
                tr, nav = simulate_v51_nofin(store, resolved_maps[v_name], cfg, macro_gate_vec=gates[g_name])
                is_m = summarize_window(nav, tr, "2016-01-04", "2023-12-31")
                y5_m = summarize_window(nav, tr, "2022-01-01", "2026-11-27")
                oos_m = summarize_window(nav, tr, "2024-01-01", "2026-11-27")
                ann_5y = {yr: summarize_window(nav, tr, f"{yr}-01-01", f"{yr}-12-31") for yr in range(2022, 2027)}
                results.append({
                    "variant": v_name, "gate": g_name, "s_min": s_min,
                    "is_n": is_m.get("n_trades"), "is_ret": is_m.get("ret_pct"), "is_exc": is_m.get("excess_pct"), "is_wr": is_m.get("wr_pct"), "is_mdd": is_m.get("mdd_pct"),
                    "y5_n": y5_m.get("n_trades"), "y5_ret": y5_m.get("ret_pct"), "y5_exc": y5_m.get("excess_pct"), "y5_wr": y5_m.get("wr_pct"), "y5_mean": y5_m.get("mean_trade_pct"), "y5_mdd": y5_m.get("mdd_pct"), "y5_calmar": y5_m.get("calmar"),
                    "oos_n": oos_m.get("n_trades"), "oos_ret": oos_m.get("ret_pct"), "oos_exc": oos_m.get("excess_pct"), "oos_wr": oos_m.get("wr_pct"),
                    "yr_rets": {str(yr): ann_5y[yr].get("ret_pct") for yr in range(2022, 2027)},
                    "yr_exc": {str(yr): ann_5y[yr].get("excess_pct") for yr in range(2022, 2027)},
                    "yr_n": {str(yr): ann_5y[yr].get("n_trades") for yr in range(2022, 2027)},
                })

    for ex_mode in ("MA20_SLOPE_NEG", "MA30_SLOPE_NEG", "MA20_OR_MA30"):
        for v_name in ("A4_SkipSW1_SW2_P2", "A5_SkipSW1_SW23_P2", "A2_Flat_P2"):
            cfg = V51Config(
                config_id=f"EX_{ex_mode}__{v_name}",
                score_min=0.66, cooldown_days=3, exit_ma_mode=ex_mode,
                min_hold_trend_days=5, trail_unlock_gain=0.40, trail_dd_pct=0.18,
            )
            tr, nav = simulate_v51_nofin(store, resolved_maps[v_name], cfg, macro_gate_vec=gates["G2_TrendOrThrust"])
            is_m = summarize_window(nav, tr, "2016-01-04", "2023-12-31")
            y5_m = summarize_window(nav, tr, "2022-01-01", "2026-11-27")
            oos_m = summarize_window(nav, tr, "2024-01-01", "2026-11-27")
            results.append({
                "variant": f"EX:{ex_mode}|{v_name}", "gate": "G2_TrendOrThrust", "s_min": 0.66,
                "is_n": is_m.get("n_trades"), "is_ret": is_m.get("ret_pct"), "is_exc": is_m.get("excess_pct"), "is_wr": is_m.get("wr_pct"), "is_mdd": is_m.get("mdd_pct"),
                "y5_n": y5_m.get("n_trades"), "y5_ret": y5_m.get("ret_pct"), "y5_exc": y5_m.get("excess_pct"), "y5_wr": y5_m.get("wr_pct"), "y5_mean": y5_m.get("mean_trade_pct"), "y5_mdd": y5_m.get("mdd_pct"), "y5_calmar": y5_m.get("calmar"),
                "oos_n": oos_m.get("n_trades"), "oos_ret": oos_m.get("ret_pct"), "oos_exc": oos_m.get("excess_pct"), "oos_wr": oos_m.get("wr_pct"),
            })

    (CUR_DIR / "_ablation_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    rss_end = assert_hygiene_and_rss(tag="ablation_end")
    print(f"[Done] configs={len(results)} PeakRSS={rss_end} MB elapsed={time.time()-t0:.1f}s")
    for r in results:
        print(
            f"{r['variant']:22s} | {r['gate']:16s} | s={r['s_min']:.2f} | "
            f"IS: n={r['is_n']} ret={r['is_ret']}% exc={r['is_exc']}% wr={r['is_wr']}% mdd={r['is_mdd']}% | "
            f"5Y: n={r['y5_n']} ret={r['y5_ret']}% exc={r['y5_exc']}% wr={r['y5_wr']}% mean={r['y5_mean']}% cal={r['y5_calmar']} | "
            f"OOS24-26: ret={r['oos_ret']}%"
        )


if __name__ == "__main__":
    main()

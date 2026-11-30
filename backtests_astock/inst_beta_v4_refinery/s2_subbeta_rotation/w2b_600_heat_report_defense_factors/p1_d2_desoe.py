#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p1_d2_desoe.py
Domain 2 (95 factors, `10y_full`):
De-SOE-drag 246-column `s2_sw2_sw3_daily_pit_2016_2026.parquet` microstructure & diffusion:
de-dragged SW2/SW3 ranks (`desoe_strength`, `ex3_minus_cap_20d`, `med_ret`), breadth acceleration,
Dragon-1 (`top5_strong_ret`) -> Dragon-3 (`ex_top3`/`med_ret`) transmission lag,
anti-old-king climax (`top3_mv_concentration`, `ind_ret20_disp`, crowded peak veto), and turnover share Z60.
Uses ONLY 10-year price/volume/breadth columns (cols 0..93) for clean 10-year coverage & 0.0 trunc diff.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from s2_w2b_common import (
    S2_W1A_DIR,
    DiskArrayStore,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    lag_mat,
    sel_rows,
)


def _load_sw23_pit_tables(ctx: dict, sw2_names: list[str], sw3_names: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Read strictly 10-year price/breadth/de-SOE columns from `s2_sw2_sw3_daily_pit_2016_2026.parquet`
    filtered `trade_date <= cutoff` and aligned onto `(T_ev, K_sw2/K_sw3)`.
    """
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    d_ev_i = ctx["d_ev_to_i"]
    T_ev = ctx["T_ev"]

    cols_val = [
        "ind_float_mv_yi", "top3_mv_concentration",
        "ew_ret_5d", "ew_ret_20d", "ex_top3_ew_ret_1d", "ex_top3_ew_ret_5d", "ex_top3_ew_ret_10d",
        "ex_top3_ew_ret_20d", "ex_top3_ew_ret_60d", "ex_top3_ew_ret_120d",
        "med_ret_5d", "med_ret_10d", "med_ret_20d", "med_ret_60d",
        "top5_amt_ret_5d", "top5_amt_ret_10d", "top5_amt_ret_20d", "top5_amt_ret_60d",
        "top5_strong_ret_1d", "top5_strong_ret_5d", "top5_strong_ret_20d",
        "cap_w_ret_20d", "ex3_minus_cap_20d",
        "ind_amt_share", "ind_amt_share_5d", "ind_amt_share_20d", "ind_amt_share_60d",
        "ind_amt_surge_1v20", "ind_amt_surge_5v20", "ind_amt_surge_20v60",
        "ind_amt_share_surge_5v60", "ind_amt_share_surge_20v60", "ind_amt_share_z60",
        "pct_above_ma5", "pct_above_ma10", "pct_above_ma20", "ex_top3_pct_above_ma20",
        "pct_above_ma60", "pct_above_ma20_chg5d", "up_ratio_1d", "zt_pct_1d", "zt_cnt_5d",
        "new_high_20d_pct", "new_high_60d_pct", "ind_ret20_disp",
        "cs_rank_ex3_ret5", "cs_rank_ex3_ret20", "cs_rank_ex3_ret60",
        "cs_rank_med_ret20", "cs_rank_top5amt_ret20", "cs_rank_amt_share_5v60",
        "cs_rank_amt_surge_20v60", "cs_rank_pct_ma20", "cs_rank_zt_pct",
        "desoe_strength_5d", "desoe_strength_20d", "desoe_strength_rank",
        "desoe_strength_20d_t1", "desoe_strength_rank_t1", "ex_top3_ew_ret_20d_t1",
        "pct_above_ma20_t1", "ind_amt_surge_20v60_t1",
    ]
    mkt_cols = ["mkt_sw2_ret20_disp", "mkt_sw2_top3_jaccard_5d", "mkt_sw2_top3_jaccard_20d"]

    sw2_map = {s: i for i, s in enumerate(sw2_names)}
    sw3_map = {s: i for i, s in enumerate(sw3_names)}
    K2, K3 = len(sw2_names) + 1, len(sw3_names) + 1

    g2 = {c: np.full((T_ev, K2), np.nan, dtype=np.float32) for c in cols_val}
    g3 = {c: np.full((T_ev, K3), np.nan, dtype=np.float32) for c in cols_val}
    mkt1d = {c: np.full(T_ev, np.nan, dtype=np.float32) for c in mkt_cols}

    pf = pq.ParquetFile(S2_W1A_DIR / "s2_sw2_sw3_daily_pit_2016_2026.parquet")
    avail = set(pf.schema_arrow.names)
    read_c = ["trade_date", "layer", "ind_name"] + [c for c in cols_val + mkt_cols if c in avail]
    for bi, batch in enumerate(pf.iter_batches(batch_size=80_000, columns=read_c)):
        df = batch.to_pandas()
        df = df[df["trade_date"] <= cutoff]
        if not len(df):
            continue
        df["di"] = df["trade_date"].map(d_ev_i).fillna(-1).astype(np.int32)
        df = df[df["di"] >= 0]
        if not len(df):
            continue
        for lyr, kmap, g_out in (("SW2", sw2_map, g2), ("SW3", sw3_map, g3)):
            sub = df[df["layer"] == lyr]
            if not len(sub):
                continue
            ki = sub["ind_name"].map(kmap).fillna(-1).to_numpy(np.int32)
            ok = ki >= 0
            if ok.any():
                di_o, ki_o = sub["di"].to_numpy(np.int32)[ok], ki[ok]
                for c in cols_val:
                    if c in sub.columns:
                        g_out[c][di_o, ki_o] = sub[c].to_numpy(np.float32)[ok]
                if lyr == "SW2":
                    for mc in mkt_cols:
                        if mc in sub.columns:
                            mkt1d[mc][di_o] = sub[mc].to_numpy(np.float32)[ok]
        if (bi & 3) == 3:
            pa.default_memory_pool().release_unused()
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Pre-compute backward temporal deltas on daily (T_ev, K2/K3) BEFORE slicing to `out_idx`!
    for g in (g2, g3):
        g["desoe_5d_chg5"] = (g["desoe_strength_5d"] - lag_mat(g["desoe_strength_5d"], 5)).astype(np.float32)
        g["desoe_20d_chg5"] = (g["desoe_strength_20d"] - lag_mat(g["desoe_strength_20d"], 5)).astype(np.float32)
        g["ex3_pma20_chg5"] = (g["ex_top3_pct_above_ma20"] - lag_mat(g["ex_top3_pct_above_ma20"], 5)).astype(np.float32)
        g["pma20_accel5"] = (g["pct_above_ma20_chg5d"] - lag_mat(g["pct_above_ma20_chg5d"], 5)).astype(np.float32)
        g["pma10_chg5"] = (g["pct_above_ma10"] - lag_mat(g["pct_above_ma10"], 5)).astype(np.float32)
        g["nh20_chg5"] = (g["new_high_20d_pct"] - lag_mat(g["new_high_20d_pct"], 5)).astype(np.float32)
        g["top5_str20_lag5"] = lag_mat(g["top5_strong_ret_20d"], 5)
        g["top5_amt20_lag5"] = lag_mat(g["top5_amt_ret_20d"], 5)
        g["ex3_minus_cap_chg5"] = (g["ex3_minus_cap_20d"] - lag_mat(g["ex3_minus_cap_20d"], 5)).astype(np.float32)
        g["amt_sh_z60_chg5"] = (g["ind_amt_share_z60"] - lag_mat(g["ind_amt_share_z60"], 5)).astype(np.float32)
        g["ex3_ex_ew_20"] = (g["ex_top3_ew_ret_20d"] - g["ew_ret_20d"]).astype(np.float32)
        g["top5amt_minus_med20"] = (g["top5_amt_ret_20d"] - g["med_ret_20d"]).astype(np.float32)
        g["top5str_minus_med20"] = (g["top5_strong_ret_20d"] - g["med_ret_20d"]).astype(np.float32)
        g["ex3_pma20_minus_pma20"] = (g["ex_top3_pct_above_ma20"] - g["pct_above_ma20"]).astype(np.float32)
        g["implied_leader_fmv"] = (g["ind_float_mv_yi"] * np.clip(g["top3_mv_concentration"], 0.05, 1.0) / 3.0).astype(np.float32)

    return g2, g3, mkt1d


def build_domain2_desoe(ctx: dict, collector: FactorCollector, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Build 95 strictly PIT De-SOE-drag SW2/SW3 microstructure & diffusion factors (`10y_full`)."""
    t0 = time.time()
    print("[S2-W2B-P1] Building Domain 2 (B2_DeSOE_SW23_Micro_Diff, 95 factors)...", flush=True)
    trad_e = ds["trad_e"]
    ht_e = ds["ht_e"]
    sw2_e = ds["sw2_e"]
    sw3_e = ds["sw3_e"]
    vocab = ds.get("vocab")
    sw2_n, sw3_n = vocab["sw2"], vocab["sw3"]
    unk2, unk3 = vocab["unk2"], vocab["unk3"]
    M, N = ht_e.shape
    rows_m = np.arange(M, dtype=np.int32)[:, None]

    g2, g3, mkt1d = _load_sw23_pit_tables(ctx, sw2_n, sw3_n)
    if out_idx is not None:
        for g in (g2, g3):
            for ck_nm in list(g.keys()):
                g[ck_nm] = g[ck_nm][out_idx].copy()
        for mc in list(mkt1d.keys()):
            mkt1d[mc] = mkt1d[mc][out_idx].copy()
        gc.collect()

    sw2_idx = np.where((sw2_e >= 0) & (sw2_e < len(sw2_n)), sw2_e, len(sw2_n)).astype(np.int16)
    sw3_idx = np.where((sw3_e >= 0) & (sw3_e < len(sw3_n)), sw3_e, len(sw3_n)).astype(np.int16)

    def _b2(col: str) -> np.ndarray:
        return np.where(ht_e & (sw2_e != unk2), g2[col][rows_m, sw2_idx], np.nan).astype(np.float32)

    def _b3(col: str) -> np.ndarray:
        return np.where(ht_e & (sw3_e != unk3), g3[col][rows_m, sw3_idx], np.nan).astype(np.float32)

    def _m1(col: str) -> np.ndarray:
        return mkt1d[col][:, None].astype(np.float32)

    def _emit(nm: str, mat: np.ndarray, desc: str = "", gr: str = "continuous") -> None:
        collector.add(nm, "B2_DeSOE_SW23_Micro_Diff", np.where(ht_e, mat, np.nan).astype(np.float32), desc, gr, "10y_full")

    # Fetch arrays lazily via DiskArrayStore (`max_ram_items=2`) instead of holding 11 full (M, N) matrices in RAM
    def _d(key: str) -> np.ndarray:
        return ds[key]

    # === 2A: De-SOE Industry Strength & Ranks (22 factors) ===
    sw2_ds20 = _b2("desoe_strength_20d")
    sw3_ds20 = _b3("desoe_strength_20d")
    sw2_ds_rk = _b2("desoe_strength_rank")
    sw3_ds_rk = _b3("desoe_strength_rank")
    sw2_ex3_cap = _b2("ex3_minus_cap_20d")
    sw3_ex3_cap = _b3("ex3_minus_cap_20d")

    _emit("b2_sw2_desoe_str_5d", _b2("desoe_strength_5d"), "SW2 de-SOE 5d composite strength")
    _emit("b2_sw2_desoe_str_20d", sw2_ds20, "SW2 de-SOE 20d composite strength")
    _emit("b2_sw2_desoe_str_rk", sw2_ds_rk, "SW2 de-SOE strength percentile rank")
    _emit("b2_sw2_desoe_20d_t1", _b2("desoe_strength_20d_t1"), "SW2 de-SOE 20d strength t1")
    _emit("b2_sw2_desoe_rk_t1", _b2("desoe_strength_rank_t1"), "SW2 de-SOE strength rank t1")
    _emit("b2_sw2_desoe_5d_chg5", _b2("desoe_5d_chg5"), "SW2 de-SOE 5d strength acceleration")
    _emit("b2_sw2_desoe_20d_chg5", _b2("desoe_20d_chg5"), "SW2 de-SOE 20d strength 5d slope")
    _emit("b2_sw3_desoe_str_5d", _b3("desoe_strength_5d"), "SW3 de-SOE 5d composite strength")
    _emit("b2_sw3_desoe_str_20d", sw3_ds20, "SW3 de-SOE 20d composite strength")
    _emit("b2_sw3_desoe_str_rk", sw3_ds_rk, "SW3 de-SOE strength percentile rank")
    _emit("b2_sw3_desoe_5d_chg5", _b3("desoe_5d_chg5"), "SW3 de-SOE 5d strength acceleration")
    _emit("b2_sw3_minus_sw2_desoe_rk", sw3_ds_rk - sw2_ds_rk, "SW3 minus SW2 de-SOE rank spread")
    _emit("b2_sw2_ex3_minus_cap_20d", sw2_ex3_cap, "SW2 ex-top3 EW minus cap-weighted 20d return (anti-SOE drag)")
    _emit("b2_sw3_ex3_minus_cap_20d", sw3_ex3_cap, "SW3 ex-top3 EW minus cap-weighted 20d return")
    _emit("b2_sw2_ex3_minus_cap_chg5", _b2("ex3_minus_cap_chg5"), "SW2 ex3-minus-cap 5d shift")
    _emit("b2_sw2_ex3_ex_ew_20d", _b2("ex3_ex_ew_20"), "SW2 ex-top3 EW minus all-stock EW 20d")
    _emit("b2_sw2_cs_rk_ex3_r20", _b2("cs_rank_ex3_ret20"), "SW2 cross-sect rank of ex-top3 20d ret")
    _emit("b2_sw2_cs_rk_ex3_r60", _b2("cs_rank_ex3_ret60"), "SW2 cross-sect rank of ex-top3 60d ret")
    _emit("b2_sw3_cs_rk_ex3_r20", _b3("cs_rank_ex3_ret20"), "SW3 cross-sect rank of ex-top3 20d ret")
    _emit("b2_sw2_cs_rk_med_r20", _b2("cs_rank_med_ret20"), "SW2 cross-sect rank of median member 20d ret")
    _emit("b2_sw3_cs_rk_med_r20", _b3("cs_rank_med_ret20"), "SW3 cross-sect rank of median member 20d ret")
    _emit("b2_sw2_cs_rk_t5amt_r20", _b2("cs_rank_top5amt_ret20"), "SW2 cross-sect rank of top5-amount 20d ret")
    del sw2_ds20, sw3_ds20
    gc.collect()

    # === 2B: Industry Breadth Acceleration & New High Diffusion (20 factors) ===
    sw2_pma20 = _b2("pct_above_ma20")
    sw2_ex3_pma20 = _b2("ex_top3_pct_above_ma20")
    sw3_pma20 = _b3("pct_above_ma20")
    sw3_ex3_pma20 = _b3("ex_top3_pct_above_ma20")
    sw2_pma20_c5 = _b2("pct_above_ma20_chg5d")
    sw3_pma20_c5 = _b3("pct_above_ma20_chg5d")
    sw2_nh20 = _b2("new_high_20d_pct")
    sw3_nh20 = _b3("new_high_20d_pct")

    _emit("b2_sw2_ex3_pct_ma20", sw2_ex3_pma20, "SW2 ex-top3 share above MA20")
    _emit("b2_sw3_ex3_pct_ma20", sw3_ex3_pma20, "SW3 ex-top3 share above MA20")
    _emit("b2_sw2_ex3_pma20_chg5", _b2("ex3_pma20_chg5"), "SW2 ex-top3 breadth above MA20 5d jump")
    _emit("b2_sw3_ex3_pma20_chg5", _b3("ex3_pma20_chg5"), "SW3 ex-top3 breadth above MA20 5d jump")
    _emit("b2_sw2_ex3_pma20_minus_all", _b2("ex3_pma20_minus_pma20"), "SW2 ex-top3 breadth minus headline breadth")
    _emit("b2_sw2_pma20_accel5", _b2("pma20_accel5"), "SW2 MA20 breadth 5d second-derivative accel")
    _emit("b2_sw2_pma10_chg5", _b2("pma10_chg5"), "SW2 MA10 breadth 5d change")
    _emit("b2_sw2_pct_ma5", _b2("pct_above_ma5"), "SW2 fast share above MA5")
    _emit("b2_sw2_up_ratio_1d", _b2("up_ratio_1d"), "SW2 daily advance ratio")
    _emit("b2_sw2_zt_pct_1d", _b2("zt_pct_1d"), "SW2 daily limit-up pct")
    _emit("b2_sw3_zt_pct_1d", _b3("zt_pct_1d"), "SW3 daily limit-up pct")
    _emit("b2_sw2_zt_cnt_5d", _b2("zt_cnt_5d"), "SW2 5d cumulative limit-up count")
    _emit("b2_sw2_nh20_pct", sw2_nh20, "SW2 20d new-high stock pct")
    _emit("b2_sw3_nh20_pct", sw3_nh20, "SW3 20d new-high stock pct")
    _emit("b2_sw2_nh60_pct", _b2("new_high_60d_pct"), "SW2 60d new-high stock pct")
    _emit("b2_sw2_nh20_chg5", _b2("nh20_chg5"), "SW2 20d new-high pct 5d delta")
    _emit("b2_sw2_cs_rk_zt_pct", _b2("cs_rank_zt_pct"), "SW2 ZT pct cross-sect rank")
    _emit("b2_sw2_cs_rk_pma20", _b2("cs_rank_pct_ma20"), "SW2 MA20 breadth cross-sect rank")
    zone_w2 = ((sw2_pma20 >= 0.20) & (sw2_pma20 <= 0.55)).astype(np.float32)
    zone_w2_3 = ((sw3_pma20 >= 0.20) & (sw3_pma20 <= 0.55)).astype(np.float32)
    _emit("b2_sw2_wave2_breadth_20_55_slope", np.where(zone_w2 > 0, sw2_pma20_c5, 0.0).astype(np.float32), "SW2 20%-55% Wave-2 diffusion sweet spot slope")
    _emit("b2_sw3_wave2_breadth_20_55_slope", np.where(zone_w2_3 > 0, sw3_pma20_c5, 0.0).astype(np.float32), "SW3 20%-55% Wave-2 diffusion sweet spot slope")
    del sw2_pma20_c5, sw3_pma20_c5, zone_w2, zone_w2_3
    ds._lru.clear()
    gc.collect()

    # === 2C: Dragon-1 to Dragon-3 Intra-Sector Transmission Lag (22 factors) ===
    sw2_t5s20 = _b2("top5_strong_ret_20d")
    sw3_t5s20 = _b3("top5_strong_ret_20d")
    sw2_t5s5 = _b2("top5_strong_ret_5d")
    sw2_t5a20 = _b2("top5_amt_ret_20d")
    sw3_t5a20 = _b3("top5_amt_ret_20d")
    sw2_med20 = _b2("med_ret_20d")
    sw3_med20 = _b3("med_ret_20d")
    sw2_ex3_20 = _b2("ex_top3_ew_ret_20d")
    sw3_ex3_20 = _b3("ex_top3_ew_ret_20d")
    sw2_t5s20_l5 = _b2("top5_str20_lag5")
    sw3_t5s20_l5 = _b3("top5_str20_lag5")
    imp_ldr_fmv = _b2("implied_leader_fmv")
    fmv_e = _d("fmv_e")
    mv_ratio_3_10 = ((imp_ldr_fmv / np.maximum(fmv_e, 1.0) >= 3.0) & (imp_ldr_fmv / np.maximum(fmv_e, 1.0) <= 10.0) & (fmv_e >= 25.0)).astype(np.float32)
    del fmv_e

    r20_e = _d("r20_e")
    r5_e = _d("r5_e")
    lag_d1_sw2 = np.clip(sw2_t5s20 - r20_e, -0.4, 0.8).astype(np.float32)
    lag_d1_sw3 = np.clip(sw3_t5s20 - r20_e, -0.4, 0.8).astype(np.float32)
    lag_t5a_sw2 = np.clip(sw2_t5a20 - r20_e, -0.4, 0.8).astype(np.float32)
    lag_d1_5d = np.clip(sw2_t5s5 - r5_e, -0.25, 0.4).astype(np.float32)
    del r20_e, r5_e

    _emit("b2_d1_minus_stk_sw2_20d", lag_d1_sw2, "SW2 Dragon-1 top5 strong ret20 minus stock r20")
    _emit("b2_d1_minus_stk_sw3_20d", lag_d1_sw3, "SW3 Dragon-1 top5 strong ret20 minus stock r20")
    _emit("b2_d1_amt_minus_stk_sw2_20d", lag_t5a_sw2, "SW2 top5 liquid leader ret20 minus stock r20")
    _emit("b2_d1_minus_stk_sw2_5d", lag_d1_5d, "SW2 Dragon-1 top5 strong ret5 minus stock r5")
    _emit("b2_sw2_t5amt_minus_med20", _b2("top5amt_minus_med20"), "SW2 liquid leader vs median stock 20d gap")
    _emit("b2_sw2_t5str_minus_med20", _b2("top5str_minus_med20"), "SW2 Dragon-1 vs median stock 20d dispersion")
    _emit("b2_sw3_t5str_minus_med20", _b3("top5str_minus_med20"), "SW3 Dragon-1 vs median stock 20d dispersion")
    rk_spk5 = _d("rk_spk5")
    _emit("b2_sw2_d1_brk_x_follower_spk", np.where(sw2_t5s20 >= 0.12, lag_d1_sw2 * rk_spk5, 0.0).astype(np.float32), "Dragon-1>=12% breakout -> follower vol ignition")
    _emit("b2_sw3_d1_brk_x_follower_spk", np.where(sw3_t5s20 >= 0.12, lag_d1_sw3 * rk_spk5, 0.0).astype(np.float32), "SW3 Dragon-1>=12% -> follower vol ignition")
    del rk_spk5
    _emit("b2_sw2_d1_lag5_x_ex3_br_rise", cs_rank_pct(sw2_t5s20_l5, trad_e) * cs_rank_pct(_b2("ex3_pma20_chg5"), trad_e), "Lagged 5d SW2 Dragon-1 x rising ex-top3 breadth")
    _emit("b2_sw3_d1_lag5_x_ex3_br_rise", cs_rank_pct(sw3_t5s20_l5, trad_e) * cs_rank_pct(_b3("ex3_pma20_chg5"), trad_e), "Lagged 5d SW3 Dragon-1 x rising ex-top3 breadth")
    _emit("b2_sw2_d1_x_follower_r5_pos", cs_rank_pct(lag_d1_sw2, trad_e) * _d("rk_r5") * (_d("r5_e") > 0.0).astype(np.float32), "Dragon-1 catchup gap x stock T0 5d positive launch")
    _emit("b2_sw2_d1_x_mv_3_10x", (0.2 + 0.8 * mv_ratio_3_10) * cs_rank_pct(lag_d1_sw2, trad_e), "3x-10x smaller MV than SW2 top3 leader x catchup gap")
    _emit("b2_sw3_minus_sw2_ex3_r20", sw3_ex3_20 - sw2_ex3_20, "SW3 minus SW2 ex-top3 20d return spread")
    _emit("b2_sw3_minus_sw2_med_r20", sw3_med20 - sw2_med20, "SW3 minus SW2 median 20d return spread")
    _emit("b2_sw2_t5a_x_ex3_gap", cs_rank_pct(sw2_t5a20, trad_e) * cs_rank_pct(sw2_ex3_20 - sw2_t5a20, trad_e), "SW2 top5amt strength x ex-top3 catchup vs top5amt")
    _emit("b2_sw2_med10_vs_t5a10", _b2("med_ret_10d") - _b2("top5_amt_ret_10d"), "SW2 10d median vs top5amt diffusion speed")
    _emit("b2_sw3_med10_vs_t5a10", _b3("med_ret_10d") - _b3("top5_amt_ret_10d"), "SW3 10d median vs top5amt diffusion speed")
    rk_dd60 = _d("rk_dd60")
    _emit("b2_sw2_ex3_10d_x_stk_dd60", cs_rank_pct(_b2("ex_top3_ew_ret_10d"), trad_e) * rk_dd60, "SW2 ex-top3 10d strength x stock dd60 pullback")
    _emit("b2_sw3_ex3_10d_x_stk_dd60", cs_rank_pct(_b3("ex_top3_ew_ret_10d"), trad_e) * rk_dd60, "SW3 ex-top3 10d strength x stock dd60 pullback")
    del rk_dd60
    in_sw2_r20 = _d("in_sw2_r20")
    _emit("b2_sw2_ex3_5d_x_in_sw2_mid", cs_rank_pct(_b2("ex_top3_ew_ret_5d"), trad_e) * (0.2 + 0.8 * ((in_sw2_r20 >= 0.30) & (in_sw2_r20 <= 0.75)).astype(np.float32)), "SW2 ex-top3 5d strength x intra-SW2 mid-rank")
    _emit("b2_sw2_d1_lag_x_prevldr", cs_rank_pct(sw2_t5s20, trad_e) * (1.0 - in_sw2_r20) * _d("prev_ldr"), "SW2 Dragon-1 strength x lagging prev_leader rebound")
    del sw2_t5s20, sw3_t5s20, sw2_t5s5, sw2_t5a20, sw3_t5a20, sw2_med20, sw3_med20, sw2_ex3_20, sw3_ex3_20, in_sw2_r20
    del sw2_t5s20_l5, sw3_t5s20_l5, imp_ldr_fmv, mv_ratio_3_10, lag_d1_sw2, lag_d1_sw3, lag_t5a_sw2, lag_d1_5d
    ds._lru.clear()
    gc.collect()

    # === 2D: Anti-Old-King Climax & Crowding Avoidance (16 factors) ===
    sw2_top3_conc = _b2("top3_mv_concentration")
    sw3_top3_conc = _b3("top3_mv_concentration")
    sw2_disp20 = _b2("ind_ret20_disp")
    sw3_disp20 = _b3("ind_ret20_disp")
    sw2_nh60 = _b2("new_high_60d_pct")
    mkt_disp20 = _m1("mkt_sw2_ret20_disp")
    mkt_jacc5 = _m1("mkt_sw2_top3_jaccard_5d")
    mkt_jacc20 = _m1("mkt_sw2_top3_jaccard_20d")
    in_sw2_r20 = _d("in_sw2_r20")
    rk_r20 = _d("rk_r20")
    r5_e = _d("r5_e")
    fmv_e = _d("fmv_e")

    _emit("b2_sw2_top3_mv_conc", sw2_top3_conc, "SW2 top-3 MV concentration")
    _emit("b2_sw3_top3_mv_conc", sw3_top3_conc, "SW3 top-3 MV concentration")
    _emit("b2_sw2_desoe_x_dispersed_mv", sw2_ds_rk * (1.0 - np.clip(sw2_top3_conc, 0.0, 0.9)), "SW2 de-SOE rank x low MV concentration (non-monopoly)")
    _emit("b2_sw2_ret20_disp", sw2_disp20, "SW2 intra-industry 20d return dispersion")
    _emit("b2_sw3_ret20_disp", sw3_disp20, "SW3 intra-industry 20d return dispersion")
    _emit("b2_anti_wave4_crowded_veto", -((sw2_pma20 > 0.78) & (in_sw2_r20 > 0.80)).astype(np.float32), "Anti Wave-4 climax: sector breadth >78% & top-20% chased", "binary")
    _emit("b2_anti_sw3_crowded_veto", -((sw3_pma20 > 0.80) & (rk_r20 > 0.85)).astype(np.float32), "Anti SW3 crowded climax >80% breadth & top-15% r20", "binary")
    _emit("b2_anti_nh60_climax_chase", -(np.clip(sw2_nh60 - 0.35, 0.0, 0.65) * rk_r20).astype(np.float32), "Penalty: high 60d new-high sector pct x chased r20")
    _emit("b2_anti_old_king_stalled", -np.where((_b2("ex_top3_ew_ret_120d") > 0.35) & (in_sw2_r20 < 0.35) & (r5_e < 0.0), rk_r20, 0.0).astype(np.float32), "Penalty: extended 120d sector old-king breaking down")
    _emit("b2_ex3_cap_x_non_chased", cs_rank_pct(sw2_ex3_cap, trad_e) * (1.0 - 0.6 * rk_r20), "SW2 ex-top3 minus cap x anti-chased r20")
    _emit("b2_sw3_ex3_cap_x_non_chased", cs_rank_pct(sw3_ex3_cap, trad_e) * (1.0 - 0.6 * rk_r20), "SW3 ex-top3 minus cap x anti-chased r20")
    _emit("b2_sw2_disp_x_anti_climax", cs_rank_pct(sw2_disp20, trad_e) * (1.0 - sw2_nh60) * (1.0 - rk_r20), "High intra-SW2 dispersion x pre-climax pullback")
    _emit("b2_mkt_disp_x_desoe_sw2", (0.5 + 3.0 * np.clip(np.nan_to_num(mkt_disp20, 0.08), 0.0, 0.3)) * sw2_ds_rk, "Market SW2 dispersion x SW2 de-SOE rank")
    _emit("b2_mkt_jacc20_x_desoe_sw3", (0.3 + np.nan_to_num(mkt_jacc20, 0.25)) * sw3_ds_rk, "Market SW2 Jaccard20 x SW3 de-SOE rank")
    _emit("b2_mkt_fast_jacc5_x_ex3_5", (1.2 - np.nan_to_num(mkt_jacc5, 0.25)) * cs_rank_pct(_b2("ex_top3_ew_ret_5d"), trad_e), "Fast rotation low Jaccard5 x SW2 ex-top3 5d")
    _emit("b2_anti_mega_top3_crowding", -np.where((fmv_e >= 250.0) & (sw2_top3_conc >= 0.45), rk_r20, 0.0).astype(np.float32), "Penalty for mega-caps in top3-concentrated SW2")
    del sw2_top3_conc, sw3_top3_conc, sw2_disp20, sw3_disp20, sw2_nh60, sw2_pma20, sw3_pma20, r5_e, fmv_e, in_sw2_r20, rk_r20
    del sw2_ex3_pma20, sw3_ex3_pma20, sw2_ex3_cap, sw3_ex3_cap, mkt_disp20, mkt_jacc5, mkt_jacc20
    ds._lru.clear()
    gc.collect()

    # === 2E: Turnover Share Z-Scores & Liquidity Funneling (15 factors) ===
    sw2_ash_z60 = _b2("ind_amt_share_z60")
    sw3_ash_z60 = _b3("ind_amt_share_z60")
    sw2_sh_5v60 = _b2("ind_amt_share_surge_5v60")
    sw3_sh_5v60 = _b3("ind_amt_share_surge_5v60")

    _emit("b2_sw2_amt_sh_z60", sw2_ash_z60, "SW2 turnover share Z60")
    _emit("b2_sw3_amt_sh_z60", sw3_ash_z60, "SW3 turnover share Z60")
    _emit("b2_sw3_minus_sw2_ash_z60", sw3_ash_z60 - sw2_ash_z60, "SW3 minus SW2 turnover share Z60")
    _emit("b2_sw2_amt_sh_z60_chg5", _b2("amt_sh_z60_chg5"), "SW2 turnover share Z60 5d acceleration")
    _emit("b2_sw2_amt_sh_surge_5v60", sw2_sh_5v60, "SW2 turnover share 5d/60d surge")
    _emit("b2_sw3_amt_sh_surge_5v60", sw3_sh_5v60, "SW3 turnover share 5d/60d surge")
    _emit("b2_sw2_amt_sh_surge_20v60", _b2("ind_amt_share_surge_20v60"), "SW2 turnover share 20d/60d surge")
    _emit("b2_sw3_amt_sh_surge_20v60", _b3("ind_amt_share_surge_20v60"), "SW3 turnover share 20d/60d surge")
    _emit("b2_sw2_cs_rk_amt_5v60", _b2("cs_rank_amt_share_5v60"), "SW2 cross-sect rank of 5v60 share surge")
    _emit("b2_sw3_cs_rk_amt_20v60", _b3("cs_rank_amt_surge_20v60"), "SW3 cross-sect rank of 20v60 amt surge")
    _emit("b2_sw2_amt_1v20", _b2("ind_amt_surge_1v20"), "SW2 1d vs 20d raw turnover surge")
    _emit("b2_sw3_amt_5v20", _b3("ind_amt_surge_5v20"), "SW3 5d vs 20d raw turnover surge")
    _emit("b2_sw2_ash_z60_x_desoe", cs_rank_pct(sw2_ash_z60, trad_e) * sw2_ds_rk, "SW2 turnover share Z60 x de-SOE rank")
    _emit("b2_sw3_ash_z60_x_desoe", cs_rank_pct(sw3_ash_z60, trad_e) * sw3_ds_rk, "SW3 turnover share Z60 x de-SOE rank")
    in_sw2_r20 = _d("in_sw2_r20")
    rk_r20 = _d("rk_r20")
    _emit("b2_sw2_liq_funnel_x_in_sw2_mid", cs_rank_pct(sw2_sh_5v60, trad_e) * (0.2 + 0.8 * ((in_sw2_r20 >= 0.35) & (in_sw2_r20 <= 0.80)).astype(np.float32)) * (1.0 - 0.4 * rk_r20), "SW2 5v60 liquidity funnel x mid-army anti-chase")
    del in_sw2_r20, rk_r20, sw2_ds_rk, sw3_ds_rk

    del g2, g3, mkt1d, sw2_idx, sw3_idx
    gc.collect()
    check_mem("W2B_P1_Domain2")
    print(f"[S2-W2B-P1 D2 DONE] total={len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)

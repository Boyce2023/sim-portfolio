#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_q8_cube_and_t2_engine.py — Q8 Gate 1, Causal Table 2 Dual-Layer Engine & Exec Cube.

Strictly enforces:
  - Zero yfinance (D12).
  - Zero 7 forward label columns (`fwd_*`).
  - Strictly causal <= cutoff (no future rows ever loaded when cutoff=2025-06-30 or 2024-12-31).
  - Memory-safe pyarrow streaming with system memory pool (Peak RSS <= 1600 MB).
  - Relativized monetary fields (divided by mkt_amt_yi or real_free_mcap_yi, zero hardcoded yuan).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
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
pa.set_memory_pool(pa.system_memory_pool())
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

WORK_DIR = Path(__file__).resolve().parent
SIM_DIR = WORK_DIR.parent.parent.parent
DATA_DIR = SIM_DIR / "data"
FS_DIR = DATA_DIR / "feature_store"
CACHE_DIR = WORK_DIR / "_cache"

TABLE1_PARQ = FS_DIR / "stock_flow_chip_pit.parquet"
TABLE2_PARQ = FS_DIR / "mainline_reflexivity_pit.parquet"
AD_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
CSI300_PARQ = SIM_DIR / "backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
RES_CACHE = SIM_DIR / "backtests_astock/rd_money_info_mainline_resonance_20261203/_cache"
RES_DIR = SIM_DIR / "backtests_astock/rd_money_info_mainline_resonance_20261203"

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})

QUAD_MAP = {
    "Q0_Neutral": 0.0,
    "Q1_Resonance": 1.0,
    "Q2_StealthFlow": 2.0,
    "Q3_EmptyNoise": 3.0,
    "Q4_BleedSource": 4.0,
}

T2_PANEL_COLS = [
    "n_const", "amt_yi", "mkt_amt_yi", "amt_share", "amt_surge_20d",
    "F_amt_share_1d_chg", "F_amt_share_2d_chg",
    "F_up_dn_spread_yi", "F_up_dn_spread_ratio", "F_up_dn_spread_ratio_2d", "F_up_dn_spread_2d_bps",
    "F_rel_spread_ratio", "F_rel_spread_ratio_2d",
    "F_big_core_up", "F_big_core_up5", "F_big_core_dn", "F_big_core_net", "F_big_core_up_2d",
    "F_zt_1d", "F_zt_breadth_2d", "F_20cm_elastic_cnt_2d",
    "F_early_seal_cnt_2d", "F_early_seal_ratio_2d", "F_consec_zt_2d",
    "F_lhb_inst_cnt_2d", "F_lhb_inst_net_2d_yi",
    "F_beacon_20cm_08_cnt_2d", "F_beacon_20cm_05_cnt_2d", "F_beacon_20cm_08_net_2d_yi",
    "margin_avail_flag", "F_margin_net_2d_chg",
    "F_rel_strength_1d", "F_rel_strength_2d",
    "ex_5d_prior", "ex_10d_prior", "theme_r1", "theme_rel_5d", "theme_rel_10d",
    "other_top1_r1", "other_top1_zt_amt_share", "other_top1_yizi_amt_share",
    "ext_zt_amt_share", "ext_yizi_amt_share", "ext_yizi_cnt",
    "flash_avail_flag", "flash_cnt_1d", "F_flash_1d_z60", "F_news_delta_5d", "F_news_delta_7d",
    "F_ir_cnt_5d", "F_ir_z60", "F_broker_z60",
    "us_ret_1d", "F_us_decouple_signal", "F_reg_suppression_5d", "F_rotation_velocity",
    "F_catalyst_waves_10d", "F_news_to_flow_spiral", "F_spiral_break_alert",
    "F_diffusion_new_5d", "F_diffusion_relay_5d",
    "rk_amt_sh_2d_chg", "rk_spread_2d", "rk_rel_2d", "rk_rot_vel",
    "score_track1_info", "score_track2_money", "score_track3_static", "score_track4_reflex", "score_t4_no_brk_pen",
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _npz_tag(cutoff: str) -> str:
    if cutoff <= "2024-12-31":
        return "20241231"
    return "20261202"


def load_table2_dual_ctx(cutoff: str = "2025-06-30") -> dict[str, Any]:
    """Load Table 2 strictly <= cutoff (ZERO fwd_* cols) and compute causal 6-subengine matrices."""
    cutoff = str(cutoff)[:10]
    pf = pq.ParquetFile(TABLE2_PARQ)
    schema_cols = pf.schema.names
    needed = {"trade_date", "theme_layer", "theme_id", "quadrant"} | set(T2_PANEL_COLS)
    use_cols = [c for c in schema_cols if c in needed and c not in FORBIDDEN_FWD_COLS]
    assert FORBIDDEN_FWD_COLS.isdisjoint(use_cols), "FORBIDDEN FWD COLS PRESENT"

    npz_p = RES_CACHE / f"stock_theme_pit_{_npz_tag(cutoff)}.npz"
    npz = np.load(npz_p, allow_pickle=True)
    cal = [str(d) for d in npz["cal"] if str(d) <= cutoff]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    codes = [str(c).zfill(6) for c in npz["codes"]]
    c2j = {c: j for j, c in enumerate(codes)}
    sw2_list = [str(x) for x in npz["sw2_list"]]
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    sub_ids = [str(x) for x in npz["sub_ids"]]
    sub_to_idx = {s: i for i, s in enumerate(sub_ids)}
    sub_names = [str(x) for x in npz["sub_names"]]
    stock_sw2 = npz["stock_sw2"][:T].copy()
    sub_mask = npz["sub_mask"][:T].copy()
    del npz
    gc.collect()

    sw2_mats: dict[str, np.ndarray] = {}
    sub_mats: dict[str, np.ndarray] = {}

    if cutoff == "2024-12-31":
        if str(RES_DIR) not in sys.path:
            sys.path.insert(0, str(RES_DIR))
        import step2_scorecard_and_ablation as s2  # noqa: E402
        p_tr = pd.read_parquet(RES_CACHE / "panel_pit_trunc2024.parquet")
        df = s2.score_panel_all_tracks(p_tr)
        df = df[[c for c in df.columns if (c not in FORBIDDEN_FWD_COLS) and (c in use_cols or c == "quadrant")]].copy()
        del p_tr
        df = df[df["trade_date"].astype(str) <= cutoff].copy()
        assert FORBIDDEN_FWD_COLS.isdisjoint(df.columns), "FWD COLS LEAKED"
        df["q_code"] = df["quadrant"].map(QUAD_MAP).fillna(0.0).astype(np.float32)
        panel_cols = [c for c in T2_PANEL_COLS if c in df.columns] + ["q_code"]
        for layer, id_map, target_mats in [("SW2", sw2_to_idx, sw2_mats), ("SUB_THEME", sub_to_idx, sub_mats)]:
            K = len(id_map)
            sub_df = df[df["theme_layer"] == layer]
            ti = sub_df["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
            ki = sub_df["theme_id"].astype(str).map(id_map).fillna(-1).to_numpy(np.int32)
            ok = (ti >= 0) & (ki >= 0)
            ti, ki = ti[ok], ki[ok]
            for col in panel_cols:
                arr = np.full((T, K), np.nan, dtype=np.float32)
                arr[ti, ki] = pd.to_numeric(sub_df[col], errors="coerce").to_numpy(np.float32)[ok]
                target_mats[col] = arr
        del df
    else:
        meta_tbl = pq.read_table(TABLE2_PARQ, columns=["trade_date", "theme_layer", "theme_id", "quadrant"], use_threads=False)
        meta_df = meta_tbl.to_pandas()
        del meta_tbl
        pa.default_memory_pool().release_unused()
        m_dt = (meta_df["trade_date"].astype(str) <= cutoff).to_numpy()
        layer_arr = meta_df["theme_layer"].astype(str).to_numpy()
        td_s = meta_df["trade_date"].astype(str)
        tid_s = meta_df["theme_id"].astype(str)
        q_code_all = meta_df["quadrant"].map(QUAD_MAP).fillna(0.0).to_numpy(np.float32)
        del meta_df

        layer_index: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int, dict[str, np.ndarray]]] = {}
        for layer, id_map, target_mats in [("SW2", sw2_to_idx, sw2_mats), ("SUB_THEME", sub_to_idx, sub_mats)]:
            K = len(id_map)
            m_l = m_dt & (layer_arr == layer)
            row_l = np.flatnonzero(m_l)
            ti_raw = td_s.iloc[row_l].map(d2i).fillna(-1).to_numpy(np.int32)
            ki_raw = tid_s.iloc[row_l].map(id_map).fillna(-1).to_numpy(np.int32)
            ok = (ti_raw >= 0) & (ki_raw >= 0)
            row_ok, ti_ok, ki_ok = row_l[ok], ti_raw[ok], ki_raw[ok]
            arr_q = np.full((T, K), np.nan, dtype=np.float32)
            arr_q[ti_ok, ki_ok] = q_code_all[row_ok]
            target_mats["q_code"] = arr_q
            layer_index[layer] = (row_ok, ti_ok, ki_ok, K, target_mats)
        del td_s, tid_s, q_code_all, m_dt, layer_arr
        gc.collect()

        panel_cols = [c for c in T2_PANEL_COLS if c in use_cols]
        assert FORBIDDEN_FWD_COLS.isdisjoint(panel_cols), "FWD COLS LEAKED"
        for i0 in range(0, len(panel_cols), 15):
            c_chunk = panel_cols[i0 : i0 + 15]
            tbl_c = pq.read_table(TABLE2_PARQ, columns=c_chunk, use_threads=False)
            for col in c_chunk:
                vals_all = np.asarray(tbl_c[col].to_numpy(zero_copy_only=False), dtype=np.float32)
                for _ly, (row_ok, ti_ok, ki_ok, K, target_mats) in layer_index.items():
                    arr = np.full((T, K), np.nan, dtype=np.float32)
                    arr[ti_ok, ki_ok] = vals_all[row_ok]
                    target_mats[col] = arr
            del tbl_c
            pa.default_memory_pool().release_unused()
            gc.collect()

    pa.default_memory_pool().release_unused()
    gc.collect()

    def _enrich_mats(mats: dict[str, np.ndarray], K: int) -> dict[str, np.ndarray]:

        # Relativized monetary metrics (Iron Law 1: divide by mkt_amt_yi, ZERO fixed yuan)
        mkt = np.maximum(np.nan_to_num(mats["mkt_amt_yi"], nan=10000.0), 1000.0)
        nconst = np.maximum(np.nan_to_num(mats["n_const"], nan=1.0), 1.0)
        mats["rel_lhb_net_bps"] = (np.nan_to_num(mats["F_lhb_inst_net_2d_yi"], nan=0.0) / mkt * 1e4).astype(np.float32)
        mats["rel_bcn08_net_bps"] = (np.nan_to_num(mats["F_beacon_20cm_08_net_2d_yi"], nan=0.0) / mkt * 1e4).astype(np.float32)
        mats["rel_up_dn_bps"] = (np.nan_to_num(mats["F_up_dn_spread_yi"], nan=0.0) / mkt * 1e4).astype(np.float32)
        mats["big_core_net_rate"] = (np.nan_to_num(mats["F_big_core_net"], nan=0.0) / nconst).astype(np.float32)
        mats["zt_rate_2d"] = (np.nan_to_num(mats["F_zt_breadth_2d"], nan=0.0) / nconst).astype(np.float32)

        # Strictly causal state transitions & multi-day spiral dynamics (<= t)
        qc = np.nan_to_num(mats["q_code"], nan=0.0)
        sp = np.nan_to_num(mats["F_news_to_flow_spiral"], nan=0.0)
        wv = np.nan_to_num(mats["F_catalyst_waves_10d"], nan=0.0)
        brk = np.nan_to_num(mats["F_spiral_break_alert"], nan=0.0) > 0.5
        rsp2 = np.nan_to_num(mats["F_rel_spread_ratio_2d"], nan=0.0)
        ash = np.nan_to_num(mats["amt_share"], nan=0.0)
        bcn8 = np.nan_to_num(mats["F_beacon_20cm_08_cnt_2d"], nan=0.0)
        lhb_bps = mats["rel_lhb_net_bps"]

        q_prev1 = np.zeros((T, K), dtype=np.float32); q_prev1[1:] = qc[:-1]
        had_q2_3d = np.zeros((T, K), dtype=bool)
        had_q1_3d = np.zeros((T, K), dtype=bool)
        had_q1q2_3d = np.zeros((T, K), dtype=bool)
        had_brk_3d = np.zeros((T, K), dtype=bool)
        for lag in (1, 2, 3):
            ql = np.zeros((T, K), dtype=np.float32); ql[lag:] = qc[:-lag]
            had_q2_3d |= (ql == 2.0)
            had_q1_3d |= (ql == 1.0)
            had_q1q2_3d |= ((ql == 1.0) | (ql == 2.0))
            bl = np.zeros((T, K), dtype=bool); bl[lag:] = brk[:-lag]
            had_brk_3d |= bl

        q1_streak = np.zeros((T, K), dtype=np.float32)
        q2_streak = np.zeros((T, K), dtype=np.float32)
        q1q2_streak = np.zeros((T, K), dtype=np.float32)
        for t in range(T):
            is1 = (qc[t] == 1.0)
            is2 = (qc[t] == 2.0)
            is12 = is1 | is2
            if t == 0:
                q1_streak[t] = is1.astype(np.float32)
                q2_streak[t] = is2.astype(np.float32)
                q1q2_streak[t] = is12.astype(np.float32)
            else:
                q1_streak[t] = np.where(is1, q1_streak[t - 1] + 1.0, 0.0)
                q2_streak[t] = np.where(is2, q2_streak[t - 1] + 1.0, 0.0)
                q1q2_streak[t] = np.where(is12, q1q2_streak[t - 1] + 1.0, 0.0)

        def _roll_sum(mat: np.ndarray, w: int) -> np.ndarray:
            out = np.zeros_like(mat, dtype=np.float32)
            cs = np.cumsum(mat.astype(np.float64), axis=0)
            out[:w] = cs[:w].astype(np.float32)
            if T > w:
                out[w:] = (cs[w:] - cs[:-w]).astype(np.float32)
            return out

        mats["q1_streak"] = q1_streak
        mats["q2_streak"] = q2_streak
        mats["q1q2_streak"] = q1q2_streak
        mats["q1_days_5d"] = _roll_sum((qc == 1.0).astype(np.float32), 5)
        mats["q1_days_10d"] = _roll_sum((qc == 1.0).astype(np.float32), 10)
        mats["q2_days_10d"] = _roll_sum((qc == 2.0).astype(np.float32), 10)
        mats["q3_days_10d"] = _roll_sum((qc == 3.0).astype(np.float32), 10)
        mats["trans_q2_to_q1"] = ((qc == 1.0) & had_q2_3d).astype(np.float32)
        mats["trans_q0_to_q1"] = ((qc == 1.0) & (q_prev1 == 0.0)).astype(np.float32)
        mats["trans_q1_to_q3q4"] = (((qc == 3.0) | (qc == 4.0)) & had_q1_3d).astype(np.float32)
        mats["trans_q1q2_to_brk"] = (brk & had_q1q2_3d).astype(np.float32)
        mats["brk_3d"] = (brk | had_brk_3d).astype(np.float32)
        mats["brk_recov"] = ((~brk) & had_brk_3d & (rsp2 > 0.0)).astype(np.float32)

        sp_p3 = np.zeros((T, K), dtype=np.float32); sp_p3[3:] = sp[:-3]
        wv_p3 = np.zeros((T, K), dtype=np.float32); wv_p3[3:] = wv[:-3]
        ash_p5 = np.zeros((T, K), dtype=np.float32); ash_p5[5:] = ash[:-5]
        mats["spiral_chg_3d"] = (sp - sp_p3).astype(np.float32)
        mats["spiral_ma_5d"] = (_roll_sum(sp, 5) / 5.0).astype(np.float32)
        mats["waves10_chg_3d"] = (wv - wv_p3).astype(np.float32)
        mats["amt_sh_5d_chg"] = (ash - ash_p5).astype(np.float32)
        mats["bcn08_5d_sum"] = _roll_sum(bcn8, 5)
        mats["lhb_net_5d_bps"] = _roll_sum(lhb_bps, 5)
        mats["info_vs_flow_gap"] = (np.nan_to_num(mats["F_news_delta_7d"], nan=0.0) - np.nan_to_num(mats["rk_spread_2d"], nan=0.5) * 2.0 + 1.0).astype(np.float32)
        return mats

    sw2_mats = _enrich_mats(sw2_mats, len(sw2_to_idx))
    sub_mats = _enrich_mats(sub_mats, len(sub_to_idx))
    mkt_amt_day = np.nan_to_num(sub_mats["mkt_amt_yi"], nan=10000.0).max(axis=1).astype(np.float32)
    pa.default_memory_pool().release_unused()
    gc.collect()

    return {
        "cal": cal, "T": T, "d2i": d2i,
        "codes": codes, "c2j": c2j,
        "sw2_list": sw2_list, "sw2_to_idx": sw2_to_idx,
        "sub_ids": sub_ids, "sub_to_idx": sub_to_idx, "sub_names": sub_names,
        "stock_sw2": stock_sw2, "sub_mask": sub_mask,
        "sw2_mats": sw2_mats, "sub_mats": sub_mats,
        "mkt_amt_day": mkt_amt_day,
    }


def build_exec_cube(cutoff: str = "2025-06-30", save_npz: bool = True) -> dict[str, Any]:
    """Build strictly <= cutoff full-market (T x N) execution price cube from a_daily + a_delisted_daily + Table 1."""
    t0 = time.time()
    cutoff = str(cutoff)[:10]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_p = RES_CACHE / f"stock_theme_pit_{_npz_tag(cutoff)}.npz"
    npz = np.load(npz_p, allow_pickle=True)
    cal = [str(d) for d in npz["cal"] if str(d) <= cutoff]
    codes = [str(c).zfill(6) for c in npz["codes"]]
    del npz
    T, N = len(cal), len(codes)
    d2i = {d: i for i, d in enumerate(cal)}
    c2j = {c: j for j, c in enumerate(codes)}
    cal_set = set(cal)
    code_set = set(codes)

    ao = np.full((T, N), np.nan, dtype=np.float32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    ht = np.zeros((T, N), dtype=bool)
    is_st = np.zeros((T, N), dtype=bool)
    is_zt = np.zeros((T, N), dtype=bool)
    is_dt = np.zeros((T, N), dtype=bool)
    is_yizi = np.zeros((T, N), dtype=bool)
    is_locked_dt = np.zeros((T, N), dtype=bool)
    op_ret = np.full((T, N), np.nan, dtype=np.float32)

    # 1. Stream raw prices from a_daily + a_delisted_daily (avoiding full memory load!)
    px_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    seen_del = np.zeros((T, N), dtype=bool)
    for src_path, is_dl in [(AD_PARQ, False), (DELIST_PARQ, True)]:
        if not src_path.exists():
            continue
        pf = pq.ParquetFile(src_path)
        for batch in pf.iter_batches(batch_size=120_000, columns=px_cols, use_threads=False):
            b = batch.to_pandas()
            b["dt"] = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d")
            b = b[(b["dt"] >= "2020-12-20") & (b["dt"] <= cutoff)]
            if b.empty:
                continue
            b["c6"] = b["ticker"].astype(str).str[:6]
            b = b[b["c6"].isin(code_set) & b["dt"].isin(cal_set)]
            if b.empty:
                continue
            ti = b["dt"].map(d2i).to_numpy(np.int32)
            jj = b["c6"].map(c2j).to_numpy(np.int32)
            vol = pd.to_numeric(b["volume"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            op_v = pd.to_numeric(b["open"], errors="coerce").to_numpy(np.float64)
            hi_v = pd.to_numeric(b["high"], errors="coerce").to_numpy(np.float64)
            lo_v = pd.to_numeric(b["low"], errors="coerce").to_numpy(np.float64)
            cl_v = pd.to_numeric(b["close"], errors="coerce").to_numpy(np.float64)
            adj_v = pd.to_numeric(b["adj_close"], errors="coerce").to_numpy(np.float64)
            adj_u = np.where(np.isfinite(adj_v) & (adj_v > 0), adj_v, cl_v)
            scale = np.where(np.isfinite(cl_v) & (cl_v > 0), adj_u / cl_v, np.nan)
            trd = (vol > 0) & np.isfinite(op_v) & (op_v > 0) & np.isfinite(adj_u) & (adj_u > 0) & np.isfinite(scale)
            if is_dl:
                # Keep a_daily primary if already populated
                trd &= (~seen_del[ti, jj]) & (~ht[ti, jj])
            idx_ok = np.flatnonzero(trd)
            if len(idx_ok) == 0:
                continue
            t_k, j_k = ti[idx_ok], jj[idx_ok]
            ao[t_k, j_k] = (op_v[idx_ok] * scale[idx_ok]).astype(np.float32)
            ac[t_k, j_k] = adj_u[idx_ok].astype(np.float32)
            ah[t_k, j_k] = (hi_v[idx_ok] * scale[idx_ok]).astype(np.float32)
            al[t_k, j_k] = (lo_v[idx_ok] * scale[idx_ok]).astype(np.float32)
            ht[t_k, j_k] = True
            seen_del[t_k, j_k] = True

    del seen_del
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Forward-fill ac for suspended valuation only (separate array `ac_ff`)
    ac_ff = ac.copy()
    for t in range(1, T):
        m_na = np.isnan(ac_ff[t])
        if m_na.any():
            ac_ff[t, m_na] = ac_ff[t - 1, m_na]

    # 2. Stream Table 1 strictly <= cutoff for PIT flags (is_st, is_zt, is_dt, is_yizi, open_ret, high==low check)
    pf1 = pq.ParquetFile(TABLE1_PARQ)
    t1_cols = ["date", "code6", "open_ret", "is_st", "is_zt", "is_yizi", "is_dt", "high", "low", "board_type"]
    is_20 = np.array([c.startswith(("300", "301", "688", "689")) for c in codes], dtype=bool)
    for batch in pf1.iter_batches(batch_size=120_000, columns=t1_cols, use_threads=False):
        b = batch.to_pandas()
        b = b[b["date"].astype(str) <= cutoff]
        if b.empty:
            continue
        ti = b["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
        m = (ti >= 0) & (jj >= 0)
        if not m.any():
            continue
        ti, jj = ti[m], jj[m]
        b = b.loc[m]
        is_st[ti, jj] = b["is_st"].fillna(False).to_numpy(bool)
        is_zt[ti, jj] = b["is_zt"].fillna(False).to_numpy(bool)
        is_dt[ti, jj] = b["is_dt"].fillna(False).to_numpy(bool)
        is_yizi[ti, jj] = b["is_yizi"].fillna(False).to_numpy(bool)
        oret = pd.to_numeric(b["open_ret"], errors="coerce").to_numpy(np.float32)
        op_ret[ti, jj] = oret
        hi_r = pd.to_numeric(b["high"], errors="coerce").to_numpy(np.float32)
        lo_r = pd.to_numeric(b["low"], errors="coerce").to_numpy(np.float32)
        lim = np.where(is_st[ti, jj], 0.05, np.where(is_20[jj], 0.20, 0.10))
        is_locked_dt[ti, jj] = is_dt[ti, jj] & ((np.abs(hi_r - lo_r) <= 1e-4) | (oret <= -(lim - 0.004)))

    pa.default_memory_pool().release_unused()
    # Strict buyable_open & sellable_open matching raw_audit constraints
    lim_mat = np.where(is_st, 0.05, np.where(is_20[None, :], 0.20, 0.10)).astype(np.float32)
    buyable_open = ht & (~is_st) & (~is_yizi) & np.isfinite(ao) & (ao > 0) & np.isfinite(op_ret) & (op_ret < (lim_mat - 0.0025))
    sellable_open = ht & np.isfinite(ao) & (ao > 0) & (~is_locked_dt) & (np.where(np.isfinite(op_ret), op_ret > -(lim_mat - 0.004), True))

    # CSI 300 aligned
    c3 = pd.read_parquet(CSI300_PARQ)
    c3["dt"] = pd.to_datetime(c3["date"]).dt.strftime("%Y-%m-%d")
    c3 = c3[c3["dt"] <= cutoff]
    c3_map = dict(zip(c3["dt"], c3["csi300_close"]))
    c300_c = np.array([float(c3_map.get(d, np.nan)) for d in cal], dtype=np.float64)

    cube = {
        "cal": np.array(cal, dtype="<U10"),
        "codes": np.array(codes, dtype="<U6"),
        "is_20": is_20,
        "ao": ao, "ac": ac, "ac_ff": ac_ff, "ah": ah, "al": al,
        "ht": ht, "is_st": is_st, "is_zt": is_zt, "is_dt": is_dt,
        "is_yizi": is_yizi, "is_locked_dt": is_locked_dt,
        "op_ret": op_ret,
        "buyable_open": buyable_open,
        "sellable_open": sellable_open,
        "c300_c": c300_c,
    }
    if save_npz:
        out_p = CACHE_DIR / f"exec_cube_{cutoff}.npz"
        np.savez_compressed(out_p, **cube)
        sz_mb = out_p.stat().st_size / (1024.0 * 1024.0)
        print(f"[ExecCube {cutoff}] saved {out_p.name} ({sz_mb:.1f} MB) | {T}x{N} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    return cube


def run_q8_gate1_audit(cutoff: str = "2025-06-30") -> dict[str, Any]:
    """Verify Q8 Gate 1 data integrity + 2024-12-31 truncation zero drift."""
    t0 = time.time()
    # Check yearly Table 1 row counts & missing rates <= cutoff
    pf1 = pq.ParquetFile(TABLE1_PARQ)
    yr_cnt: dict[str, int] = {}
    for batch in pf1.iter_batches(batch_size=150_000, columns=["date", "code6", "close", "amt_yi", "float_mv_yi"], use_threads=False):
        b = batch.to_pandas()
        b = b[b["date"].astype(str) <= cutoff]
        if b.empty:
            continue
        for y, n in b["date"].astype(str).str[:4].value_counts().items():
            yr_cnt[str(y)] = yr_cnt.get(str(y), 0) + int(n)

    ctx = load_table2_dual_ctx(cutoff)
    cube = build_exec_cube(cutoff, save_npz=True)
    rep = {
        "cutoff": cutoff,
        "t2_T": ctx["T"],
        "t2_cal_first": ctx["cal"][0],
        "t2_cal_last": ctx["cal"][-1],
        "n_codes": len(ctx["codes"]),
        "n_sw2": len(ctx["sw2_list"]),
        "n_sub_theme": len(ctx["sub_ids"]),
        "t1_yearly_rows": dict(sorted(yr_cnt.items())),
        "ht_rate_pct": round(float(cube["ht"].mean() * 100.0), 2),
        "rss_mb": rss_mb(),
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"[Q8 Gate 1 {cutoff}] {json.dumps(rep, ensure_ascii=False)}")
    assert rss_mb() <= 1600.0, f"RSS exceeded 1600 MB: {rss_mb()}"
    return rep


def verify_step0_truncation_20241231() -> float:
    """Confirm load_table2_dual_ctx('2025-06-30') vs ('2024-12-31') has max_diff == 0.0 on <=2024-12-31."""
    c_iv = load_table2_dual_ctx("2025-06-30")
    c_tr = load_table2_dual_ctx("2024-12-31")
    T_tr = c_tr["T"]
    assert c_iv["cal"][:T_tr] == c_tr["cal"]
    max_diff = 0.0
    for layer_k in ("sw2_mats", "sub_mats"):
        for k, arr_tr in c_tr[layer_k].items():
            arr_iv = c_iv[layer_k][k][:T_tr]
            a = arr_tr.astype(np.float64)
            b = arr_iv.astype(np.float64)
            bn = np.isnan(a) & np.isnan(b)
            d = float(np.max(np.where(bn, 0.0, np.abs(np.nan_to_num(a, nan=1e9) - np.nan_to_num(b, nan=1e9)))))
            if d > max_diff:
                max_diff = d
                if d > 1e-6:
                    print(f"[TRUNC DRIFT] {layer_k}.{k}: {d}")
    print(f"[Step0 T2 Truncation <=2024-12-31] max_diff = {max_diff:.2e}")
    assert max_diff <= 1e-6
    return max_diff


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2025-06-30")
    ap.add_argument("--check-trunc", action="store_true")
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rep = run_q8_gate1_audit(args.cutoff)
    if args.check_trunc:
        td = verify_step0_truncation_20241231()
        rep["trunc_t2_max_diff"] = td
    (CACHE_DIR / f"q8_gate1_{args.cutoff}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

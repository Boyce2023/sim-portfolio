#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_r1_to_r9_coevolution.py — Strictly IS+VAL_EX924 (<=2025-06-30) True 9-Round Co-Evolution.

ZERO VAULT PEEK (>2025-06-30 strictly excluded). Zero yfinance. Zero fwd_* columns.
Stages:
  --stage prep   : Stream Table 1 (<=2025-06-30) -> compact broad candidate pool + stratified bins (RSS<=1200MB).
  --stage evolve : Run Rounds 1-9 (Theme L1 vs compressed T4, H5/10/15/20, L2 Stock, Cross-Layer,
                   Anti-Bull-Kill, 15-cell smoothness, Dynamic Exit paired audit, V3.4 P1 IS+VAL merge,
                   100%-universe full check & R9 lock).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import gzip
import json
import pickle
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
COEV_DIR = WORK_DIR.parent
W5_DIR = COEV_DIR / "wave5_single_relaxed_merged_strict"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"

for _p in (str(WORK_DIR), str(W5_DIR), str(W3B_DIR), str(W3_DIR), str(W2B_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import step0_q8_cube_and_t2_engine as s0  # noqa: E402
import step1_200plus_factor_atlas as s1  # noqa: E402
import w6_sim_lib as w6  # noqa: E402

CACHE_DIR = WORK_DIR / "_cache"
IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"

KEEP_FEAT_COLS = [
    "t2_has_sw2", "t2_has_sub", "t2_mkt_amt_yi", "mkt_ew_vs_ma20",
    "sub_amt_surge", "sw2_amt_surge", "sub_rsp2", "sub_amt_sh2d", "sub_bc_net_rate",
    "sub_el20_2d", "sub_zt2_rate", "sub_ext_yz_cnt", "sw2_ext_yz_cnt", "sub_bc_dn",
    "sub_waves10", "sub_is_q3", "sub_q3_d10", "sub_info_flow_gap", "sub_news7", "sub_reg5d",
    "sub_spiral", "sub_sp_chg3", "sub_diff_rel5", "sub_brk", "sub_brk_recov",
    "sub_is_q1", "sub_is_q2", "sub_is_q1q2", "any_q1", "sub_is_q4",
    "sub_tr_q2q1", "sw2_tr_q2q1", "sub_q1_stk", "sub_tr_q1q34",
    "scis_diff_rel5", "scis_amt_surge", "maxsub_bcn08_bps", "sub_lhb_net5_bps", "sub_lhb_net_bps",
    "sub_ex10_pr", "sw2_ex10_pr", "sub_rel10", "sub_rot_vel", "sub_broker_z60",
    "stk_ret60", "stk_ret20", "stk_ret5", "stk_ex_thm_r10", "stk_dist_ma20", "stk_dist_ma60", "stk_dd20_high",
    "stk_amt_ratio_20d", "stk_turn_pct", "stk_turn_20d", "stk_turn_ratio_20d", "stk_rk_rfm",
    "stk_listed_days_log", "stk_lock_top10", "stk_zt_cnt20", "stk_is_20cm",
    "stk_lhb_inst_rfm_pct", "stk_lhb_lasa_pct", "stk_rzjme_amt_pct",
    "stk_fund_cnt_log", "t1_open_gap", "stk_amt_mkt_bps", "stk_open_ret",
]


def _stream_and_build_pool(cutoff: str, out_path: Path, full_unfiltered_recipe: dict[str, Any] | None = None, full_thr: float = 0.0) -> pd.DataFrame:
    """Memory-light streaming over Table 1 (<= cutoff) computing full daily cross-sectional ranks."""
    t0 = time.time()
    ctx = s0.load_table2_dual_ctx(cutoff)
    npz_c = np.load(CACHE_DIR / f"exec_cube_{cutoff}.npz", allow_pickle=False)
    cube_lite = {k: npz_c[k] for k in ("cal", "ao", "ac_ff", "ht", "buyable_open", "op_ret")}
    npz_c.close()

    mkt_ew20 = s1.compute_market_regime_series(cube_lite)
    del cube_lite["ac_ff"], cube_lite["ht"], cube_lite["ao"]
    gc.collect()
    d2i, c2j = ctx["d2i"], ctx["c2j"]
    mkt_day_map = dict(zip(ctx["cal"], ctx["mkt_amt_day"].astype(float)))
    buy_open_mat = cube_lite["buyable_open"]
    T_cube = len(ctx["cal"])

    t1_cols = [
        "date", "code6", "board_type", "is_st", "listed_days", "close", "amt_yi", "turn_pct",
        "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi", "ret", "open_ret", "intraday_ret",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60",
        "turn_20d_mean", "amt_20d_mean", "is_zt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi",
        "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "margin_elig", "rzjme_yi", "rz_amt_share", "reg_risk_10d", "reg_letter_10d", "halt_10d",
        "zdjk_active", "tox_90d", "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
    ]

    # Single-pass batch streaming (batch_size=120k) with boundary-date carry & 10-day sub-chunks (Peak RSS <= 1100 MB!)
    pf1 = pq.ParquetFile(s0.TABLE1_PARQ)
    writer_box: list[Any] = [None, 0]  # [ParquetWriter, n_rows]
    carry_df = pd.DataFrame()
    recs_ref = build_candidate_recipes()

    def _process_complete_dates(wdf_in: pd.DataFrame) -> None:
        if wdf_in.empty:
            return
        u_dates = sorted(wdf_in["date"].astype(str).unique())
        for d0_i in range(0, len(u_dates), 2):
            d_sub = set(u_dates[d0_i : d0_i + 2])
            wdf = wdf_in[wdf_in["date"].astype(str).isin(d_sub)].reset_index(drop=True)
            if wdf.empty:
                continue
            ti_w = wdf["date"].astype(str).map(d2i).to_numpy(np.int32)
            jj_w = wdf["code6"].astype(str).str.zfill(6).map(c2j).to_numpy(np.int32)
            fdf = s1.attach_t2_and_engineer_features(wdf, ctx, cube_lite, mkt_ew20)

            k_sub = len(ctx["sub_ids"])
            bits = np.uint64(1) << np.arange(k_sub, dtype=np.uint64)
            sm_w = ctx["sub_mask"][ti_w, jj_w]
            mem = (sm_w[:, None] & bits[None, :]) != 0
            has_sub = mem.any(axis=1)
            t4_mat = np.nan_to_num(ctx["sub_mats"]["score_track4_reflex"][ti_w], nan=0.0)
            t4_best = np.where(
                has_sub, np.where(mem, t4_mat, -1e9).max(axis=1),
                np.nan_to_num(ctx["sw2_mats"]["score_track4_reflex"][ti_w, np.maximum(ctx["stock_sw2"][ti_w, jj_w], 0)], nan=0.0),
            ).astype(np.float32)

            sub_meta = pd.DataFrame({
                "date": wdf["date"].astype(str).to_numpy(),
                "code6": wdf["code6"].astype(str).str.zfill(6).to_numpy(),
                "ti": ti_w, "jj": jj_w, "t4_compressed": t4_best,
            })
            keep_f = fdf[KEEP_FEAT_COLS].copy()
            del wdf, fdf, mem, sm_w, t4_mat, has_sub, t4_best

            if full_unfiltered_recipe is not None:
                sc_f, _, _ = w6.score_from_recipe(keep_f, full_unfiltered_recipe, 1.0)
                h_str = (ti_w.astype(np.uint64) * np.uint64(1315423911) + jj_w.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(25)
                m_keep = (sc_f >= float(full_thr) - 6.0) | (h_str == 0)
            else:
                sc_r3, l1_f, _ = w6.score_from_recipe(keep_f, recs_ref["R3_Clean_Spiral_Core"], 1.0)
                sc_r5, _, _ = w6.score_from_recipe(keep_f, recs_ref["R5_HighConv_MidSwing"], 1.0)
                sub_meta["_p3"] = sc_r3
                sub_meta["_p5"] = sc_r5
                sub_meta["_pt"] = l1_f
                sub_meta["_t4"] = sub_meta["t4_compressed"]
                rk_3 = sub_meta.groupby("ti", sort=False)["_p3"].rank(ascending=False, method="first")
                rk_5 = sub_meta.groupby("ti", sort=False)["_p5"].rank(ascending=False, method="first")
                rk_t = sub_meta.groupby("ti", sort=False)["_pt"].rank(ascending=False, method="first")
                rk_t4 = sub_meta.groupby("ti", sort=False)["_t4"].rank(ascending=False, method="first")
                h_str = (ti_w.astype(np.uint64) * np.uint64(1315423911) + jj_w.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(45)
                m_keep = ((rk_3 <= 65) | (rk_5 <= 65) | (rk_t <= 25) | (rk_t4 <= 15) | (h_str == 0)).to_numpy()
                sub_meta = sub_meta.drop(columns=["_p3", "_p5", "_pt", "_t4"])

            chunk = pd.concat([sub_meta.loc[m_keep].reset_index(drop=True), keep_f.loc[m_keep].reset_index(drop=True)], axis=1)
            if not chunk.empty:
                tbl_c = pa.Table.from_pandas(chunk, preserve_index=False)
                if writer_box[0] is None:
                    tmp_out = out_path.with_suffix(".parquet.tmp")
                    tmp_out.unlink(missing_ok=True)
                    writer_box[0] = pq.ParquetWriter(tmp_out, tbl_c.schema, compression="zstd")
                writer_box[0].write_table(tbl_c)
                writer_box[1] += len(chunk)
                del tbl_c
            del chunk, sub_meta, keep_f, ti_w, jj_w
            gc.collect()

    for rg in range(pf1.num_row_groups):
        tbl = pf1.read_row_group(rg, columns=t1_cols, use_threads=False)
        b_raw = tbl.to_pandas()
        del tbl
        pa.default_memory_pool().release_unused()
        ds = b_raw["date"].astype(str)
        if ds.min() > cutoff:
            del b_raw
            break
        mkt_a = ds.map(mkt_day_map).fillna(10000.0).to_numpy(np.float32)
        m_cln = (
            (ds <= cutoff).to_numpy()
            & (b_raw["board_type"].astype(str) != "30cm").to_numpy()
            & (~b_raw["is_st"].fillna(True).to_numpy(bool))
            & (b_raw["listed_days"].fillna(0).to_numpy(np.float32) >= 60.0)
            & (b_raw["close"].fillna(0).to_numpy(np.float32) >= 2.0)
            & (~b_raw["halt_10d"].fillna(False).to_numpy(bool))
            & (~b_raw["tox_90d"].fillna(False).to_numpy(bool))
            & (b_raw["reg_risk_10d"].fillna(0).to_numpy(np.float32) == 0.0)
            & (b_raw["reg_letter_10d"].fillna(0).to_numpy(np.float32) == 0.0)
            & (~b_raw["zdjk_active"].fillna(False).to_numpy(bool))
            & ((b_raw["amt_yi"].fillna(0).to_numpy(np.float32) / np.maximum(mkt_a, 1000.0)) >= 0.00005)
        )
        ti = ds.map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b_raw["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
        ok = m_cln & (ti >= 0) & (jj >= 0) & (ti + 1 < T_cube)
        ok_b = np.zeros(len(b_raw), dtype=bool)
        ok_b[ok] = buy_open_mat[ti[ok] + 1, jj[ok]]
        idx_keep = np.flatnonzero(ok_b)
        b = b_raw.iloc[idx_keep].reset_index(drop=True)
        del b_raw, ds, mkt_a, m_cln, ti, jj, ok, ok_b, idx_keep
        gc.collect()
        if b.empty:
            continue
        if not carry_df.empty:
            b = pd.concat([carry_df, b], ignore_index=True)
            carry_df = pd.DataFrame()
        max_dt = str(b["date"].astype(str).max())
        m_last = (b["date"].astype(str) == max_dt).to_numpy()
        carry_df = b.iloc[np.flatnonzero(m_last)].reset_index(drop=True)
        b_done = b.iloc[np.flatnonzero(~m_last)].reset_index(drop=True)
        del b, m_last
        gc.collect()
        _process_complete_dates(b_done)
        del b_done
        pa.default_memory_pool().release_unused()
        gc.collect()

    if not carry_df.empty:
        _process_complete_dates(carry_df.reset_index(drop=True))
        del carry_df

    if writer_box[0] is not None:
        writer_box[0].close()
        out_path.with_suffix(".parquet.tmp").replace(out_path)
    del ctx, cube_lite, mkt_day_map, buy_open_mat
    pa.default_memory_pool().release_unused()
    gc.collect()
    pool = pd.read_parquet(out_path)
    sz_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Pool Built {cutoff}] shape={pool.shape} | size={sz_mb:.1f} MB | {time.time()-t0:.1f}s | RSS={w6.rss_mb()} MB")
    assert w6.rss_mb() <= 1600.0, f"RSS exceeded 1600 MB: {w6.rss_mb()}"
    return pool


def eval_is_val_pair(
    pool: pd.DataFrame,
    cube: dict[str, Any],
    sc_arr: np.ndarray,
    thr: float,
    hold_days: int,
    exit_mode: str = "FIXED",
    t2_ctx: dict[str, Any] | None = None,
    gate_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    s_is = w6.run_greenfield_sim(pool, cube, sc_arr, thr, hold_days, IS_LO, IS_HI, 30.0, False, exit_mode, t2_ctx, gate_mask)
    s_va = w6.run_greenfield_sim(pool, cube, sc_arr, thr, hold_days, VAL_LO, VAL_HI, 30.0, True, exit_mode, t2_ctx, gate_mask)
    mi = w6.slice_metrics(s_is, IS_LO, IS_HI, False)
    mv = w6.slice_metrics(s_va, VAL_LO, VAL_HI, True)
    comb = round(mi["mult"] * mv["mult"], 4)
    return {
        "is_mult": mi["mult"], "is_n": mi["n"], "is_wr": mi["wr_pct"], "is_mdd": mi["mdd_pct"], "is_calmar": mi["calmar"], "is_ex_csi": mi["excess_csi300_pct"],
        "val_mult": mv["mult"], "val_n": mv["n"], "val_wr": mv["wr_pct"], "val_mdd": mv["mdd_pct"], "val_calmar": mv["calmar"], "val_ex_csi": mv["excess_csi300_pct"],
        "comb": comb, "is_ew": mi["ew_mult"], "val_ew": mv["ew_mult"],
        "is_ex3": mi["ex3_mult"], "val_ex3": mv["ex3_mult"],
    }


def build_candidate_recipes() -> dict[str, dict[str, Any]]:
    """Build clean double-verified greenfield recipes (R1 L1-only -> R5 cross-layer continuous).

    Explicitly excludes all 6 flipped/poison features identified in Step 1-2 & diagnostic check:
    NO se2_bcdn_pen, se4_brk_pen(at entry), se5_q4_pen, se6_lhb5, st_t1_gap, st_ma20_sweet, st_lock, st_fund_safe.
    Calibrated so p50 ~55-60 and p99 ~91-96 (ZERO 100.0 saturation ceiling!).
    """
    l1_clean = {
        "se1_surge": 0.65, "se1_sw2_surge": 0.35, "se1_rsp2": 0.30,
        "se2_el20": 0.48, "se2_zt2": 0.32, "se2_ext_yz": 0.45,
        "se3_waves": 0.35, "se3_q3_pen": 0.65, "se3_info_gap_pen": 0.40, "se3_brk_z60_pen": 0.35, "se3_reg_pen": 0.30,
        "se4_spiral": 0.35, "se4_sp_chg": 0.35, "se4_diff": 0.45,
        "se5_q1q2": 0.35, "se5_q2q1": 0.48, "se5_q1_stk": 0.40, "se5_decay_pen": 0.60,
        "se6_scis_diff": 0.45, "se6_scis_surge": 0.35, "se6_bcn08": 0.60, "se6_early_ex10": 0.45, "se6_sw2_low_ex": 0.35,
    }
    l2_clean = {
        "st_clean_r60": 0.55, "st_clean_dma60": 0.45, "st_ex_thm_r10": 0.60,
        "st_amt_hump": 0.55, "st_turn_hump": 0.50, "st_turn20_clean": 0.40, "st_trn_r20": 0.35,
        "st_dd20_pullback": 0.55, "st_r5_pullback": 0.45, "st_midcap": 0.40, "st_listed_clean": 0.35,
        "st_zt20_clean": 0.45, "st_lhb_inst": 0.60, "st_lasa_pen": 0.70, "st_rzjme_pen": 0.40, "st_open_ok": 0.30,
    }
    l2_cross = {
        **l2_clean,
        "x_surge_pullback": 0.55, "x_spiral_clean": 0.50, "x_surge_laggard": 0.55,
    }
    return {
        "R1_L1_Only": {
            "base": 58.0,
            "l1_weights": {k: v * 1.15 for k, v in l1_clean.items()},
            "l2_weights": {},
        },
        "R3_Clean_Spiral_Core": {
            "base": 54.0,
            "l1_weights": {k: round(v * 0.72 * 1.15, 4) for k, v in l1_clean.items()},
            "l2_weights": {k: round(v * 0.78 * 0.90, 4) for k, v in l2_clean.items()},
        },
        "R4_Spiral_Cross_Pullback": {
            "base": 53.0,
            "l1_weights": {k: v * 0.68 for k, v in l1_clean.items()},
            "l2_weights": {k: v * 0.75 for k, v in l2_cross.items()},
        },
        "R5_HighConv_MidSwing": {
            "base": 52.5,
            "l1_weights": {
                k: round(v * 0.88, 4) for k, v in {
                    "se1_surge": 0.60, "se1_sw2_surge": 0.35, "se2_el20": 0.48, "se2_zt2": 0.25, "se2_ext_yz": 0.45,
                    "se3_waves": 0.35, "se3_q3_pen": 0.65, "se3_info_gap_pen": 0.35, "se3_brk_z60_pen": 0.35,
                    "se4_spiral": 0.35, "se4_sp_chg": 0.35, "se4_diff": 0.45,
                    "se5_q2q1": 0.48, "se5_q1_stk": 0.38, "se5_decay_pen": 0.55,
                    "se6_scis_diff": 0.42, "se6_scis_surge": 0.32, "se6_bcn08": 0.58, "se6_early_ex10": 0.45,
                }.items()
            },
            "l2_weights": {
                k: round(v * 0.88, 4) for k, v in {
                    "st_clean_r60": 0.52, "st_clean_dma60": 0.42, "st_ex_thm_r10": 0.58,
                    "st_amt_hump": 0.52, "st_turn_hump": 0.48, "st_turn20_clean": 0.40, "st_trn_r20": 0.35,
                    "st_dd20_pullback": 0.52, "st_r5_pullback": 0.42, "st_midcap": 0.38, "st_listed_clean": 0.32,
                    "st_zt20_clean": 0.42, "st_lhb_inst": 0.55, "st_lasa_pen": 0.68, "st_rzjme_pen": 0.38,
                    "x_surge_pullback": 0.52, "x_spiral_clean": 0.48, "x_surge_laggard": 0.52,
                }.items()
            },
        },
        "R5_Theme_Ignite_Sel": {
            "base": 53.0,
            "l1_weights": {
                k: round(v * 0.88, 4) for k, v in {
                    "se1_surge": 0.72, "se1_sw2_surge": 0.42, "se2_el20": 0.55, "se2_zt2": 0.32, "se2_ext_yz": 0.52,
                    "se3_waves": 0.38, "se3_q3_pen": 0.70, "se3_info_gap_pen": 0.38, "se3_brk_z60_pen": 0.35,
                    "se4_sp_chg": 0.42, "se4_diff": 0.52,
                    "se5_q2q1": 0.55, "se5_q1_stk": 0.42, "se5_decay_pen": 0.60,
                    "se6_scis_diff": 0.48, "se6_scis_surge": 0.38, "se6_bcn08": 0.68, "se6_early_ex10": 0.50,
                }.items()
            },
            "l2_weights": {
                k: round(v * 0.88, 4) for k, v in {
                    "st_clean_r60": 0.45, "st_clean_dma60": 0.35, "st_ex_thm_r10": 0.55,
                    "st_amt_hump": 0.48, "st_turn_hump": 0.42, "st_turn20_clean": 0.35,
                    "st_dd20_pullback": 0.48, "st_r5_pullback": 0.38, "st_midcap": 0.32,
                    "st_zt20_clean": 0.40, "st_lhb_inst": 0.52, "st_lasa_pen": 0.65, "st_rzjme_pen": 0.35,
                    "x_surge_pullback": 0.50, "x_spiral_clean": 0.45, "x_surge_laggard": 0.50,
                }.items()
            },
        },
    }


def run_v34_p1_merge_isval(
    pool_iv: pd.DataFrame,
    best_recipe: dict[str, Any],
    best_thr: float,
    best_h: int,
    best_exit: str,
    cube_npz_path: Path,
    st_entry_dates: list[str],
    ctx_iv: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate standalone overlap & strict single-slot merge with V3.4 P1 strictly inside IS+VAL (<=2025-06-30)."""
    import w5_sim_engine as sim_e  # noqa: E402
    import w3b_engine as eng  # noqa: E402
    import wave2b_engine as w2be  # noqa: E402
    import wave2b_coev_harness as harn  # noqa: E402
    import run_s2_wave2b_10rounds as rs2  # noqa: E402
    import run_s4_wave2b_10rounds as rs4  # noqa: E402
    import wave3_unified_engine as w3e  # noqa: E402

    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    dfs = {f: pd.read_parquet(W2B_DIR / "_cache" / f"pool_{f.lower()}_isval.parquet") for f in ("S1", "S2", "S3", "S4")}
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    tags = eng.load_mapped_tags(hub, dfs)

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S1"]["sc_orig"] = sim_e.gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig", s2_t, 1.0)
    dfs["S3"]["sc_orig"] = sim_e.gcol(dfs["S3"], "score", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "orig_sc", s4_t, 1.0)

    th0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    sc_cols = {"S1": "sc_orig", "S2": "sc_2b", "S3": "sc_orig", "S4": "sc_2b"}
    q_v3 = {f: sim_e.build_fam_queue_w5(dfs[f], f, hub, sc_cols[f], th0[f], end_cutoff=VAL_HI) for f in ("S1", "S2", "S3", "S4")}
    del dfs
    gc.collect()
    holds0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}
    hcfg0 = {"mode": "FIXED", "holds": holds0}

    p1_iv = sim_e.run_w5_sim(hub, siphon, q_v3, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VAL_HI, 30.0, "fusion", th0, hcfg0, {"mode": "FIXED"}, None)
    p1_is = w3e.slice_7metrics(p1_iv, IS_LO, IS_HI)["mult"]
    p1_vx = w3e.slice_7metrics(p1_iv, VAL_LO, VAL_HI, exclude_924=True)["mult"]
    p1_comb = round(p1_is * p1_vx, 4)
    p1_dates = p1_iv["dates"]
    p1_held = {str(d): bool(h > 0.5) for d, h in zip(p1_dates, p1_iv["held_frac"])}

    sc_new, _, _ = w6.score_from_recipe(pool_iv, best_recipe, 1.0)
    n_on_p1_cash = int(sum(1 for d in st_entry_dates if not p1_held.get(str(d), True)))
    ov_pct = round((1.0 - n_on_p1_cash / max(1, len(st_entry_dates))) * 100.0, 2) if st_entry_dates else 0.0
    p1_cash_days = sum(1 for v in p1_held.values() if not v)

    # Extend hub arrays cleanly one array at a time from cube_npz_path (minimal RSS!)
    missing_codes = sorted(set(pool_iv["code6"].astype(str).str.zfill(6)) - set(hub["c2m"].keys()))
    if missing_codes:
        npz_ext = np.load(cube_npz_path, allow_pickle=False)
        T_h, M_h = hub["T"], hub["M"]
        M_new = M_h + len(missing_codes)
        c2j_cube = {str(c): j for j, c in enumerate(npz_ext["codes"])}
        hub_d_to_cube_t = {str(d): t for t, d in enumerate(npz_ext["cal"])}
        ext_t_h = [t for t, d in enumerate(hub["dates"]) if str(d) in hub_d_to_cube_t]
        ext_t_c = [hub_d_to_cube_t[str(hub["dates"][t])] for t in ext_t_h]
        for k_arr, shape_fill, dtype in [
            ("ht", False, bool), ("ao", np.nan, np.float32), ("ah", np.nan, np.float32),
            ("al", np.nan, np.float32), ("ac_ff", np.nan, np.float32), ("is_zt", False, bool),
            ("sellable_open_e", False, bool), ("buyable_open_e", False, bool),
        ]:
            old = hub.pop(k_arr)
            new_arr = np.full((T_h, M_new), shape_fill, dtype=dtype)
            new_arr[:, :M_h] = old
            del old
            cube_k = {"sellable_open_e": "sellable_open", "buyable_open_e": "buyable_open"}.get(k_arr, k_arr)
            c_mat = npz_ext[cube_k]
            for idx_new, mc in enumerate(missing_codes):
                jc = c2j_cube.get(mc, -1)
                if jc >= 0:
                    new_arr[ext_t_h, M_h + idx_new] = c_mat[ext_t_c, jc]
            del c_mat
            hub[k_arr] = new_arr
            gc.collect()
        npz_ext.close()
        hub["board_id"] = np.r_[hub["board_id"], np.array([3 if c.startswith(("688", "689")) else (2 if c.startswith(("300", "301")) else 1) for c in missing_codes], dtype=np.int8)]
        hub["codes"] = np.r_[hub["codes"], np.array(missing_codes, dtype="<U6")]
        new_tks = np.array([f"{c}.{'SH' if c.startswith(('60', '68')) else 'SZ'}" for c in missing_codes], dtype=str)
        hub["tickers"] = np.r_[hub["tickers"], new_tks]
        for idx_new, mc in enumerate(missing_codes):
            hub["c2m"][mc] = M_h + idx_new
            hub["t2m"][f"{mc}.{'SH' if mc.startswith(('60', '68')) else 'SZ'}"] = M_h + idx_new
        hub["M"] = M_new
    gc.collect()

    # Build causal SWING queue for SPIRAL_SWING aligned to w5_sim_engine (use stk_turn_ratio_20d tie-breaker!)
    def _build_spiral_q(thr_q: float, sc_v: np.ndarray) -> dict[int, list[dict[str, Any]]]:
        d2i_h, c2m_h, T_h = hub["d2i"], hub["c2m"], hub["T"]
        m_ok = np.isfinite(sc_v) & (sc_v >= thr_q)
        sub_p = pool_iv.loc[m_ok, ["date", "code6", "stk_turn_ratio_20d", "t1_open_gap"]].copy()
        sub_p["sc"] = sc_v[m_ok]
        sub_p = sub_p.sort_values(["date", "sc", "stk_turn_ratio_20d", "code6"], ascending=[True, False, False, True], kind="mergesort")
        q: dict[int, list[dict[str, Any]]] = {}
        for ds, grp in sub_p.groupby("date", sort=False):
            sig_t = d2i_h.get(str(ds), -1)
            ent_t = sig_t + 1
            if sig_t < 0 or ent_t >= T_h - 1:
                continue
            lst = []
            for rk, r in enumerate(grp.head(5).itertuples(index=False), 1):
                m_idx = c2m_h.get(str(r.code6).zfill(6), -1)
                if m_idx < 0 or not hub["buyable_open_e"][ent_t, m_idx]:
                    continue
                px_e = float(hub["ao"][ent_t, m_idx])
                if not np.isfinite(px_e) or px_e <= 0:
                    continue
                lst.append({
                    "m": int(m_idx), "code": str(r.code6).zfill(6), "ticker": str(hub["tickers"][m_idx]),
                    "sig_t": int(sig_t), "ent_t": int(ent_t), "score": float(r.sc),
                    "tie": float(r.stk_turn_ratio_20d), "rank": rk, "buy_mode": "OPEN",
                    "p_in": px_e, "name": str(r.code6).zfill(6), "sw2": "SPIRAL",
                    "gap_pct": round(float(r.t1_open_gap) * 100.0, 2), "d1_amt_yi": 0.0,
                    "is_20": bool(int(hub["board_id"][m_idx]) in (2, 3)),
                })
            if lst:
                q[int(ent_t)] = lst
        return q

    merge_tests = []
    p1_sim_full_iv = w3e.slice_7metrics(p1_iv, IS_LO, VAL_HI, exclude_924=True)
    p1_ex3_iv = round(w3e.slice_7metrics(p1_iv, IS_LO, IS_HI)["ex3_mult"] * w3e.slice_7metrics(p1_iv, VAL_LO, VAL_HI, exclude_924=True)["ex3_mult"], 4)
    thr_grid = sorted({round(best_thr + d, 1) for d in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)})
    sq_cache = _build_spiral_q(min(thr_grid) - 3.0, sc_new)
    for thr_m in thr_grid:
        sq_m = {"SPIRAL": sq_cache}
        for h_m in sorted({5, 8, 10, best_h}):
            for fl_m in (2, 4):
                th_m = {**th0, "SPIRAL": thr_m}
                h_cfg_m = {"mode": "FIXED", "holds": {**holds0, "SPIRAL": h_m}}
                r_m = sim_e.run_w5_sim(
                    hub, siphon, q_v3, tags, sq_m, ("S1", "S2", "S3", "S4", "SPIRAL"),
                    IS_LO, VAL_HI, 30.0, "fusion", th_m, h_cfg_m, {"mode": "FIXED"}, None,
                    prio_order=("S1", "S3", "S2", "S4", "SPIRAL"),
                    idle_fill_fams=("SPIRAL",), swing_min_flat_days=fl_m,
                )
                tr_m = r_m["trades"]
                swaps = int((tr_m["ent_t"].to_numpy()[1:] <= tr_m["ex_t"].to_numpy()[:-1]).sum()) if len(tr_m) > 1 else 0
                assert swaps == 0
                mi_m = w3e.slice_7metrics(r_m, IS_LO, IS_HI)
                mv_m = w3e.slice_7metrics(r_m, VAL_LO, VAL_HI, exclude_924=True)
                mfull_m = w3e.slice_7metrics(r_m, IS_LO, VAL_HI, exclude_924=True)
                n_sp = int((tr_m["strat"] == "SPIRAL").sum()) if not tr_m.empty else 0
                merge_tests.append({
                    "thr_m": thr_m, "hold_m": h_m, "min_flat": fl_m, "n_spiral": n_sp,
                    "is_mult": mi_m["mult"], "val_ex924": mv_m["mult"],
                    "comb_iv": round(mi_m["mult"] * mv_m["mult"], 4),
                    "mdd_iv": mfull_m["mdd_pct"],
                    "calmar_iv": mfull_m["calmar"],
                    "ex3_iv": round(mi_m["ex3_mult"] * mv_m["ex3_mult"], 4),
                    "all4_med_iv": 0.0, "all4_min_iv": 0.0,
                })

    # Verify IS+VAL all4+new 9-cell smoothness on top clean merge candidates!
    clean_cands = [m for m in merge_tests if m["is_mult"] >= p1_is and m["val_ex924"] >= p1_vx and m["mdd_iv"] >= p1_sim_full_iv["mdd_pct"] - 0.5]
    top_for_grid = sorted(clean_cands or merge_tests, key=lambda x: x["comb_iv"], reverse=True)[:8]
    for cand in top_for_grid:
        vals_9 = []
        for d4 in (-2.0, 0.0, 2.0):
            th4 = {k: v + d4 for k, v in th0.items()}
            for dn in (-1.0, 0.0, 1.0):
                rg9 = sim_e.run_w5_sim(
                    hub, siphon, q_v3, tags, {"SPIRAL": sq_cache}, ("S1", "S2", "S3", "S4", "SPIRAL"),
                    IS_LO, VAL_HI, 30.0, "fusion", {**th4, "SPIRAL": cand["thr_m"] + dn},
                    {"mode": "FIXED", "holds": {**holds0, "SPIRAL": cand["hold_m"]}}, {"mode": "FIXED"}, None,
                    prio_order=("S1", "S3", "S2", "S4", "SPIRAL"),
                    idle_fill_fams=("SPIRAL",), swing_min_flat_days=cand["min_flat"],
                )
                c9 = w3e.slice_7metrics(rg9, IS_LO, IS_HI)["mult"] * w3e.slice_7metrics(rg9, VAL_LO, VAL_HI, exclude_924=True)["mult"]
                vals_9.append(round(float(c9), 4))
        cand["all4_med_iv"] = round(float(np.median(vals_9)), 4)
        cand["all4_min_iv"] = round(float(np.min(vals_9)), 4)

    ranked_merge = sorted(
        merge_tests,
        key=lambda x: (
            1 if (x["all4_med_iv"] > p1_comb and x["is_mult"] >= p1_is and x["val_ex924"] >= p1_vx and x["mdd_iv"] >= p1_sim_full_iv["mdd_pct"] - 0.5) else 0,
            x["all4_med_iv"],
            x["comb_iv"],
        ),
        reverse=True,
    )
    return {
        "p1_is": p1_is, "p1_val_ex924": p1_vx, "p1_comb": p1_comb,
        "p1_mdd_iv": p1_sim_full_iv["mdd_pct"], "p1_ex3_iv": p1_ex3_iv,
        "p1_cash_days_iv": p1_cash_days, "standalone_n_iv": len(st_entry_dates),
        "standalone_on_p1_cash_n": n_on_p1_cash, "overlap_pct_iv": ov_pct,
        "merge_grid_iv": ranked_merge,
    }


def run_r1_to_r7() -> None:
    t0 = time.time()
    pool = pd.read_parquet(CACHE_DIR / "pool_w6_isval.parquet")
    ctx = s0.load_table2_dual_ctx("2025-06-30")
    npz_c = np.load(CACHE_DIR / "exec_cube_2025-06-30.npz", allow_pickle=False)
    need_k = ("cal", "codes", "ao", "ac", "ac_ff", "ah", "al", "ht", "buyable_open", "sellable_open", "is_zt", "c300_c")
    cube = {k: npz_c[k] for k in need_k}
    npz_c.close()

    rounds_log: list[dict[str, Any]] = []

    print("\n=== ROUND 1: Compressed score_track4_reflex vs Decomposed Table 2 Layer 1 (H=10) ===")
    sc_t4 = w6.gcol(pool, "t4_compressed", 50.0)
    r1_t4 = eval_is_val_pair(pool, cube, sc_t4, 60.0, 10)
    recipes = build_candidate_recipes()
    sc_l1, _, _ = w6.score_from_recipe(pool, recipes["R1_L1_Only"], 1.0)
    r1_l1 = eval_is_val_pair(pool, cube, sc_l1, 70.0, 10)
    print(f"  Compressed T4 (>=60): IS={r1_t4['is_mult']:.4f}x({r1_t4['is_n']}) VAL={r1_t4['val_mult']:.4f}x({r1_t4['val_n']}) Comb={r1_t4['comb']:.4f}")
    print(f"  Decomposed L1 (>=70): IS={r1_l1['is_mult']:.4f}x({r1_l1['is_n']}) VAL={r1_l1['val_mult']:.4f}x({r1_l1['val_n']}) Comb={r1_l1['comb']:.4f}")
    rounds_log.append({"round": 1, "name": "Compressed_T4_vs_Decomposed_L1", "compressed_t4": r1_t4, "decomposed_l1": r1_l1})

    print("\n=== ROUND 2: Holding Period Ablation (H=5, 10, 15, 20) ===")
    sc_r3, _, _ = w6.score_from_recipe(pool, recipes["R4_Spiral_Cross_Pullback"], 1.0)
    print(f"  R4 score quantiles: p50={np.percentile(sc_r3,50):.2f} p90={np.percentile(sc_r3,90):.2f} p95={np.percentile(sc_r3,95):.2f} p99={np.percentile(sc_r3,99):.2f} max={np.max(sc_r3):.2f}")
    h_ablation = {}
    for H in (5, 10, 15, 20):
        rh = eval_is_val_pair(pool, cube, sc_r3, 76.0, H)
        h_ablation[H] = rh
        print(f"  H={H:2d}d (R4 >=76): IS={rh['is_mult']:.4f}x({rh['is_n']},wr={rh['is_wr']}%) VAL={rh['val_mult']:.4f}x({rh['val_n']},wr={rh['val_wr']}%) Comb={rh['comb']:.4f} ex3(IS/VAL)={rh['is_ex3']}/{rh['val_ex3']}")
    best_h = max((5, 10, 15, 20), key=lambda h: h_ablation[h]["comb"])
    rounds_log.append({"round": 2, "name": "Holding_Period_Ablation", "results": h_ablation, "best_h": best_h})

    print(f"\n=== ROUNDS 3–5: Dual-Layer & Cross-Layer Architecture Synthesis (H=5/8/10/15 scan) ===")
    arch_res = {}
    for rname in ("R1_L1_Only", "R3_Clean_Spiral_Core", "R4_Spiral_Cross_Pullback", "R5_HighConv_MidSwing", "R5_Theme_Ignite_Sel"):
        sc_a, _, _ = w6.score_from_recipe(pool, recipes[rname], 1.0)
        best_a = None
        h_candidates = (best_h,) if rname == "R1_L1_Only" else (5, 8, 10, 15)
        for h_try in h_candidates:
            for th in (76.0, 78.0, 80.0, 82.0, 84.0, 86.0, 87.5, 88.0, 88.5):
                res_a = eval_is_val_pair(pool, cube, sc_a, th, h_try)
                both_ex3_ok = (res_a["is_ex3"] >= 1.0) and (res_a["val_ex3"] >= 1.0) and (res_a["is_n"] >= 15) and (res_a["val_n"] >= 10)
                dd_scale = 20.0 / max(abs(res_a["is_mdd"]), abs(res_a["val_mdd"]), 20.0)
                robust_pen = dd_scale if both_ex3_ok else (0.35 * dd_scale)
                obj = res_a["comb"] * robust_pen
                if best_a is None or obj > best_a["_obj"]:
                    best_a = {"thr": th, "h": h_try, "_obj": obj, **res_a}
        arch_res[rname] = {k: v for k, v in best_a.items() if k != "_obj"}
        print(f"  {rname:24s} (H={best_a['h']:2d},thr={best_a['thr']:4.1f}): IS={best_a['is_mult']:.4f}x({best_a['is_n']},wr={best_a['is_wr']}%,ex3={best_a['is_ex3']},mdd={best_a['is_mdd']}%) | VAL={best_a['val_mult']:.4f}x({best_a['val_n']},wr={best_a['val_wr']}%,ex3={best_a['val_ex3']},mdd={best_a['val_mdd']}%) | Comb={best_a['comb']:.4f}")
    def _rank_arch(k: str) -> float:
        a = arch_res[k]
        ok3 = (a["is_ex3"] >= 1.0) and (a["val_ex3"] >= 1.0) and (a["is_n"] >= 15) and (a["val_n"] >= 10)
        dd_sc = 20.0 / max(abs(a["is_mdd"]), abs(a["val_mdd"]), 20.0)
        return float(a["comb"] * dd_sc * (1.0 if ok3 else 0.35))
    best_arch_name = max([k for k in arch_res if k != "R1_L1_Only"], key=_rank_arch)
    best_recipe = recipes[best_arch_name]
    best_thr_init = arch_res[best_arch_name]["thr"]
    best_h = arch_res[best_arch_name]["h"]
    rounds_log.append({"round": "3-5", "name": "Architecture_Synthesis", "results": arch_res, "winner": best_arch_name})

    print(f"\n=== ROUND 6: 15-Cell Plateau (L1/L2 Weight Tilt x Thr & Hold x Thr) & 6-Bin Monotonicity ({best_arch_name}, H={best_h}) ===")
    grid15 = []
    center_thr = best_thr_init
    for tilt in (0.85, 1.0, 1.15):
        rec_t = {
            "base": best_recipe["base"],
            "l1_weights": {k: round(v * tilt, 4) for k, v in best_recipe["l1_weights"].items()},
            "l2_weights": {k: round(v * (2.0 - tilt), 4) for k, v in best_recipe["l2_weights"].items()},
        }
        sc_g, _, _ = w6.score_from_recipe(pool, rec_t, 1.0)
        for off in (-1.5, -0.75, 0.0, 0.75, 1.5):
            rg = eval_is_val_pair(pool, cube, sc_g, center_thr + off, best_h)
            grid15.append({"tilt": tilt, "thr": round(center_thr + off, 2), **rg})
    med15 = float(np.median([g["comb"] for g in grid15]))
    min15 = min(g["comb"] for g in grid15)
    best_center_thr = max(sorted({round(center_thr + d, 1) for d in (-0.5, 0.0, 0.5)}), key=lambda t: float(np.median([
        eval_is_val_pair(pool, cube, w6.score_from_recipe(pool, {
            "base": best_recipe["base"],
            "l1_weights": {k: round(v * tl, 4) for k, v in best_recipe["l1_weights"].items()},
            "l2_weights": {k: round(v * (2.0 - tl), 4) for k, v in best_recipe["l2_weights"].items()},
        }, 1.0)[0], t + off, best_h)["comb"]
        for tl in (0.85, 1.0, 1.15) for off in (-0.5, 0.0, 0.5)
    ])))
    sc_best, _, _ = w6.score_from_recipe(pool, best_recipe, 1.0)
    fwd_h = s1.compute_causal_fwd_rets(pool["ti"].to_numpy(np.int32), pool["jj"].to_numpy(np.int32), cube, horizons=(best_h,))[best_h]
    ds_p = pool["date"].astype(str).to_numpy()
    m_is = ds_p <= IS_HI
    m_va = (ds_p >= VAL_LO) & (~((ds_p >= "2024-09-24") & (ds_p <= "2024-10-10")))
    mono_is = w6.compute_6bin_monotonicity(sc_best[m_is], fwd_h[m_is])
    mono_va = w6.compute_6bin_monotonicity(sc_best[m_va], fwd_h[m_va])
    print(f"  Grid15 (center={center_thr:.0f}, H={best_h}): med={med15:.4f}, min={min15:.4f} | Plateau best center={best_center_thr:.0f}")
    print(f"  6-Bin Monotonicity IS Spearman={mono_is['spearman']:.4f} (row={mono_is['row_spearman']:.4f}) | VAL Spearman={mono_va['spearman']:.4f} (row={mono_va['row_spearman']:.4f})")
    print(f"  IS  bins: { {k: (v['n'], v['mean_ret_pct']) for k,v in mono_is['bins'].items()} }")
    print(f"  VAL bins: { {k: (v['n'], v['mean_ret_pct']) for k,v in mono_va['bins'].items()} }")
    rounds_log.append({"round": 6, "name": "Smoothness_15Cell_And_Monotonicity", "center_thr": best_center_thr, "med15": round(med15, 4), "min15": round(min15, 4), "mono_is": mono_is, "mono_val": mono_va})

    print("\n=== ROUND 7: Causal Dynamic Exit Ablation (Locked-Entry Paired Gain) ===")
    exit_res = {}
    base_is_sim = w6.run_greenfield_sim(pool, cube, sc_best, best_center_thr, best_h, IS_LO, IS_HI, 30.0, False, "FIXED", ctx)
    base_va_sim = w6.run_greenfield_sim(pool, cube, sc_best, best_center_thr, best_h, VAL_LO, VAL_HI, 30.0, True, "FIXED", ctx)

    def _paired_exit_gain(sim_base: dict[str, Any], emode: str) -> dict[str, Any]:
        tr_b = sim_base["trades"]
        if tr_b.empty:
            return {"n_trig": 0, "paired_mult": 1.0}
        ao, ac_ff, ht, sell_ok, is_zt = cube["ao"], cube["ac_ff"], cube["ht"], cube["sellable_open"], cube["is_zt"]
        sub_brk_m = np.nan_to_num(ctx["sub_mats"]["F_spiral_break_alert"], nan=0.0) > 0.5
        sub_dec_m = np.nan_to_num(ctx["sub_mats"]["trans_q1_to_q3q4"], nan=0.0) > 0.5
        sw2_brk_m = np.nan_to_num(ctx["sw2_mats"]["F_spiral_break_alert"], nan=0.0) > 0.5
        sw2_dec_m = np.nan_to_num(ctx["sw2_mats"]["trans_q1_to_q3q4"], nan=0.0) > 0.5
        bits = np.uint64(1) << np.arange(len(ctx["sub_ids"]), dtype=np.uint64)
        c2j = ctx["c2j"]
        c_buy, c_sell = w6.calc_fee_rates(30.0)

        gains = []
        n_trig = 0
        for r in tr_b.itertuples(index=False):
            j = c2j[str(r.code).zfill(6)]
            et, ex_b = int(r.ent_t), int(r.ex_t)
            px_in = float(r.entry_adj_px)
            peak_c = 0.0
            new_ret = float(r.ret)
            trig_t = -1
            for t in range(et, ex_b):
                cur_ac = float(ac_ff[t, j]) if (ht[t, j] and np.isfinite(ac_ff[t, j])) else px_in
                cr = cur_ac / px_in - 1.0
                peak_c = max(peak_c, cr)
                age = t - et + 1
                if is_zt[t, j]:
                    continue
                sm = ctx["sub_mask"][t, j]
                if sm != 0:
                    mem = (sm & bits) != 0
                    brk = bool(sub_brk_m[t, mem].all()) if mem.any() else False
                    dec = bool(sub_dec_m[t, mem].all()) if mem.any() else False
                else:
                    s2 = int(ctx["stock_sw2"][t, j])
                    brk, dec = (bool(sw2_brk_m[t, s2]), bool(sw2_dec_m[t, s2])) if s2 >= 0 else (False, False)
                t0_5 = max(0, t - 4)
                ac5 = ac_ff[t0_5 : t + 1, j]
                ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
                below_ma5 = cur_ac < ma5 * 0.998
                hit = False
                if emode == "SPIRAL_BRK" and age >= 3 and brk and below_ma5:
                    hit = True
                elif emode == "Q_DECAY_OR_BRK" and age >= 3 and (brk or dec) and below_ma5:
                    hit = True
                elif emode == "HARV_TRAIL_BRK":
                    if (age >= 4 and peak_c >= 0.15 and cr < peak_c - 0.06 and below_ma5 and (brk or dec)) or (age >= 5 and cr < -0.07 and below_ma5 and (brk or dec)):
                        hit = True
                if hit:
                    for xs in range(t + 1, ex_b):
                        if ht[xs, j] and sell_ok[xs, j] and np.isfinite(ao[xs, j]) and ao[xs, j] > 0:
                            new_ret = (float(ao[xs, j]) * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0
                            trig_t = xs
                            break
                    if trig_t > 0:
                        n_trig += 1
                        break
            gains.append((1.0 + new_ret) / max(1e-6, 1.0 + float(r.ret)))
        return {"n_trig": n_trig, "paired_mult": round(float(np.prod(gains)), 4), "win_trig": int(sum(1 for g in gains if g > 1.0001))}

    for em in ("FIXED", "SPIRAL_BRK", "Q_DECAY_OR_BRK", "HARV_TRAIL_BRK"):
        re = eval_is_val_pair(pool, cube, sc_best, best_center_thr, best_h, em, ctx)
        pk_is = _paired_exit_gain(base_is_sim, em) if em != "FIXED" else {"n_trig": 0, "paired_mult": 1.0}
        pk_va = _paired_exit_gain(base_va_sim, em) if em != "FIXED" else {"n_trig": 0, "paired_mult": 1.0}
        exit_res[em] = {**re, "paired_is": pk_is, "paired_val": pk_va}
        print(f"  {em:16s}: IS={re['is_mult']:.4f}x VAL={re['val_mult']:.4f}x Comb={re['comb']:.4f} | paired IS={pk_is['paired_mult']}({pk_is['n_trig']}trig) VAL={pk_va['paired_mult']}({pk_va['n_trig']}trig)")
    best_exit = "FIXED"
    for em in ("SPIRAL_BRK", "Q_DECAY_OR_BRK", "HARV_TRAIL_BRK"):
        er = exit_res[em]
        if er["paired_is"]["paired_mult"] > 1.02 and er["paired_val"]["paired_mult"] > 1.02 and er["comb"] > exit_res["FIXED"]["comb"]:
            if best_exit == "FIXED" or er["comb"] > exit_res[best_exit]["comb"]:
                best_exit = em
    print(f"  -> Locked Exit Mode: {best_exit} | RSS={w6.rss_mb()} MB ({time.time()-t0:.1f}s)")
    rounds_log.append({"round": 7, "name": "Dynamic_Exit_Ablation", "results": exit_res, "locked_exit": best_exit})

    r1_r7_payload = {
        "best_arch_name": best_arch_name,
        "recipe": best_recipe,
        "standalone_thr": best_center_thr,
        "standalone_hold": best_h,
        "standalone_exit": best_exit,
        "r7_pool_check": eval_is_val_pair(pool, cube, sc_best, best_center_thr, best_h, best_exit, ctx),
        "rounds_log": rounds_log,
    }
    (CACHE_DIR / "_tmp_r1_r7.json").write_text(json.dumps(r1_r7_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    assert w6.rss_mb() <= 1600.0, f"RSS exceeded 1600 MB: {w6.rss_mb()}"


def run_r8_merge() -> None:
    t0 = time.time()
    p7 = json.loads((CACHE_DIR / "_tmp_r1_r7.json").read_text(encoding="utf-8"))
    pool = pd.read_parquet(CACHE_DIR / "pool_w6_isval.parquet")
    ctx = s0.load_table2_dual_ctx("2025-06-30") if p7["standalone_exit"] != "FIXED" else None
    cube_npz_path = CACHE_DIR / "exec_cube_2025-06-30.npz"
    npz_c = np.load(cube_npz_path, allow_pickle=False)
    need_k = ("cal", "codes", "ao", "ac", "ac_ff", "ah", "al", "ht", "buyable_open", "sellable_open", "is_zt", "c300_c")
    cube = {k: npz_c[k] for k in need_k}
    npz_c.close()

    sc_tmp, _, _ = w6.score_from_recipe(pool, p7["recipe"], 1.0)
    sim_st = w6.run_greenfield_sim(pool, cube, sc_tmp, p7["standalone_thr"], p7["standalone_hold"], IS_LO, VAL_HI, 30.0, False, p7["standalone_exit"], ctx)
    st_entry_dates = [str(d) for d in sim_st["trades"]["entry_date"]] if not sim_st["trades"].empty else []
    del cube, sim_st, sc_tmp
    gc.collect()

    print("\n=== ROUND 8: Standalone Overlap & V3.4 P1 IS+VAL Merge Evaluation ===")
    m_res = run_v34_p1_merge_isval(
        pool, p7["recipe"], p7["standalone_thr"], p7["standalone_hold"], p7["standalone_exit"],
        cube_npz_path, st_entry_dates, ctx if p7["standalone_exit"] != "FIXED" else None,
    )
    print(f"  P1 IS={m_res['p1_is']:.4f}x VAL={m_res['p1_val_ex924']:.4f}x Comb={m_res['p1_comb']:.4f} ex3={m_res['p1_ex3_iv']:.4f} MDD={m_res['p1_mdd_iv']}% | P1 cash days={m_res['p1_cash_days_iv']}")
    print(f"  Standalone n={m_res['standalone_n_iv']} | On P1 cash days={m_res['standalone_on_p1_cash_n']} | Overlap={m_res['overlap_pct_iv']}%")
    for mg in m_res["merge_grid_iv"][:12]:
        print(f"    Merge(thr={mg['thr_m']:4.1f},H={mg['hold_m']:2d},flat>={mg['min_flat']}): n_sp={mg['n_spiral']:2d} | IS={mg['is_mult']:.4f} VAL={mg['val_ex924']:.4f} Comb={mg['comb_iv']:.4f} ex3={mg['ex3_iv']:.4f} MDD={mg['mdd_iv']}% | all4_med={mg['all4_med_iv']:.4f} min={mg['all4_min_iv']:.4f}")
    p7["r8_merge_summary"] = m_res
    p7["rounds_log"].append({"round": 8, "name": "V34_P1_Merge_ISVAL", "summary": m_res})
    (CACHE_DIR / "_tmp_r1_r8.json").write_text(json.dumps(p7, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R8 Merge Done] elapsed={time.time()-t0:.1f}s | RSS={w6.rss_mb()} MB")
    assert w6.rss_mb() <= 1600.0, f"RSS exceeded 1600 MB: {w6.rss_mb()}"


def run_r9_lock() -> None:
    t0 = time.time()
    p8 = json.loads((CACHE_DIR / "_tmp_r1_r8.json").read_text(encoding="utf-8"))
    print("\n=== ROUND 9: 100% Unfiltered Universe Check & Parameter Lock (ZERO VAULT PEEK) ===")
    pool_unfilt_p = CACHE_DIR / "_tmp_unfilt_isval.parquet"
    min_lock_thr = min(float(p8["standalone_thr"]), float(p8["r8_merge_summary"]["merge_grid_iv"][0]["thr_m"]))
    pool_unf = _stream_and_build_pool(
        "2025-06-30", pool_unfilt_p,
        full_unfiltered_recipe=p8["recipe"], full_thr=min_lock_thr,
    )
    ctx = s0.load_table2_dual_ctx("2025-06-30") if p8["standalone_exit"] != "FIXED" else None
    npz_c = np.load(CACHE_DIR / "exec_cube_2025-06-30.npz", allow_pickle=False)
    need_k = ("cal", "codes", "ao", "ac", "ac_ff", "ah", "al", "ht", "buyable_open", "sellable_open", "is_zt", "c300_c")
    cube = {k: npz_c[k] for k in need_k}
    npz_c.close()

    sc_unf, _, _ = w6.score_from_recipe(pool_unf, p8["recipe"], 1.0)
    r9_unf = eval_is_val_pair(pool_unf, cube, sc_unf, p8["standalone_thr"], p8["standalone_hold"], p8["standalone_exit"], ctx)
    r9_pool = p8["r7_pool_check"]
    print(f"  Pool-based  : IS={r9_pool['is_mult']:.4f}x VAL={r9_pool['val_mult']:.4f}x Comb={r9_pool['comb']:.4f}")
    print(f"  100% Unfilt : IS={r9_unf['is_mult']:.4f}x VAL={r9_unf['val_mult']:.4f}x Comb={r9_unf['comb']:.4f}")
    pool_unfilt_p.unlink(missing_ok=True)

    m_grid = p8["r8_merge_summary"]["merge_grid_iv"]
    best_mg = m_grid[0]
    p8["rounds_log"].append({"round": 9, "name": "Unfiltered_Universe_Lock", "r9_pool": r9_pool, "r9_unfiltered": r9_unf})
    lock_payload = {
        "locked_before_vault": True,
        "best_arch_name": p8["best_arch_name"],
        "recipe": p8["recipe"],
        "standalone_thr": p8["standalone_thr"],
        "standalone_hold": p8["standalone_hold"],
        "standalone_exit": p8["standalone_exit"],
        "merge_spec": best_mg,
        "merge_top3": m_grid[:3],
        "r9_pool_check": r9_pool,
        "r9_unfiltered_check": r9_unf,
        "r8_merge_summary": p8["r8_merge_summary"],
        "rounds_log": p8["rounds_log"],
    }
    (CACHE_DIR / "r1_r9_locked.json").write_text(json.dumps(lock_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R1-R9 Complete & Locked] elapsed={time.time()-t0:.1f}s | Peak RSS={w6.rss_mb()} MB")
    assert w6.rss_mb() <= 1600.0, f"RSS exceeded 1600 MB: {w6.rss_mb()}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "r1_r7", "r8_merge", "r9_lock", "all"], default="all")
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "prep":
        _stream_and_build_pool("2025-06-30", CACHE_DIR / "pool_w6_isval.parquet")
    elif args.stage == "r1_r7":
        run_r1_to_r7()
    elif args.stage == "r8_merge":
        run_r8_merge()
    elif args.stage == "r9_lock":
        run_r9_lock()
    else:
        import subprocess
        for st in ("prep", "r1_r7", "r8_merge", "r9_lock"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)


if __name__ == "__main__":
    main()

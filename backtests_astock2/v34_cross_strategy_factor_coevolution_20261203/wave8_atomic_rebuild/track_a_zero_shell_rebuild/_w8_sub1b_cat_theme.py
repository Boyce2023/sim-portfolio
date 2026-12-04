#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_sub1b_cat_theme.py — Low-RSS (<=1350 MB) Table 2 + Cold-Start + KPL + Policy + US + CNINFO + Fwd Targets.

Attaches Dimensions 1, 2, 3 (intra-theme leadership), 5 (strict toxic/crowd) to `w8_feat_1a_{mode}`.
Saves `_cache/w8_feat_1b_{mode}_part*.parquet` (ZERO fwd_* cols) & `_cache/w8_fwd_{mode}.parquet`.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import re
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _w8_policy_us_lib import classify_stock_domains, load_strict_policy_ctx, load_us_chain_ctx, map_sw2_to_us_cid
from _w8_t2_kpl_helper import load_t2_ctx_w8, replay_kpl_pit
from w8_common import (
    BIZ_PQ, BROKER_PQ, CACHE_DIR, CNINFO_DB, COMM_DB, FORBIDDEN_FWD_COLS, IH_PQ, IND_REP_PQ, IR_DB,
    RES_CACHE, STOCK_PQ, W8_DIR, ZT_DB, calc_fee_rates, load_parquet_sharded,
    rss_mb, save_cols_parquet_sharded,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"

TOX_STRICT_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")
ZT_POL_RE = re.compile(r"国务院|发改委|工信部|财政部|央行|证监会|国资委|国家|中央|政策|规划|补贴|试点|指南|意见|实施方案|改革|国企改革|化债|新质生产力|低空经济")
ZT_MA_RE = re.compile(r"重组|并购|收购|实控人变更|股权转让|借壳|资产注入")


def _parse_seal_sec(time_str: str | None, hhmm_f: float) -> float:
    s = str(time_str or "").strip()
    if len(s) >= 8 and s[2] == ":" and s[5] == ":":
        try:
            tot = int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
            if tot <= 9 * 3600 + 30 * 60:
                return 0.0
            if tot <= 11 * 3600 + 30 * 60:
                return float(tot - (9 * 3600 + 30 * 60))
            if tot < 13 * 3600:
                return 7200.0
            return float(min(14400, 7200 + tot - 13 * 3600))
        except Exception:
            pass
    v = float(hhmm_f) if np.isfinite(hhmm_f) else 1500.0
    m_tr = np.floor(v / 100.0) * 60.0 + (v % 100.0) - 570.0 - (90.0 if v >= 1300.0 else 0.0)
    return float(np.clip(m_tr * 60.0, 0.0, 14400.0))


def _attach_ev_counts(
    c_dates: np.ndarray, c_keys: np.ndarray, ev_by_k: dict[str, np.ndarray],
    cal_arr: np.ndarray, d2i: dict[str, int], wins: tuple[int, ...], pfx: str, strict_lt: bool = False,
) -> dict[str, np.ndarray]:
    M = len(c_dates)
    out = {f"{pfx}_{w}d": np.zeros(M, dtype=np.int16) for w in wins}
    cand_ti = np.array([d2i.get(str(d), -1) for d in c_dates], dtype=np.int32)
    ev_ti = {}
    for k, dts in ev_by_k.items():
        idx = np.searchsorted(cal_arr, dts, side="left")
        idx = idx[idx < len(cal_arr)]
        if len(idx):
            ev_ti[k] = np.sort(idx.astype(np.int32))
    by_k: dict[str, list[int]] = defaultdict(list)
    for ri, k in enumerate(c_keys):
        if k in ev_ti:
            by_k[k].append(ri)
    side_hi, shift = ("left", 1) if strict_lt else ("right", 0)
    for k, r_idxs in by_k.items():
        ev, tq = ev_ti[k], cand_ti[r_idxs]
        hi = np.searchsorted(ev, tq, side=side_hi)
        for w in wins:
            lo = np.searchsorted(ev, tq - (w - 1) - shift, side="left")
            out[f"{pfx}_{w}d"][r_idxs] = np.maximum(0, hi - lo).astype(np.int16)
    return out


def _run_stage_t2(mode: str, cutoff: str) -> None:
    t0 = time.time()
    c1a = load_parquet_sharded(CACHE_DIR / f"w8_feat_1a_{mode}.parquet", columns=["date", "code6", "sw2"])
    M = len(c1a)
    c_dates = c1a["date"].astype(str).to_numpy()
    c_codes = c1a["code6"].astype(str).str.zfill(6).to_numpy()
    sw2_str = c1a["sw2"].astype(str).to_numpy()
    del c1a
    gc.collect()

    ctx = load_t2_ctx_w8(cutoff)
    cal = ctx["cal"]
    T, d2i, c2j = ctx["T"], ctx["d2i"], ctx["c2j"]
    ti = pd.Series(c_dates).map(d2i).fillna(0).to_numpy(np.int32)
    jj = pd.Series(c_codes).map(c2j).fillna(0).to_numpy(np.int32)

    K_sub, K_sw2 = len(ctx["sub_ids"]), len(ctx["sw2_list"])
    bits = np.uint64(1) << np.arange(K_sub, dtype=np.uint64)
    sub_nc_m = np.nan_to_num(ctx["sub_mats"]["n_const"], nan=0.0)
    sub_t4_m = np.nan_to_num(ctx["sub_mats"]["score_track4_reflex"], nan=50.0)
    sub_t2_m = np.nan_to_num(ctx["sub_mats"]["score_track2_money"], nan=50.0)
    sub_w10_m = np.nan_to_num(ctx["sub_mats"]["F_catalyst_waves_10d"], nan=0.0)
    sub_brk_m = np.nan_to_num(ctx["sub_mats"]["F_spiral_break_alert"], nan=0.0) > 0.5

    has_sub = np.zeros(M, dtype=bool)
    b_idx = np.zeros(M, dtype=np.int32)
    sub_cnt = np.zeros(M, dtype=np.int16)
    max_w10_sub = np.zeros(M, dtype=np.float32)
    any_brk_sub = np.zeros(M, dtype=bool)

    # Chunked (80K rows -> <8 MB temp) to avoid (906K x 64) 450 MB allocations
    for lo in range(0, M, 80_000):
        hi = min(M, lo + 80_000)
        tc, jc = ti[lo:hi], jj[lo:hi]
        mem = (ctx["sub_mask"][tc, jc, None] & bits[None, :]) != 0
        nc = sub_nc_m[tc]
        m_big = mem & (nc >= 5.0)
        mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
        hs = mem_eff.any(axis=1)
        has_sub[lo:hi] = hs
        sub_cnt[lo:hi] = mem_eff.sum(axis=1).astype(np.int16)
        sc = np.where(mem_eff, sub_t4_m[tc] + 1e-4 * sub_t2_m[tc], -1e9)
        b_idx[lo:hi] = np.argmax(sc, axis=1).astype(np.int32)
        max_w10_sub[lo:hi] = np.where(mem_eff, sub_w10_m[tc], -1.0).max(axis=1).astype(np.float32)
        any_brk_sub[lo:hi] = (mem_eff & sub_brk_m[tc]).any(axis=1)

    ctx.pop("sub_mask", None)
    del sub_nc_m, sub_t4_m, sub_t2_m, sub_w10_m, sub_brk_m, bits
    gc.collect()
    sw2_i = ctx["stock_sw2"][ti, jj]
    ctx.pop("stock_sw2", None)
    has_sw2 = (sw2_i >= 0) & (sw2_i < K_sw2)
    sw2_safe = np.maximum(sw2_i, 0)
    b_idx_safe = np.where(has_sub, np.maximum(b_idx, 0), 0)

    sub_ids_list = list(ctx["sub_ids"])
    sub_names = np.array(sub_ids_list, dtype=object)
    best_sub_arr = np.where(has_sub, sub_names[b_idx_safe], sw2_str)
    del sw2_str, sub_names

    t2_map_cols = [
        ("t2_{s}_t4", "score_track4_reflex", 50.0), ("t2_{s}_t2", "score_track2_money", 50.0),
        ("t2_{s}_amt_sh", "amt_share", 0.0), ("t2_{s}_amt_surge", "amt_surge_20d", 1.0),
        ("t2_{s}_amt_chg1", "F_amt_share_1d_chg", 0.0), ("t2_{s}_amt_chg2", "F_amt_share_2d_chg", 0.0),
        ("t2_{s}_sp1", "F_up_dn_spread_ratio", 0.0), ("t2_{s}_sp2", "F_up_dn_spread_ratio_2d", 0.0),
        ("t2_{s}_sp2_bps", "F_up_dn_spread_2d_bps", 0.0), ("t2_{s}_rel_sp2", "F_rel_spread_ratio_2d", 0.0),
        ("t2_{s}_bc_up2", "F_big_core_up_2d", 0.0), ("t2_{s}_bc_up5", "F_big_core_up5", 0.0),
        ("t2_{s}_bc_net", "F_big_core_net", 0.0), ("t2_{s}_zt1", "F_zt_1d", 0.0),
        ("t2_{s}_zt2", "F_zt_breadth_2d", 0.0), ("t2_{s}_el20_2d", "F_20cm_elastic_cnt_2d", 0.0),
        ("t2_{s}_early_r", "F_early_seal_ratio_2d", 0.0), ("t2_{s}_early_cnt", "F_early_seal_cnt_2d", 0.0),
        ("t2_{s}_consec_zt", "F_consec_zt_2d", 0.0), ("t2_{s}_lhb_inst_cnt", "F_lhb_inst_cnt_2d", 0.0),
        ("t2_{s}_bcn08", "F_beacon_20cm_08_cnt_2d", 0.0), ("t2_{s}_bcn05", "F_beacon_20cm_05_cnt_2d", 0.0),
        ("t2_{s}_rel_5d", "theme_rel_5d", 0.0), ("t2_{s}_rel_10d", "theme_rel_10d", 0.0),
        ("t2_{s}_ex5_prior", "ex_5d_prior", 0.0), ("t2_{s}_ex10_prior", "ex_10d_prior", 0.0),
        ("t2_{s}_theme_r1", "theme_r1", 0.0), ("t2_{s}_other_top1_r1", "other_top1_r1", 0.0),
        ("t2_{s}_other_top1_yz", "other_top1_yizi_amt_share", 0.0), ("t2_{s}_ext_zt_sh", "ext_zt_amt_share", 0.0),
        ("t2_{s}_ext_yizi_cnt", "ext_yizi_cnt", 0.0), ("t2_{s}_news_z5", "F_news_delta_5d", 0.0),
        ("t2_{s}_news_z7", "F_news_delta_7d", 0.0), ("t2_{s}_ir_z60", "F_ir_z60", 0.0),
        ("t2_{s}_us_ret1", "us_ret_1d", 0.0), ("t2_{s}_us_dec", "F_us_decouple_signal", 0.0),
        ("t2_{s}_rot_vel", "F_rotation_velocity", 0.0), ("t2_{s}_waves10", "F_catalyst_waves_10d", 0.0),
        ("t2_{s}_spiral", "F_news_to_flow_spiral", 0.0), ("t2_{s}_brk", "F_spiral_break_alert", 0.0),
        ("t2_{s}_diff_new5", "F_diffusion_new_5d", 0.0), ("t2_{s}_diff_rel5", "F_diffusion_relay_5d", 0.0),
        ("t2_{s}_qc", "q_code", 0.0), ("t2_{s}_q1_streak", "q1_streak", 0.0),
        ("t2_{s}_la_q1_streak", "la_q1_streak", 0.0), ("t2_{s}_la_q1q2_streak", "la_q1q2_streak", 0.0),
        ("t2_{s}_trans_q2_q1", "trans_q2_to_q1", 0.0), ("t2_{s}_trans_q0_q1", "trans_q0_to_q1", 0.0),
        ("t2_{s}_trans_q1_q34", "trans_q1_to_q3q4", 0.0), ("t2_{s}_trans_12_brk", "trans_q1q2_to_brk", 0.0),
        ("t2_{s}_la_trans_12_brk", "la_trans_q1q2_to_brk", 0.0), ("t2_{s}_t4_chg3", "t4_chg3", 0.0),
        ("t2_{s}_la_t4_chg3", "la_t4_chg3", 0.0),
        ("t2_{s}_dormant_days", "dormant_days", 60.0), ("t2_{s}_zt1_prev5", "zt1_prev5", 0.0),
        ("t2_{s}_zt1_prev20", "zt1_prev20", 0.0), ("t2_{s}_zt1_prev60", "zt1_prev60", 0.0),
        ("t2_{s}_cold_ign", "cold_ign", 0.0), ("t2_{s}_t4_jump1d", "t4_jump1d", 0.0),
    ]
    sub_m, sw2_m = ctx["sub_mats"], ctx["sw2_mats"]
    mkt_ctx = ctx["mkt_ctx"]

    # Prebuild small (T, K_sub) Industry Heat lookup (~2.5 MB total)
    ih_cols = ["trade_date", "theme_layer", "theme_id", "flash_share_5d", "surge_ratio_5d_vs_60d", "heat_z_60d", "ir_surge_z_60d", "inst_ind_lead_z", "inst_lead_minus_retail_lag", "early_inst_golden_flag"]
    ih = pd.read_parquet(IH_PQ, columns=ih_cols, filters=[("trade_date", "<=", cutoff)])
    ih_sub = ih[ih["theme_layer"] == "SUB_THEME"]
    sub2k = {str(s): idx for idx, s in enumerate(sub_ids_list)}
    max_ih = str(ih_sub["trade_date"].max())
    ih_ti = ih_sub["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ih_ki = ih_sub["theme_id"].astype(str).map(sub2k).fillna(-1).to_numpy(np.int32)
    ih_ok = (ih_ti >= 0) & (ih_ki >= 0)
    max_ih_ti = d2i.get(max_ih, T - 1)
    ih_mats: dict[str, np.ndarray] = {}
    for col in ih_cols[3:]:
        mat_ih = np.zeros((T, K_sub), dtype=np.float32)
        vals = np.nan_to_num(ih_sub[col].to_numpy(np.float32), nan=0.0)
        mat_ih[ih_ti[ih_ok], ih_ki[ih_ok]] = vals[ih_ok]
        if cal[-1] > max_ih:
            mat_ih[max_ih_ti + 1 :, :] = mat_ih[max_ih_ti : max_ih_ti + 1, :]
        ih_mats[col] = mat_ih
    del ih, ih_sub
    gc.collect()

    dual_cols = {"score_track4_reflex", "F_up_dn_spread_ratio_2d", "F_up_dn_spread_2d_bps", "F_20cm_elastic_cnt_2d",
                 "F_early_seal_ratio_2d", "F_big_core_net", "F_zt_breadth_2d", "amt_share", "theme_rel_10d",
                 "ex_10d_prior", "F_catalyst_waves_10d", "F_diffusion_new_5d", "ext_zt_amt_share", "F_news_delta_5d",
                 "trans_q1q2_to_brk"}
    scis_cols = {"score_track4_reflex", "F_catalyst_waves_10d", "amt_surge_20d", "theme_rel_5d", "cold_ign", "zt1_prev20"}

    # Stream 50K-row shards directly -> out_chunk stays <25 MB instead of 720 MB!
    tmp_base = CACHE_DIR / f"_tmp_1b_{mode}.parquet"
    for old_p in CACHE_DIR.glob(f"_tmp_1b_{mode}_part*.parquet"):
        old_p.unlink()
    paths: list[Path] = []
    chunk_sz = 50_000
    for c_idx, lo in enumerate(range(0, M, chunk_sz)):
        hi = min(M, lo + chunk_sz)
        tc, hs_c, hw_c = ti[lo:hi], has_sub[lo:hi], has_sw2[lo:hi]
        bc_c, wc_c = b_idx_safe[lo:hi], sw2_safe[lo:hi]
        # Best sub label fallback via c1a isn't needed if already stored? Wait best_sub_id needs sw2_str only when ~hs_c
        # Re-read tiny slice of sw2 from c1a? No, keep only sw2_str as string? Wait we deleted sw2_str above! Fix: keep best_sub_id array prebuilt!
        out_c: dict[str, Any] = {
            "best_sub_id": best_sub_arr[lo:hi],
            "best_sub_k": np.where(hs_c, b_idx[lo:hi], -1).astype(np.int32),
            "t2_sub_cnt": sub_cnt[lo:hi],
        }
        for pat, col, dval in t2_map_cols:
            vs_1d = sub_m[col][tc, bc_c]
            vw_1d = sw2_m[col][tc, wc_c]
            vs_1d = np.where(np.isfinite(vs_1d), vs_1d, dval)
            vw_1d = np.where(np.isfinite(vw_1d), vw_1d, dval)
            vw = np.where(hw_c, vw_1d, dval)
            vb = np.where(hs_c, vs_1d, vw)
            out_c[pat.format(s="bsub")] = vb.astype(np.float32)
            out_c[pat.format(s="sw2")] = vw.astype(np.float32)
            if col in dual_cols:
                out_c[pat.format(s="dual")] = np.maximum(vb, vw).astype(np.float32)
            if col in scis_cols:
                out_c[pat.format(s="scis")] = (vb - vw).astype(np.float32)
        out_c["t2_max_waves10"] = np.where(hs_c, max_w10_sub[lo:hi], out_c["t2_sw2_waves10"]).astype(np.float32)
        out_c["t2_any_brk"] = np.where(hs_c, any_brk_sub[lo:hi], out_c["t2_sw2_brk"] > 0.5).astype(np.int8)
        out_c["t2_q1q2_nobrk"] = (((out_c["t2_bsub_qc"] == 1) | (out_c["t2_bsub_qc"] == 2) | (out_c["t2_sw2_qc"] == 1) | (out_c["t2_sw2_qc"] == 2)) & (out_c["t2_any_brk"] == 0)).astype(np.int8)
        for mk, mv in mkt_ctx.items():
            out_c[mk] = mv[tc].astype(np.float32)
        for col, mat_ih in ih_mats.items():
            out_c[f"ih_{col}"] = np.where(hs_c, mat_ih[tc, bc_c], 0.0).astype(np.float32)
        sp = tmp_base.parent / f"{tmp_base.stem}_part{c_idx:03d}.parquet"
        pd.DataFrame(out_c).to_parquet(sp, index=False, compression="zstd")
        paths.append(sp)
        del out_c
    del sub_m, sw2_m, ctx, ih_mats, best_sub_arr
    gc.collect()
    pa.default_memory_pool().release_unused()
    print(f"  [Sub1B {mode} T2] saved {len(paths)} temp shards in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    assert rss_mb() <= 1600.0, f"Stage T2 RSS > 1600: {rss_mb()}"


def _run_stage_cat(mode: str, cutoff: str) -> None:
    t0 = time.time()
    need_1a = [
        "date", "code6", "sig_ti", "j", "sw2", "is_zt", "is_yizi",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "sw2_r20", "prev_pos_60d_box",
        "reopen_cnt", "csi300_dd60",
    ]
    c1a = load_parquet_sharded(CACHE_DIR / f"w8_feat_1a_{mode}.parquet", columns=need_1a)
    t2_need = ["best_sub_id", "best_sub_k", "t2_bsub_cold_ign", "t2_bsub_sp2", "t2_bsub_rel_5d", "t2_bsub_rel_10d", "t2_scis_t4"]
    tmp_1b_parts = sorted(CACHE_DIR.glob(f"_tmp_1b_{mode}_part*.parquet"))
    assert tmp_1b_parts, f"Missing _tmp_1b_{mode} shards"
    c1b_min = pd.concat([pd.read_parquet(p, columns=t2_need) for p in tmp_1b_parts], ignore_index=True)

    M = len(c1a)
    assert len(c1b_min) == M
    c_dates = c1a["date"].astype(str).to_numpy()
    c_codes = c1a["code6"].astype(str).str.zfill(6).to_numpy()
    req_c6 = set(c_codes.tolist())

    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    cal = [str(d) for d in npz["cal"] if str(d) <= cutoff]
    cal_arr = np.array(cal, dtype="<U10")
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    codes_npz = np.array([str(c).zfill(6) for c in npz["codes"]], dtype="<U6")
    c2j = {str(c): j for j, c in enumerate(codes_npz)}
    sub_ids_list = [str(x) for x in npz["sub_ids"]]
    K_sub = len(sub_ids_list)
    sub_mask = npz["sub_mask"][:T].astype(np.uint64)
    del npz

    ti = pd.Series(c_dates).map(d2i).fillna(0).to_numpy(np.int32)
    b_idx = c1b_min["best_sub_k"].to_numpy(np.int32)
    has_sub = b_idx >= 0
    sub_arr = c1b_min["best_sub_id"].astype(str).to_numpy()

    mt = np.load(CACHE_DIR / f"w8_px_meta_{tag}.npz", allow_pickle=False)
    ht, is_st, is_zt, is_yz = mt["ht"][:T], mt["is_st"][:T], mt["is_zt"][:T], mt["is_yizi"][:T]
    is20_j = mt["board_id"] >= 2
    sell_o_mat, buy_o_mat = mt["sellable_open"][:T], mt["buyable_open"][:T]
    del mt
    amt_yi = np.load(CACHE_DIR / f"w8_px_amt_{tag}.npz", allow_pickle=False)["amt_yi"][:T]
    gc.collect()

    out: dict[str, Any] = {}
    mkt_amt = np.maximum(np.where(ht & (~is_st), amt_yi, 0.0).sum(axis=1, dtype=np.float64), 100.0).astype(np.float32)

    # 20cm relative beacon from STOCK_PQ lhb_inst_net_yi
    inst_mat = np.zeros((T, len(codes_npz)), dtype=np.float32)
    rfmv_mat = np.full((T, len(codes_npz)), 10.0, dtype=np.float32)
    pf_lhb = pq.ParquetFile(STOCK_PQ)
    for rg_i in range(pf_lhb.num_row_groups):
        b = pf_lhb.read_row_group(rg_i, columns=["date", "code6", "lhb_inst_net_yi", "real_free_mcap_yi", "float_mv_yi"], use_threads=False).to_pandas()
        b = b[(b["date"] >= cal[0]) & (b["date"] <= cutoff)]
        if b.empty:
            del b
            pa.default_memory_pool().release_unused()
            continue
        bti = b["date"].map(d2i).fillna(-1).to_numpy(np.int32)
        bjj = b["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
        ok = (bti >= 0) & (bjj >= 0)
        if ok.any():
            b = b.loc[ok]; bti, bjj = bti[ok], bjj[ok]
            inst_mat[bti, bjj] = np.nan_to_num(b["lhb_inst_net_yi"].to_numpy(np.float32), nan=0.0)
            rf = b["real_free_mcap_yi"].to_numpy(np.float32); fm = b["float_mv_yi"].to_numpy(np.float32)
            rfmv_mat[bti, bjj] = np.maximum(np.where(np.isfinite(rf) & (rf > 0), rf, fm), 5.0)
        del b
        pa.default_memory_pool().release_unused()
    del pf_lhb
    gc.collect()

    bits = np.uint64(1) << np.arange(K_sub, dtype=np.uint64)
    bcn_1d_mkt, bcn_1d_net = np.zeros((T, K_sub), dtype=np.float32), np.zeros((T, K_sub), dtype=np.float32)
    for t in range(T):
        idx = np.flatnonzero(ht[t] & (~is_st[t]) & is_zt[t] & is20_j & (inst_mat[t] != 0.0))
        if len(idx):
            bm = (sub_mask[t, idx, None] & bits[None, :]) != 0
            nb = (inst_mat[t, idx] / mkt_amt[t]) * 1e4
            bcn_1d_mkt[t] = (bm * (nb >= 0.45)[:, None]).sum(axis=0)
            bcn_1d_net[t] = (bm * nb[:, None]).sum(axis=0)
    bcn_2d_mkt = bcn_1d_mkt.copy(); bcn_2d_mkt[1:] += bcn_1d_mkt[:-1]
    bcn_2d_net = bcn_1d_net.copy(); bcn_2d_net[1:] += bcn_1d_net[:-1]
    b_idx_safe = np.maximum(b_idx, 0)
    out["t2_bcn_rel_mkt_2d"] = np.where(has_sub, bcn_2d_mkt[ti, b_idx_safe], 0.0).astype(np.float32)
    out["t2_bcn_rel_net_mkt_bps"] = np.where(has_sub, bcn_2d_net[ti, b_idx_safe], 0.0).astype(np.float32)
    del bcn_1d_mkt, bcn_1d_net, bcn_2d_mkt, bcn_2d_net, inst_mat
    gc.collect()

    # 3. ZT Micro Tape + Intra-Theme Earliest Seal Leadership
    zt_ti, zt_jj = np.nonzero(ht & (~is_st) & is_zt)
    con_zt = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    zt_db = pd.read_sql_query("SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count, plate_name, reason_desc FROM zt_micro_tape WHERE trade_date <= ?", con_zt, params=(cutoff,))
    con_zt.close()
    zt_db["code6"] = zt_db["sec_code"].astype(str).str[:6].str.zfill(6)
    zt_db = zt_db.drop_duplicates(["trade_date", "code6"], keep="last")
    zt_map = {(str(r.trade_date)[:10], r.code6): r for r in zt_db.itertuples(index=False)}
    del zt_db

    zt_pairs = set((str(cal[t]), str(codes_npz[j])) for t, j in zip(zt_ti, zt_jj))
    sf_zt_lk: dict[tuple[str, str], tuple[int, float, float, float]] = {}
    pf_zt = pq.ParquetFile(STOCK_PQ)
    for rg_i in range(pf_zt.num_row_groups):
        b = pf_zt.read_row_group(rg_i, columns=["date", "code6", "streak", "seal_ratio", "first_seal_hhmm", "reopen_cnt"], use_threads=False).to_pandas()
        b = b[(b["date"] >= cal[0]) & (b["date"] <= cutoff)]
        m = [((d, c) in zt_pairs) for d, c in zip(b["date"], b["code6"])]
        if any(m):
            for r in b.loc[m].itertuples(index=False):
                sf_zt_lk[(str(r.date), str(r.code6))] = (
                    int(r.streak) if pd.notna(r.streak) else 1,
                    float(r.seal_ratio) if pd.notna(r.seal_ratio) else 0.0,
                    float(r.first_seal_hhmm) if pd.notna(r.first_seal_hhmm) else 1500.0,
                    float(r.reopen_cnt) if pd.notna(r.reopen_cnt) else 0.0,
                )
        del b
        pa.default_memory_pool().release_unused()
    del pf_zt
    gc.collect()

    zt_lk: dict[tuple[str, str], tuple] = {}
    sub_zt_groups: dict[tuple[int, int], list[tuple]] = defaultdict(list)
    for t_v, j_v in zip(zt_ti, zt_jj):
        ds, c6 = cal[t_v], str(codes_npz[j_v])
        zr = zt_map.get((ds, c6))
        sfr = sf_zt_lk.get((ds, c6), (1, 0.0, 1500.0, 0.0))
        yz_v = int(is_yz[t_v, j_v])
        s_sec = 0.0 if yz_v else _parse_seal_sec(zr.first_seal_time if zr else None, sfr[2])
        am_v = float(amt_yi[t_v, j_v])
        rf_v = float(rfmv_mat[t_v, j_v])
        s_amt_yi = (float(zr.seal_amount) / 1e8) if (zr and pd.notna(zr.seal_amount) and zr.seal_amount > 0) else (sfr[1] * am_v)
        s_fmv_pct = float(s_amt_yi / max(rf_v, 1.0) * 100.0)
        abps = float(am_v / mkt_amt[t_v] * 1e4)
        i20_v = int(is20_j[j_v])
        zt_lk[(ds, c6)] = (s_sec, sfr[0], yz_v, i20_v, s_fmv_pct, abps)
        bm_v = sub_mask[t_v, j_v]
        if bm_v != 0:
            for k in range(K_sub):
                if (int(bm_v) >> k) & 1:
                    sub_zt_groups[(int(t_v), k)].append((c6, s_sec, sfr[0], yz_v, i20_v, s_fmv_pct, abps))

    intra_sub_stats: dict[tuple[int, int], dict[str, Any]] = {}
    for key, mem in sub_zt_groups.items():
        s_t = sorted(mem, key=lambda x: (x[1], -x[5], -x[6], x[0]))
        fmv_rk = {x[0]: r for r, x in enumerate(sorted(mem, key=lambda x: (-x[5], x[0])), 1)}
        fb_rk = {x[0]: r for r, x in enumerate([x for x in s_t if x[2] == 1], 1)}
        n20 = sum(x[4] for x in mem)
        nyz = sum(x[3] for x in mem)
        pos_m = {}
        for pt, mr in enumerate(s_t, 1):
            c6 = mr[0]
            yz_ah = sum(1 for x in s_t if x[0] != c6 and x[3] == 1)
            pos_m[c6] = (pt, fb_rk.get(c6, 99), yz_ah, fmv_rk[c6], 1 if (mr[4] == 1 and n20 == 1) else 0)
        intra_sub_stats[key] = {"tot": len(mem), "fb": sum(1 for x in mem if x[2] == 1), "max_bd": max(x[2] for x in mem), "n20": n20, "nyz": nyz, "pos": pos_m}
    del zt_ti, zt_jj, sf_zt_lk, sub_zt_groups, rfmv_mat, sub_mask, amt_yi
    gc.collect()

    out["seal_sec"] = np.full(M, 14400.0, dtype=np.float32)
    out["zt_open_cnt"] = np.zeros(M, dtype=np.float32)
    out["stk_seal_to_fmv_pct"] = np.zeros(M, dtype=np.float32)
    out["stk_clean_seal"] = np.zeros(M, dtype=np.int8)
    out["zt_rsn_policy"] = np.zeros(M, dtype=np.int8)
    out["zt_rsn_ma"] = np.zeros(M, dtype=np.int8)
    zt_plates = np.empty(M, dtype=object); zt_plates[:] = ""
    for k_nm in ("sub_zt_cnt", "sub_fb_cnt", "sub_max_board", "sub_20cm_cnt", "sub_yizi_cnt",
                 "intra_sub_n_yizi_ahead", "intra_sub_is_sole_20cm"):
        out[k_nm] = np.zeros(M, dtype=np.int16)
    for k_nm in ("intra_sub_time_rk", "intra_sub_fb_time_rk", "intra_sub_seal_fmv_rk"):
        out[k_nm] = np.full(M, 99, dtype=np.int16)

    c1a_reopen = c1a["reopen_cnt"].fillna(0.0).to_numpy(np.float32)
    c1a_iszt = c1a["is_zt"].to_numpy(np.int8)
    c1a_isyz = c1a["is_yizi"].to_numpy(np.int8)
    for ri in range(M):
        ds, c6 = str(c_dates[ri]), str(c_codes[ri])
        zv = zt_lk.get((ds, c6))
        if zv is not None:
            out["seal_sec"][ri] = zv[0]
            out["stk_seal_to_fmv_pct"][ri] = zv[4]
        zr = zt_map.get((ds, c6))
        oc = float(zr.open_board_count) if (zr and pd.notna(zr.open_board_count)) else float(c1a_reopen[ri])
        out["zt_open_cnt"][ri] = oc
        out["stk_clean_seal"][ri] = 1 if (c1a_iszt[ri] == 1 and oc == 0 and c1a_isyz[ri] == 0) else 0
        if zr is not None:
            rsn = str(zr.reason_desc or "")
            out["zt_rsn_policy"][ri] = 1 if ZT_POL_RE.search(rsn) else 0
            out["zt_rsn_ma"][ri] = 1 if ZT_MA_RE.search(rsn) else 0
            zt_plates[ri] = str(zr.plate_name or "")
        st = intra_sub_stats.get((int(ti[ri]), int(b_idx[ri])))
        if st:
            out["sub_zt_cnt"][ri] = st["tot"]; out["sub_fb_cnt"][ri] = st["fb"]
            out["sub_max_board"][ri] = st["max_bd"]; out["sub_20cm_cnt"][ri] = st["n20"]; out["sub_yizi_cnt"][ri] = st["nyz"]
            pm = st["pos"].get(c6)
            if pm:
                out["intra_sub_time_rk"][ri] = pm[0]; out["intra_sub_fb_time_rk"][ri] = pm[1]
                out["intra_sub_n_yizi_ahead"][ri] = pm[2]; out["intra_sub_seal_fmv_rk"][ri] = pm[3]; out["intra_sub_is_sole_20cm"][ri] = pm[4]
    del zt_map, intra_sub_stats, c1a_reopen, c1a_iszt, c1a_isyz

    # 4. KPL Replay
    kpl_out = replay_kpl_pit(c_dates, c_codes, zt_lk, cal, cutoff)
    out.update(kpl_out)
    del zt_lk, kpl_out
    gc.collect()

    # 5. Strictly Aligned Policy & US Overnight Chain Mapping (Dim 1)
    pol_ctx = load_strict_policy_ctx(cal_arr, cutoff)
    us_ctx = load_us_chain_ctx(cal_arr, cutoff)
    pol_dom_5 = np.zeros(M, dtype=np.float32)
    pol_dom_10 = np.zeros(M, dtype=np.float32)
    pol_dom_15 = np.zeros(M, dtype=np.float32)
    pol_broad = np.zeros(M, dtype=np.float32)
    us_cids = np.full(M, -1, dtype=np.int8)

    sw2_arr = c1a["sw2"].astype(str).to_numpy()
    kpl_arr = out["kpl_best_plate"]
    sig_ti_arr = c1a["sig_ti"].to_numpy(np.int32)
    jj_arr = c1a["j"].to_numpy(np.int32)
    for ri in range(M):
        tv = int(sig_ti_arr[ri])
        doms = classify_stock_domains(sw2_arr[ri], str(sub_arr[ri]), f"{kpl_arr[ri]} {zt_plates[ri]}")
        spec_doms = [d for d in doms if d != "BROAD_TECH"]
        if spec_doms:
            pol_dom_5[ri] = max(float(pol_ctx["dom_5d"][d][tv]) for d in spec_doms)
            pol_dom_10[ri] = max(float(pol_ctx["dom_10d"][d][tv]) for d in spec_doms)
            pol_dom_15[ri] = max(float(pol_ctx["dom_15d"][d][tv]) for d in spec_doms)
        if "BROAD_TECH" in doms:
            pol_broad[ri] = float(pol_ctx["dom_5d"]["BROAD_TECH"][tv])
        us_cids[ri] = map_sw2_to_us_cid(sw2_arr[ri], str(sub_arr[ri]), f"{kpl_arr[ri]} {zt_plates[ri]}")

    out["pol_dom_5d"] = pol_dom_5
    out["pol_dom_10d"] = pol_dom_10
    out["pol_dom_15d"] = pol_dom_15
    out["pol_broad_tech_5d"] = pol_broad
    out["pol_rescue_1d"] = pol_ctx["rescue_1d"][sig_ti_arr]
    out["pol_rescue_5d"] = pol_ctx["rescue_5d"][sig_ti_arr]
    out["pol_rescue_10d"] = pol_ctx["rescue_10d"][sig_ti_arr]
    out["pol_liq_5d"] = pol_ctx["liq_5d"][sig_ti_arr]
    out["pol_top_auth_5d"] = pol_ctx["top_auth_5d"][sig_ti_arr]
    out["pol_crack_5d"] = pol_ctx["crack_5d"][sig_ti_arr]
    out["pol_aligned_score"] = (
        pol_dom_5 + 0.5 * pol_dom_10 + 0.4 * pol_broad + 0.4 * out["pol_rescue_5d"]
        + 0.3 * out["pol_top_auth_5d"] + 0.8 * out["zt_rsn_policy"].astype(np.float32) - 0.5 * out["pol_crack_5d"]
    ).astype(np.float32)
    out["pol_macro_shock"] = ((out["pol_rescue_5d"] + 0.5 * out["pol_liq_5d"] + 0.8 * out["pol_top_auth_5d"]) * np.maximum(0.0, -c1a["csi300_dd60"].to_numpy(np.float32))).astype(np.float32)

    valid_us = us_cids >= 0
    us_c_safe = np.maximum(us_cids, 0)
    out["us_cid"] = us_cids
    for k in ("r1", "r5", "r20", "r60", "ex20", "ex60"):
        out[f"us_chain_{k}"] = np.where(valid_us, np.nan_to_num(us_ctx[k][sig_ti_arr, us_c_safe], nan=0.0), 0.0).astype(np.float32)
    out["us_scissor_20d"] = np.where(valid_us, out["us_chain_r20"] - c1a["ret_20d"].fillna(0.0).to_numpy(np.float32), 0.0).astype(np.float32)
    out["us_scissor_60d"] = np.where(valid_us, out["us_chain_r60"] - c1a["ret_60d"].fillna(0.0).to_numpy(np.float32), 0.0).astype(np.float32)
    out["us_sw2_scissor_20d"] = np.where(valid_us, out["us_chain_r20"] - c1a["sw2_r20"].fillna(0.0).to_numpy(np.float32), 0.0).astype(np.float32)
    out["us_spy_r1"] = np.nan_to_num(us_ctx["spy_r1"][sig_ti_arr], nan=0.0).astype(np.float32)
    out["us_qqq_r20"] = np.nan_to_num(us_ctx["qqq_r20"][sig_ti_arr], nan=0.0).astype(np.float32)

    # 6. Strict < T+1 09:25 CNINFO Toxic Notices + IR/Comm/Broker/IndRep/Biz/Industry Heat
    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    tox_df = pd.read_sql_query(
        "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE trade_date_avail <= ? AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')",
        con_cn, params=(cutoff,),
    )
    con_cn.close()
    tox_df["code6"] = tox_df["sec_code"].astype(str).str[:6].str.zfill(6)
    tox_df = tox_df[tox_df["code6"].isin(req_c6) & tox_df["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
    tox_df["pub_dt"] = tox_df["pub_datetime_cst"].astype(str).str[:10]
    tox_df["pub_hm"] = tox_df["pub_datetime_cst"].astype(str).str[11:16]
    tox_df["eff_avail_dt"] = np.where(tox_df["pub_hm"] <= "09:25", tox_df["pub_dt"], pd.to_datetime(tox_df["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    tox_ev = {c6: grp["eff_avail_dt"].to_numpy() for c6, grp in tox_df.groupby("code6", sort=False)}
    t1_dates = np.array([cal[min(int(t) + 1, T - 1)] for t in sig_ti_arr], dtype="<U10")
    out["tox_90d_t1_0925"] = (_attach_ev_counts(t1_dates, c_codes, tox_ev, cal_arr, d2i, (90,), "tx")["tx_90d"] > 0).astype(np.int8)
    del tox_df, tox_ev

    con_ir = sqlite3.connect(f"file:{IR_DB}?mode=ro", uri=True)
    ir_df = pd.read_sql_query("SELECT sec_code, trade_date_avail FROM ir_qa WHERE trade_date_avail <= ?", con_ir, params=(cutoff,))
    con_ir.close()
    ir_df["code6"] = ir_df["sec_code"].astype(str).str[:6].str.zfill(6)
    ir_df = ir_df[ir_df["code6"].isin(req_c6)]
    ir_cnt = _attach_ev_counts(c_dates, c_codes, {c6: g["trade_date_avail"].astype(str).str[:10].to_numpy() for c6, g in ir_df.groupby("code6")}, cal_arr, d2i, (5, 20, 60), "ir_qa")
    out.update(ir_cnt)
    out["ir_qa_surge"] = (ir_cnt["ir_qa_5d"].astype(np.float32) * 12.0 / np.maximum(ir_cnt["ir_qa_60d"].astype(np.float32), 1.0)).astype(np.float32)
    del ir_df

    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    cm_df = pd.read_sql_query("SELECT symbol, substr(pub_datetime_cst,1,10) AS dt FROM community_posts WHERE symbol != '' AND pub_datetime_cst <= ?", con_cm, params=(f"{cutoff} 23:59:59",))
    con_cm.close()
    cm_df["code6"] = cm_df["symbol"].astype(str).str.replace(r"^[A-Za-z]+", "", regex=True).str[:6].str.zfill(6)
    cm_df = cm_df[cm_df["code6"].isin(req_c6)]
    cm_cnt = _attach_ev_counts(c_dates, c_codes, {c6: g["dt"].to_numpy() for c6, g in cm_df.groupby("code6")}, cal_arr, d2i, (5, 20), "comm")
    out["comm_5d"] = cm_cnt["comm_5d"]; out["comm_20d"] = cm_cnt["comm_20d"]
    out["comm_heat_ratio"] = (cm_cnt["comm_5d"].astype(np.float32) * 4.0 / np.maximum(cm_cnt["comm_20d"].astype(np.float32), 1.0)).astype(np.float32)
    del cm_df

    br_df = pd.read_parquet(BROKER_PQ, columns=["publish_date", "code", "is_first_coverage"], filters=[("publish_date", "<=", cutoff)])
    br_df["code6"] = br_df["code"].astype(str).str[:6].str.zfill(6)
    br_df = br_df[br_df["code6"].isin(req_c6)]
    br_cnt = _attach_ev_counts(c_dates, c_codes, {c6: g["publish_date"].astype(str).str[:10].to_numpy() for c6, g in br_df.groupby("code6")}, cal_arr, d2i, (5, 20), "stk_rep", strict_lt=True)
    out.update(br_cnt)
    br_fc = br_df[br_df["is_first_coverage"].fillna(False).to_numpy(bool)]
    out["stk_first_cov_20d"] = _attach_ev_counts(c_dates, c_codes, {c6: g["publish_date"].astype(str).str[:10].to_numpy() for c6, g in br_fc.groupby("code6")}, cal_arr, d2i, (20,), "fc", strict_lt=True)["fc_20d"]
    del br_df, br_fc

    ir_rep = pd.read_parquet(IND_REP_PQ, columns=["publish_date", "industry_name"], filters=[("publish_date", "<=", cutoff)])
    ind_cnt = _attach_ev_counts(c_dates, sw2_arr, {nm: g["publish_date"].astype(str).str[:10].to_numpy() for nm, g in ir_rep.groupby("industry_name")}, cal_arr, d2i, (5, 20), "ind_rep", strict_lt=True)
    out.update(ind_cnt)
    out["ind_rep_surge_5v20"] = (ind_cnt["ind_rep_5d"].astype(np.float32) * 4.0 / np.maximum(ind_cnt["ind_rep_20d"].astype(np.float32), 1.0)).astype(np.float32)
    del ir_rep

    biz = pd.read_parquet(BIZ_PQ, columns=["pit_avail_date", "code", "item_name", "is_emerging_year_add"], filters=[("pit_avail_date", "<=", cutoff)])
    biz["code6"] = biz["code"].astype(str).str[:6].str.zfill(6)
    biz = biz[biz["code6"].isin(req_c6)]
    em_dates = biz[biz["is_emerging_year_add"].fillna(False).to_numpy(bool)].groupby("code6")["pit_avail_date"].min().astype(str).to_dict()
    biz_items: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in biz.itertuples(index=False):
        biz_items[str(r.code6)].append((str(r.pit_avail_date)[:10], str(r.item_name or "")))
    out["biz_is_emerging"] = np.array([1 if (c in em_dates and em_dates[c] <= d) else 0 for c, d in zip(c_codes, c_dates)], dtype=np.int8)
    out["biz_matches_theme"] = np.array([
        1 if any((len(it) >= 2 and it[:2] in f"{sub_arr[i]} {kpl_arr[i]} {zt_plates[i]}") for dt_b, it in biz_items.get(c_codes[i], []) if dt_b <= c_dates[i] and it != "其他") else 0
        for i in range(M)
    ], dtype=np.int8)
    del biz, biz_items, zt_plates

    # 7. High-Order Pure Physical Interactions (Dim 3/1/2 synergies)
    prev_p60 = c1a["prev_pos_60d_box"].to_numpy(np.float32)
    t2_cold = c1b_min["t2_bsub_cold_ign"].to_numpy(np.float32)
    t2_sp2 = c1b_min["t2_bsub_sp2"].to_numpy(np.float32)
    t2_r5 = c1b_min["t2_bsub_rel_5d"].to_numpy(np.float32)
    t2_r10 = c1b_min["t2_bsub_rel_10d"].to_numpy(np.float32)
    t2_sc4 = c1b_min["t2_scis_t4"].to_numpy(np.float32)
    del c1b_min

    out["ix_cold_x_leader"] = (t2_cold * (out["intra_sub_fb_time_rk"] <= 2).astype(np.float32)).astype(np.float32)
    out["ix_kpl_cold_x_leader"] = (out["kpl_best_cold_ign"] * (out["intra_kpl_fb_time_rk"] <= 2).astype(np.float32)).astype(np.float32)
    out["ix_cold_x_lowpos60"] = (np.maximum(t2_cold, out["kpl_best_cold_ign"]) * (1.0 - prev_p60)).astype(np.float32)
    out["ix_pol_x_cold"] = (out["pol_aligned_score"] * np.log1p(np.maximum(t2_cold, out["kpl_best_cold_ign"]))).astype(np.float32)
    out["ix_pol_x_leader"] = (out["pol_aligned_score"] * (out["intra_sub_fb_time_rk"] == 1).astype(np.float32)).astype(np.float32)
    out["ix_sp_x_lowpos60"] = (t2_sp2 * (1.0 - prev_p60)).astype(np.float32)
    out["ix_rel_lag_5d"] = (t2_r5 - c1a["ret_5d"].fillna(0.0).to_numpy(np.float32)).astype(np.float32)
    out["ix_rel_lag_10d"] = (t2_r10 - c1a["ret_10d"].fillna(0.0).to_numpy(np.float32)).astype(np.float32)
    out["ix_scis_x_lowpos"] = (t2_sc4 * (1.0 - prev_p60)).astype(np.float32)
    out["ix_us_x_lowpos60"] = (out["us_scissor_20d"] * (1.0 - prev_p60)).astype(np.float32)

    bad = [c for c in out if c in FORBIDDEN_FWD_COLS or str(c).startswith("fwd_")]
    assert not bad, f"FORBIDDEN fwd_* cols: {bad}"
    del c1a, prev_p60, t2_cold, t2_sp2, t2_r5, t2_r10, t2_sc4
    gc.collect()

    # Merge shard-by-shard with _tmp_1b_{mode} -> w8_feat_1b_{mode}_part*.parquet (<= 25 MB/shard!)
    base_out = CACHE_DIR / f"w8_feat_1b_{mode}.parquet"
    base_out.unlink(missing_ok=True)
    for old_p in CACHE_DIR.glob(f"w8_feat_1b_{mode}_part*.parquet"):
        old_p.unlink(missing_ok=True)

    cat_keys = list(out.keys())
    off = 0
    n_1b_cols = 0
    for i, tp in enumerate(tmp_1b_parts):
        sub_df = pd.read_parquet(tp)
        n_sub = len(sub_df)
        sub_df.insert(0, "code6", c_codes[off : off + n_sub])
        sub_df.insert(0, "date", c_dates[off : off + n_sub])
        for k in cat_keys:
            sub_df[k] = out[k][off : off + n_sub]
        off += n_sub
        n_1b_cols = sub_df.shape[1]
        out_p = CACHE_DIR / f"w8_feat_1b_{mode}_part{i:03d}.parquet"
        sub_df.to_parquet(out_p, index=False, compression="zstd")
        del sub_df
        tp.unlink(missing_ok=True)
        pa.default_memory_pool().release_unused()
        gc.collect()
    out.clear()
    gc.collect()

    # 8. Separate Causal Forward Net Returns Table (30 bps, for Step 2 IS/VAL factor audit ONLY!)
    ao = np.load(CACHE_DIR / f"w8_px_ao_{tag}.npz", allow_pickle=False)["ao"][:T]
    sell_o, buy_o = sell_o_mat, buy_o_mat
    c_buy, c_sell = calc_fee_rates(30.0)
    fwd_cols: dict[str, np.ndarray] = {"date": c_dates.astype("<U10"), "code6": c_codes.astype("<U6")}
    ent_ti = sig_ti_arr + 1
    ok_in = (ent_ti < T - 1) & ht[np.minimum(ent_ti, T - 1), jj_arr] & buy_o[np.minimum(ent_ti, T - 1), jj_arr]
    p_in = np.where(ok_in, ao[np.minimum(ent_ti, T - 1), jj_arr], np.nan)
    ok_in &= np.isfinite(p_in) & (p_in > 0)
    for h in (3, 5, 10, 15, 20):
        arr = np.full(M, np.nan, dtype=np.float32)
        for ri in np.flatnonzero(ok_in):
            et = int(ent_ti[ri]); m = int(jj_arr[ri])
            xt = min(et + h, T - 1)
            while xt < T - 1 and (not (ht[xt, m] and sell_o[xt, m] and np.isfinite(ao[xt, m]) and ao[xt, m] > 0)):
                xt += 1
            if xt > et and ht[xt, m] and sell_o[xt, m] and np.isfinite(ao[xt, m]) and ao[xt, m] > 0:
                arr[ri] = float((ao[xt, m] * (1.0 - c_sell)) / (p_in[ri] * (1.0 + c_buy)) - 1.0)
        fwd_cols[f"fwd_{h}d"] = arr
    pd.DataFrame(fwd_cols).to_parquet(CACHE_DIR / f"w8_fwd_{mode}.parquet", index=False, compression="zstd")
    print(f"[Sub1B {mode}] saved {M:,} rows, {n_1b_cols} cols across {len(tmp_1b_parts)} shards in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1600.0, f"RSS > 1600: {rss_mb()}"


def build_sub1b(mode: str, stage: str = "all") -> None:
    cutoff = {"iv": "2025-06-30", "trunc": "2024-12-31", "full": "2026-12-02"}[mode]
    if stage == "all":
        py = sys.executable
        subprocess.run([py, str(W8_DIR / "_w8_sub1b_cat_theme.py"), "--mode", mode, "--stage", "t2"], check=True)
        subprocess.run([py, str(W8_DIR / "_w8_sub1b_cat_theme.py"), "--mode", mode, "--stage", "cat"], check=True)
        return
    if stage == "t2":
        _run_stage_t2(mode, cutoff)
    else:
        _run_stage_cat(mode, cutoff)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["iv", "trunc", "full"])
    ap.add_argument("--stage", default="all", choices=["all", "t2", "cat"])
    args = ap.parse_args()
    build_sub1b(args.mode, args.stage)

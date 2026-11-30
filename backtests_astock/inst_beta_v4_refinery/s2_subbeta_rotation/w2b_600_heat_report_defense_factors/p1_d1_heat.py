#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p1_d1_heat.py
Domain 1 (115 factors, `2021_plus_only`):
79-column 3-layer de-drifted `pit_flash_ir_industry_heat_2021_2026.parquet` (SW2 & 60 SUB_THEMEs)
x 3-layer inst_lead_minus_retail_lag x 120d flash footprint non-overheated pullbacks
x overnight/BMO flash burst x HHI/Jaccard/entropy concentration x early_inst_golden_flag mid-army.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import gc
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from s2_w2b_common import (
    DATA_DIR,
    SUBTHEME_KW_PATTERNS,
    SW2_TO_SUBTHEMES,
    DiskArrayStore,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    lag_mat,
    map_pub_dt_to_idx,
    rolling_mean,
    sel_rows,
    sqlite_ro,
)


def _build_pit_stock_subtheme_and_mingmen(ctx: dict, sw2_e: np.ndarray, sw2_names: list[str], sub_ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly PIT `(T_ev, N)` primary/secondary `SUB_THEME` indices + causal `is_mingmen`/`has_ptree`."""
    cutoff, dates_ev = ctx["cutoff"], ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    sub_to_id = {sid: idx for idx, sid in enumerate(sub_ids)}

    sw2_p1 = np.full(len(sw2_names) + 5, -1, dtype=np.int16)
    sw2_p2 = np.full(len(sw2_names) + 5, -1, dtype=np.int16)
    for wid, wname in enumerate(sw2_names):
        subs = SW2_TO_SUBTHEMES.get(wname, [])
        if len(subs) >= 1 and subs[0] in sub_to_id:
            sw2_p1[wid] = sub_to_id[subs[0]]
        if len(subs) >= 2 and subs[1] in sub_to_id:
            sw2_p2[wid] = sub_to_id[subs[1]]

    sub1_mat = sw2_p1[np.clip(sw2_e, 0, len(sw2_names))]
    sub2_mat = sw2_p2[np.clip(sw2_e, 0, len(sw2_names))]

    compiled = [(sub_to_id[sid], re.compile(pat)) for sid, pat in SUBTHEME_KW_PATTERNS if sid in sub_to_id]
    stock_sub_events: dict[int, list[tuple[int, int]]] = defaultdict(list)
    conn = sqlite_ro(DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    cur = conn.execute(
        "SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa "
        "WHERE substr(pub_datetime_cst,1,10) <= ? AND fetch_status='DONE'",
        (cutoff,),
    )
    rows = cur.fetchmany(2500)
    while rows:
        pdts = np.array([r[1] or "" for r in rows], dtype=object)
        eod_arr = map_pub_dt_to_idx(pdts, dates_ev, "15:00:00")
        for i, (c6, _pdt, title, full_text) in enumerate(rows):
            ei = int(eod_arr[i])
            if ei < 0 or ei >= T_ev:
                continue
            cj = c6_j.get(str(c6).zfill(6))
            if cj is None:
                continue
            txt = f"{title or ''}\n{(full_text or '')[:1500]}"
            best_sid, best_hits = -1, 0
            for sid_idx, rx in compiled:
                h = len(rx.findall(txt))
                if h > best_hits:
                    best_hits, best_sid = h, sid_idx
            if best_sid >= 0 and best_hits >= 2:
                stock_sub_events[cj].append((ei, best_sid))
        rows = cur.fetchmany(2500)
    conn.close()

    for cj, evs in stock_sub_events.items():
        evs.sort(key=lambda x: x[0])
        for ei, sid_idx in evs:
            if sub1_mat[ei, cj] != sid_idx:
                sub2_mat[ei:, cj] = sub1_mat[ei:, cj]
                sub1_mat[ei:, cj] = sid_idx

    is_mingmen = np.zeros(N, dtype=np.float32)
    has_ptree = np.zeros(N, dtype=np.float32)
    pt = json.load(open(DATA_DIR / "product_tree_map.json", encoding="utf-8"))
    for ent in pt.get("trees", []):
        cj = c6_j.get(str(ent.get("code") or "").strip().zfill(6))
        if cj is not None:
            has_ptree[cj] = 1.0
            if ent.get("is_mingmen"):
                is_mingmen[cj] = 1.0
    del stock_sub_events, pt
    gc.collect()
    return sub1_mat, sub2_mat, is_mingmen[None, :], has_ptree[None, :]


def build_domain1_heat(ctx: dict, collector: FactorCollector, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Build 115 strictly PIT 3-layer heat x inst-lead-minus-retail-lag factors (`2021_plus_only`)."""
    t0 = time.time()
    print("[S2-W2B-P1] Building Domain 1 (B1_Heat_3Layer_InstLead, 115 factors)...", flush=True)
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    T_21 = T_ev - i21_ev

    trad_e = ds["trad_e"]
    ht_e = ds["ht_e"]
    vocab = ds.get("vocab")
    sw1_n, sw2_n = vocab["sw1"], vocab["sw2"]
    sw1_e = ds["sw1_e"]
    sw2_e = ds["sw2_e"]

    # Read full-ev 2021+ indices needed on `i21_ev:` rows
    dates_21 = dates_ev[i21_ev:]
    d21_i = {str(d): i for i, d in enumerate(dates_21)}

    h_cols = [
        "flash_avail_flag", "ir_avail_flag", "retail_avail_flag", "broker_report_avail_flag",
        "flash_cnt", "flash_share", "flash_share_5d", "flash_share_20d", "flash_share_60d", "flash_share_120d",
        "overnight_cnt", "bmo_cnt", "overnight_share", "overnight_burst",
        "surge_ratio_5d_vs_60d", "share_surge_5d_vs_120d", "heat_z_20d", "heat_z_60d", "mainline_20d_z120",
        "flash_1d_z_60d", "share_pct_rank_5d", "surge_pct_rank_60d",
        "top3_streak_days", "top3_streak_20d", "top5_days_in_20d", "top5_days_in_60d",
        "ir_cnt_5d", "ir_cnt_20d", "ir_overnight_cnt", "ir_share_5d", "ir_share_20d", "ir_share_60d",
        "ir_share_surge_20v60", "ir_surge_z_60d", "flash_x_ir_resonance",
        "broker_report_share", "broker_report_share_z_60d", "broker_first_cov_share",
        "inst_ind_lead_z", "retail_sector_share", "retail_lag_z", "inst_lead_minus_retail_lag",
        "inst_lead_pct_rank", "retail_lag_pct_rank", "early_inst_golden_flag",
        "early_inst_golden_flag_t1", "sw2_ew_ret_5d", "sw2_ew_ret_20d",
        "inst_ind_lead_z_3layer", "inst_lead_minus_retail_lag_3layer",
        "inst_ind_lead_z_3layer_t1", "inst_lead_minus_retail_lag_3layer_t1", "mainline_20d_z120_t1",
    ]
    h_pf = pq.ParquetFile(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet")
    avail_h = set(h_pf.schema_arrow.names)
    h_cols = [c for c in h_cols if c in avail_h]

    # Deterministic 60 SUB_THEME list from 2021-2024 (identical <=2024-12-31 and full)
    sub_set = set()
    for b in h_pf.iter_batches(batch_size=150_000, columns=["trade_date", "theme_layer", "theme_id"]):
        bdf = b.to_pandas()
        bdf = bdf[(bdf["theme_layer"] == "SUB_THEME") & (bdf["trade_date"] <= cutoff)]
        if len(bdf):
            sub_set.update(bdf["theme_id"].unique().tolist())
    sub_ids = sorted(sub_set)
    sub_to_id = {s: i for i, s in enumerate(sub_ids)}
    sw2_to_id = {s: i for i, s in enumerate(sw2_n)}
    K_sw2 = len(sw2_n) + 1
    K_sub = len(sub_ids) + 1

    sw2_lut = {c: np.full((T_21, K_sw2), np.nan, dtype=np.float32) for c in h_cols}
    sub_h_cols = [c for c in h_cols if not c.startswith("sw2_ew_")]
    sub_lut = {c: np.full((T_21, K_sub), np.nan, dtype=np.float32) for c in sub_h_cols}

    for bi, batch in enumerate(h_pf.iter_batches(batch_size=40_000, columns=["trade_date", "theme_layer", "theme_id"] + h_cols)):
        bdf = batch.to_pandas()
        bdf = bdf[bdf["trade_date"] <= cutoff]
        if not len(bdf):
            continue
        bdf["di"] = bdf["trade_date"].map(d21_i).fillna(-1).astype(np.int32)
        bdf = bdf[bdf["di"] >= 0]
        if not len(bdf):
            continue
        ms = bdf["theme_layer"] == "SW2"
        if ms.any():
            sd = bdf[ms]
            ki = sd["theme_id"].map(sw2_to_id).fillna(-1).to_numpy(np.int32)
            ok = ki >= 0
            if ok.any():
                di_o, ki_o = sd["di"].to_numpy(np.int32)[ok], ki[ok]
                for c in h_cols:
                    sw2_lut[c][di_o, ki_o] = sd[c].to_numpy(np.float32)[ok]
        mb = bdf["theme_layer"] == "SUB_THEME"
        if mb.any():
            sb = bdf[mb]
            ki = sb["theme_id"].map(sub_to_id).fillna(-1).to_numpy(np.int32)
            ok = ki >= 0
            if ok.any():
                di_o, ki_o = sb["di"].to_numpy(np.int32)[ok], ki[ok]
                for c in sub_h_cols:
                    sub_lut[c][di_o, ki_o] = sb[c].to_numpy(np.float32)[ok]
        if (bi & 7) == 7:
            pa.default_memory_pool().release_unused()
    del h_pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Pre-compute daily-derived SW2/SUB temporal shifts & velocities BEFORE slicing to `out_idx`!
    for lut in (sw2_lut, sub_lut):
        fav = (np.nan_to_num(lut["flash_avail_flag"], nan=0.0) > 0.5)
        for fc in ("flash_share", "flash_share_5d", "flash_share_20d", "flash_share_60d", "flash_share_120d",
                   "overnight_burst", "overnight_share", "surge_ratio_5d_vs_60d", "share_surge_5d_vs_120d",
                   "heat_z_60d", "mainline_20d_z120", "mainline_20d_z120_t1", "flash_x_ir_resonance"):
            if fc in lut:
                lut[fc] = np.where(fav, lut[fc], np.nan).astype(np.float32)
        lmr = lut["inst_lead_minus_retail_lag_3layer"]
        lut["lmr_3l_chg5"] = (lmr - lag_mat(lmr, 5)).astype(np.float32)
        lut["lmr_3l_chg10"] = (lmr - lag_mat(lmr, 10)).astype(np.float32)
        lut["lmr_3l_chg20"] = (lmr - lag_mat(lmr, 20)).astype(np.float32)
        lut["lmr_3l_ma5"] = rolling_mean(lmr, 5, min_p=2)
        lut["lmr_3l_ma20"] = rolling_mean(lmr, 20, min_p=5)
        lut["lmr_3l_accel5_20"] = (lut["lmr_3l_ma5"] - lut["lmr_3l_ma20"]).astype(np.float32)
        lut["lmr_3l_minus_2l"] = (lmr - lut["inst_lead_minus_retail_lag"]).astype(np.float32)
        lut["mainline_5d_chg"] = (lut["mainline_20d_z120"] - lag_mat(lut["mainline_20d_z120"], 5)).astype(np.float32)
        lut["bmo_ratio"] = np.where(fav, (np.nan_to_num(lut["bmo_cnt"], nan=0.0) + 1.0) / (np.nan_to_num(lut["flash_cnt"], nan=0.0) + 5.0), np.nan).astype(np.float32)
        lut["ov_cnt_ratio"] = np.where(fav, (np.nan_to_num(lut["overnight_cnt"], nan=0.0) + 1.0) / (np.nan_to_num(lut["flash_cnt"], nan=0.0) + 5.0), np.nan).astype(np.float32)
        lut["ir_5v20_ratio"] = ((np.nan_to_num(lut["ir_cnt_5d"], nan=0.0) / 5.0 + 0.01) / (np.nan_to_num(lut["ir_cnt_20d"], nan=0.0) / 20.0 + 0.01)).astype(np.float32)
        lut["ir_5v60_diff"] = (lut["ir_share_5d"] - lut["ir_share_60d"]).astype(np.float32)
        lut["flash_5v120_div"] = np.where(fav, (lut["flash_share_5d"] + 1e-4) / (lut["flash_share_120d"] + 1e-4), np.nan).astype(np.float32)
        lut["heat_accel_5v20"] = np.where(fav, lut["flash_share_5d"] - lut["flash_share_20d"], np.nan).astype(np.float32)
        lut["tri_3l_blend"] = ((np.clip(np.nan_to_num(lut["heat_z_60d"], nan=0.0), -2.0, 4.0) + np.clip(np.nan_to_num(lut["ir_surge_z_60d"], nan=0.0), -2.0, 4.0) + np.clip(np.nan_to_num(lut["broker_report_share_z_60d"], nan=0.0), -2.0, 4.0)) / 3.0).astype(np.float32)

    # Determine which output rows are `>= i21_ev`
    full_ev_idx = np.arange(T_ev, dtype=np.int32) if out_idx is None else out_idx
    ge21_pos = np.flatnonzero(full_ev_idx >= i21_ev)
    idx_21_req = full_ev_idx[ge21_pos] - i21_ev
    M = len(full_ev_idx)
    M21 = len(idx_21_req)

    # Build stock->SUB_THEME map on FULL eval dates first, then slice to M21!
    from s2_w2b_common import build_sw123_pit
    _, sw2_full_daily, _, _ = build_sw123_pit(ctx)
    sub1_full, sub2_full, is_mingmen, has_ptree = _build_pit_stock_subtheme_and_mingmen(ctx, sw2_full_daily, sw2_n, sub_ids)
    del sw2_full_daily
    gc.collect()

    sw2_m = np.where((sw2_e >= 0) & (sw2_e < len(sw2_n)), sw2_e, len(sw2_n)).astype(np.int16)
    sw2_m21 = sw2_m[ge21_pos]
    sub1_m21 = np.where(sub1_full[full_ev_idx[ge21_pos]] >= 0, sub1_full[full_ev_idx[ge21_pos]], len(sub_ids)).astype(np.int16)
    sub2_m21 = np.where(sub2_full[full_ev_idx[ge21_pos]] >= 0, sub2_full[full_ev_idx[ge21_pos]], len(sub_ids)).astype(np.int16)
    del sub1_full, sub2_full

    # Also clear DiskArrayStore LRU between sections and slice sw2/sub lut cleanly
    if out_idx is not None:
        for lut in (sw2_lut, sub_lut):
            for col_nm in list(lut.keys()):
                if len(idx_21_req) > 0:
                    lut[col_nm] = lut[col_nm][idx_21_req].copy()
                else:
                    lut[col_nm] = lut[col_nm][:0].copy()
        idx_21_req_local = np.arange(M21, dtype=np.int32)
        gc.collect()
    else:
        idx_21_req_local = idx_21_req

    # Also prepare SW1 groups on M21 for intra-SW1 ranking of SW2 heat
    sw1_m21 = sw1_e[ge21_pos]
    trad_21 = trad_e[ge21_pos]
    ht_21 = ht_e[ge21_pos]
    del sw1_e, sw2_e, trad_e, ht_e
    ds._lru.clear()
    gc.collect()

    def _m_sw2(col: str) -> np.ndarray:
        arr = sw2_lut[col][idx_21_req_local[:, None], sw2_m21]
        return np.where(ht_21, arr, np.nan).astype(np.float32)

    def _m_sub(col: str, mode: str = "wt") -> np.ndarray:
        m = sub_lut[col]
        v1 = m[idx_21_req_local[:, None], sub1_m21]
        v2 = m[idx_21_req_local[:, None], sub2_m21]
        if mode == "max":
            out = np.where(np.isfinite(v1) & np.isfinite(v2), np.maximum(v1, v2), np.where(np.isfinite(v1), v1, v2))
        else:
            out = np.where(np.isfinite(v1) & np.isfinite(v2), 0.7 * v1 + 0.3 * v2, np.where(np.isfinite(v1), v1, v2))
        return np.where(ht_21, out, np.nan).astype(np.float32)

    # Regime daily 1D series aligned to idx_21_req
    reg = pd.read_parquet(DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet")
    reg = reg[reg["trade_date"] <= cutoff].copy()
    reg_df = pd.DataFrame({"trade_date": dates_21}).merge(reg, on="trade_date", how="left")
    reg_sub = reg_df.iloc[idx_21_req].reset_index(drop=True)
    del reg, reg_df

    def _r1(col: str, default: float = np.nan) -> np.ndarray:
        if col not in reg_sub.columns:
            return np.full((M21, 1), default, dtype=np.float32)
        return reg_sub[col].to_numpy(np.float32)[:, None]

    hhi5 = _r1("heat_hhi_5d", 0.03)
    sw2_hhi5 = _r1("sw2_heat_hhi_5d", 0.03)
    hhi20 = _r1("heat_hhi_20d", 0.03)
    surge_hhi5 = _r1("surge_hhi_5d", 0.03)
    jacc5 = _r1("top3_jaccard_5d", 0.3)
    sw2_jacc5 = _r1("sw2_top3_jaccard_5d", 0.3)
    jacc20 = _r1("top3_jaccard_20d", 0.3)
    jacc20_120 = _r1("top5_20v120_jaccard_20d", 0.3)
    ent_n20 = _r1("heat_entropy_norm_20d", 0.85)
    ldr_turn20 = _r1("leader_turnover_20d", 0.5)
    t1_stk = _r1("top1_streak_days", 1.0)
    t1_20_120_stk = _r1("top1_20v120_streak", 1.0)
    top1_sh20 = _r1("top1_share_20d", 0.08)
    n_surg = _r1("n_surging_themes_z15", 5.0)
    mkt_t1_z = _r1("mkt_top1_surge_z", 1.5)
    tr_t1 = reg_sub["text_regime_t1"].fillna("").astype(str).to_numpy()
    is_unip_t1 = (tr_t1 == "UNIPOLAR_MAINLINE").astype(np.float32)[:, None]
    is_fast_t1 = (tr_t1 == "FAST_ROTATION").astype(np.float32)[:, None]
    is_cold_t1 = (tr_t1 == "COLD_DISPERSED").astype(np.float32)[:, None]

    # Pre-sliced stock anchors on M21
    r5_21 = ds["r5_e"][ge21_pos]
    r20_21 = ds["r20_e"][ge21_pos]
    fmv_21 = ds["fmv_e"][ge21_pos]
    is_20_21 = ds["is_20_e"][ge21_pos]
    rk_r5_21 = ds["rk_r5"][ge21_pos]
    rk_neg_r5_21 = cs_rank_pct(-r5_21, trad_21)
    rk_r20_21 = ds["rk_r20"][ge21_pos]
    rk_dd60_21 = ds["rk_dd60"][ge21_pos]
    rk_spk1_21 = ds["rk_spk1"][ge21_pos]
    rk_spk5_21 = ds["rk_spk5"][ge21_pos]
    prev_ldr_21 = ds["prev_ldr"][ge21_pos]
    in_sw2_r20_21 = ds["in_sw2_r20"][ge21_pos]
    in_sw2_r5_21 = ds["in_sw2_r5"][ge21_pos]

    def _emit(nm: str, mat21: np.ndarray, desc: str = "", gr: str = "continuous") -> None:
        full = np.full((M, N), np.nan, dtype=np.float32)
        if M21 > 0:
            full[ge21_pos] = np.where(ht_21, mat21, np.nan).astype(np.float32)
        collector.add(nm, "B1_Heat_3Layer_InstLead", full, desc, gr, "2021_plus_only")

    # === 1A: 3-Layer Inst Lead minus Retail Lag (26 factors) ===
    sw2_lmr3 = _m_sw2("inst_lead_minus_retail_lag_3layer")
    sub_lmr3 = _m_sub("inst_lead_minus_retail_lag_3layer")
    rk_sw2_lmr3 = cs_rank_pct(sw2_lmr3, trad_21)
    rk_sub_lmr3 = cs_rank_pct(sub_lmr3, trad_21)
    dual_lmr3 = (0.5 * rk_sw2_lmr3 + 0.5 * rk_sub_lmr3).astype(np.float32)

    _emit("b1_sw2_lmr_3layer", sw2_lmr3, "SW2 3-layer inst lead minus retail lag")
    _emit("b1_sw2_lmr_3layer_t1", _m_sw2("inst_lead_minus_retail_lag_3layer_t1"), "SW2 3-layer LMR morning t1")
    _emit("b1_sw2_inst_lead_z_3layer", _m_sw2("inst_ind_lead_z_3layer"), "SW2 3-layer institutional lead Z")
    _emit("b1_sw2_inst_lead_3l_t1", _m_sw2("inst_ind_lead_z_3layer_t1"), "SW2 3-layer institutional lead Z t1")
    _emit("b1_sw2_lmr_3l_minus_2l", _m_sw2("lmr_3l_minus_2l"), "SW2 3-layer minus 2-layer LMR spread")
    _emit("b1_sw2_lmr_3l_chg5", _m_sw2("lmr_3l_chg5"), "SW2 3-layer LMR 5d velocity")
    _emit("b1_sw2_lmr_3l_chg10", _m_sw2("lmr_3l_chg10"), "SW2 3-layer LMR 10d velocity")
    _emit("b1_sw2_lmr_3l_ma5", _m_sw2("lmr_3l_ma5"), "SW2 3-layer LMR 5d smoothed")
    _emit("b1_sw2_lmr_3l_ma20", _m_sw2("lmr_3l_ma20"), "SW2 3-layer LMR 20d smoothed")
    _emit("b1_sw2_lmr_3l_accel5_20", _m_sw2("lmr_3l_accel5_20"), "SW2 3-layer LMR 5d vs 20d acceleration")
    _emit("b1_sub_lmr_3layer", sub_lmr3, "SUB_THEME 3-layer inst lead minus retail lag")
    _emit("b1_sub_lmr_3layer_t1", _m_sub("inst_lead_minus_retail_lag_3layer_t1"), "SUB_THEME 3-layer LMR t1")
    _emit("b1_sub_inst_lead_z_3l", _m_sub("inst_ind_lead_z_3layer"), "SUB_THEME 3-layer institutional lead Z")
    _emit("b1_sub_lmr_3l_minus_2l", _m_sub("lmr_3l_minus_2l"), "SUB_THEME 3-layer minus 2-layer LMR")
    _emit("b1_sub_lmr_3l_chg5", _m_sub("lmr_3l_chg5"), "SUB_THEME 3-layer LMR 5d velocity")
    _emit("b1_sub_lmr_3l_chg20", _m_sub("lmr_3l_chg20"), "SUB_THEME 3-layer LMR 20d velocity")
    _emit("b1_sub_lmr_3l_ma5", _m_sub("lmr_3l_ma5"), "SUB_THEME 3-layer LMR 5d smoothed")
    _emit("b1_dual_lmr_3l_blend", dual_lmr3, "50/50 blended SW2+SUB 3-layer LMR rank")
    _emit("b1_sub_minus_sw2_lmr_3l", sub_lmr3 - sw2_lmr3, "SUB minus SW2 3-layer LMR niche focus")
    _emit("b1_sub_max_lmr_3l", _m_sub("inst_lead_minus_retail_lag_3layer", mode="max"), "Max matched SUB_THEME 3-layer LMR")

    sw2_rl_rk = _m_sw2("retail_lag_pct_rank")
    sub_rl_rk = _m_sub("retail_lag_pct_rank")
    _emit("b1_sw2_inst_lead_pct_rk", _m_sw2("inst_lead_pct_rank"), "SW2 institutional lead pct rank")
    _emit("b1_sw2_retail_lag_pct_rk", sw2_rl_rk, "SW2 retail lag pct rank")
    _emit("b1_sw2_1m_retail_rk", 1.0 - sw2_rl_rk, "SW2 1 - retail crowding pct rank")
    _emit("b1_sub_inst_pct_rk", _m_sub("inst_lead_pct_rank"), "SUB_THEME institutional lead pct rank")
    _emit("b1_sub_retail_pct_rk", sub_rl_rk, "SUB_THEME retail lag pct rank")
    from s2_w2b_common import within_sw_rank_pct
    _emit("b1_sw2_lmr_3l_in_sw1_rk", within_sw_rank_pct(sw2_lmr3, sw1_m21, trad_21, vocab["unk1"], 3), "SW2 3-layer LMR rank within parent SW1")
    del sw2_lmr3, sub_lmr3
    gc.collect()

    # === 1B: Structural 120d Flash Footprint & Non-Overheated Pullbacks (24 factors) ===
    sw2_ml120 = _m_sw2("mainline_20d_z120")
    sub_ml120 = _m_sub("mainline_20d_z120")
    rk_sw2_ml120 = cs_rank_pct(sw2_ml120, trad_21)
    rk_sub_ml120 = cs_rank_pct(sub_ml120, trad_21)
    low_r20 = (r20_21 < 0.08).astype(np.float32)

    _emit("b1_sw2_flash_sh120", _m_sw2("flash_share_120d"), "SW2 120d structural flash share")
    _emit("b1_sw2_mainline_20v120_z", sw2_ml120, "SW2 20d vs 120d mainline Z")
    _emit("b1_sw2_mainline_20v120_t1", _m_sw2("mainline_20d_z120_t1"), "SW2 20d vs 120d mainline Z t1")
    _emit("b1_sw2_flash_5v120_surge", _m_sw2("share_surge_5d_vs_120d"), "SW2 5d vs 120d flash surge")
    _emit("b1_sub_flash_sh120", _m_sub("flash_share_120d"), "SUB_THEME 120d structural flash share")
    _emit("b1_sub_mainline_20v120_z", sub_ml120, "SUB_THEME 20d vs 120d mainline Z")
    _emit("b1_sub_flash_5v120_surge", _m_sub("share_surge_5d_vs_120d"), "SUB_THEME 5d vs 120d flash surge")
    _emit("b1_sub_mainline_5d_chg", _m_sub("mainline_5d_chg"), "SUB_THEME mainline 20v120 5d delta")

    _emit("b1_sw2_mainline120_x_pull5", rk_sw2_ml120 * rk_neg_r5_21, "SW2 120d mainline x 5d pullback")
    _emit("b1_sub_mainline120_x_pull5", rk_sub_ml120 * rk_neg_r5_21, "SUB_THEME 120d mainline x 5d pullback")
    _emit("b1_sw2_mainline120_x_low_r20", rk_sw2_ml120 * (0.2 + 0.8 * low_r20) * rk_dd60_21, "SW2 120d mainline x non-overheated r20<8% dd60")
    _emit("b1_sub_mainline120_x_low_r20", rk_sub_ml120 * (0.2 + 0.8 * low_r20) * rk_dd60_21, "SUB_THEME 120d mainline x r20<8% dd60")
    _emit("b1_sw2_mainline120_x_vol_dry", rk_sw2_ml120 * (1.0 - rk_spk5_21) * (0.3 + 0.7 * (r5_21 <= 0.02).astype(np.float32)), "SW2 120d mainline x dry-vol quiet accumulation")
    _emit("b1_sub_mainline120_x_vol_dry", rk_sub_ml120 * (1.0 - rk_spk5_21) * (0.3 + 0.7 * (r5_21 <= 0.02).astype(np.float32)), "SUB_THEME 120d mainline x dry-vol quiet accumulation")
    _emit("b1_sw2_mainline120_x_dd60", rk_sw2_ml120 * rk_dd60_21, "SW2 120d mainline x dd60 oversold")
    _emit("b1_sub_mainline120_x_prevldr", rk_sub_ml120 * prev_ldr_21, "SUB_THEME 120d mainline x prev_leader")
    _emit("b1_sw2_top5_days_60d", _m_sw2("top5_days_in_60d"), "SW2 top5 heat days in 60d")
    sub_t5_60 = _m_sub("top5_days_in_60d")
    _emit("b1_sub_top5_days_60d", sub_t5_60, "SUB_THEME top5 heat days in 60d")
    _emit("b1_sw2_top3_streak_20d", _m_sw2("top3_streak_20d"), "SW2 top3 heat days in 20d")
    _emit("b1_sub_top3_streak_20d", _m_sub("top3_streak_20d"), "SUB_THEME top3 heat days in 20d")
    _emit("b1_sw2_flash_sh5_div_120", _m_sw2("flash_5v120_div"), "SW2 flash 5d/120d structural share ratio")
    _emit("b1_sub_flash_sh5_div_120", _m_sub("flash_5v120_div"), "SUB_THEME flash 5d/120d share ratio")
    _emit("b1_sw2_mainline_unpriced_gap", rk_sw2_ml120 - cs_rank_pct(_m_sw2("sw2_ew_ret_20d"), trad_21), "SW2 120d mainline rank minus sector 20d return rank")
    _emit("b1_sw2_heat_accel_5v60_x_pull", cs_rank_pct(_m_sw2("surge_ratio_5d_vs_60d"), trad_21) * rk_neg_r5_21, "SW2 5v60 heat surge x 5d pullback")
    del sw2_ml120, sub_ml120, sub_t5_60
    gc.collect()

    # === 1C: Overnight/BMO Flash Catalysis + IR Q&A + Heat-Layer Broker Coverage (22 factors) ===
    sw2_ovb = _m_sw2("overnight_burst")
    sub_ovb = _m_sub("overnight_burst")
    rk_sw2_ovb = cs_rank_pct(sw2_ovb, trad_21)
    rk_sub_ovb = cs_rank_pct(sub_ovb, trad_21)

    _emit("b1_sw2_ov_burst_guard", sw2_ovb, "SW2 overnight flash burst (flash_avail guarded)")
    _emit("b1_sw2_ov_share", _m_sw2("overnight_share"), "SW2 overnight flash share")
    _emit("b1_sw2_bmo_ratio", _m_sw2("bmo_ratio"), "SW2 BMO pre-market flash density ratio")
    _emit("b1_sw2_ov_cnt_ratio", _m_sw2("ov_cnt_ratio"), "SW2 overnight flash density ratio")
    _emit("b1_sub_ov_burst_guard", sub_ovb, "SUB_THEME overnight flash burst")
    _emit("b1_sub_ov_share", _m_sub("overnight_share"), "SUB_THEME overnight flash share")
    _emit("b1_sub_bmo_ratio", _m_sub("bmo_ratio"), "SUB_THEME BMO pre-market flash density ratio")
    _emit("b1_sub_ov_cnt_ratio", _m_sub("ov_cnt_ratio"), "SUB_THEME overnight flash density ratio")
    _emit("b1_sw2_ir_ov_cnt_norm", np.log1p(np.maximum(_m_sw2("ir_overnight_cnt"), 0.0)), "SW2 overnight IR Q&A log count")
    _emit("b1_sub_ir_ov_cnt_norm", np.log1p(np.maximum(_m_sub("ir_overnight_cnt"), 0.0)), "SUB_THEME overnight IR Q&A log count")
    _emit("b1_sw2_ov_burst_x_low_ret", rk_sw2_ovb * (1.0 - sw2_rl_rk), "SW2 overnight burst x low retail lag")
    _emit("b1_sub_ov_burst_x_low_ret", rk_sub_ovb * (1.0 - sub_rl_rk), "SUB_THEME overnight burst x low retail lag")
    _emit("b1_sw2_ov_burst_x_spk1", rk_sw2_ovb * rk_spk1_21, "SW2 overnight burst x T0 volume spike")
    _emit("b1_sw2_ir_cnt_5v20_ratio", _m_sw2("ir_5v20_ratio"), "SW2 IR Q&A 5d vs 20d velocity ratio")
    _emit("b1_sub_ir_cnt_5v20_ratio", _m_sub("ir_5v20_ratio"), "SUB_THEME IR Q&A 5d vs 20d velocity ratio")
    _emit("b1_sw2_ir_share_5v60_diff", _m_sw2("ir_5v60_diff"), "SW2 IR share 5d minus 60d")
    _emit("b1_sw2_broker_cov_share_h", _m_sw2("broker_report_share"), "SW2 heat-layer broker report share")
    _emit("b1_sw2_broker_z60_h", _m_sw2("broker_report_share_z_60d"), "SW2 heat-layer broker report Z60")
    sw2_bfc = _m_sw2("broker_first_cov_share")
    _emit("b1_sw2_broker_fc_share_h", sw2_bfc, "SW2 heat-layer broker first-coverage share")
    _emit("b1_sub_broker_fc_share_h", _m_sub("broker_first_cov_share"), "SUB_THEME heat-layer broker first-cov share")
    _emit("b1_sw2_broker_fc_x_ir", cs_rank_pct(sw2_bfc, trad_21) * cs_rank_pct(_m_sw2("ir_surge_z_60d"), trad_21), "SW2 first-cov share x IR Q&A surge")
    _emit("b1_sub_3l_flash_ir_br", _m_sub("tri_3l_blend"), "SUB_THEME 3-layer composite (Flash + IR + Broker Z60)")
    del sw2_ovb, sub_ovb, sw2_bfc
    gc.collect()

    # === 1D: Heat Acceleration x Regime Concentration (22 factors) ===
    sw2_hz60 = _m_sw2("heat_z_60d")
    sub_hz60 = _m_sub("heat_z_60d")
    sw2_fxir = _m_sw2("flash_x_ir_resonance")
    sub_fxir = _m_sub("flash_x_ir_resonance")
    _emit("b1_reg_hhi5_x_sw2_lmr", (0.5 + 15.0 * np.clip(sw2_hhi5, 0.0, 0.1)) * rk_sw2_lmr3, "SW2 heat HHI 5d x SW2 3L LMR")
    _emit("b1_reg_hhi20_x_sub_lmr", (0.5 + 15.0 * np.clip(hhi20, 0.0, 0.1)) * rk_sub_lmr3, "Market heat HHI 20d x SUB 3L LMR")
    _emit("b1_reg_jacc20_x_sub_ml", (0.3 + np.nan_to_num(jacc20, 0.2)) * rk_sub_ml120, "Top3 Jaccard 20d x SUB mainline 20v120")
    _emit("b1_reg_jacc5_x_sw2_3l", (0.3 + np.nan_to_num(sw2_jacc5, 0.2)) * rk_sw2_lmr3, "SW2 Top3 Jaccard 5d x SW2 3L LMR")
    _emit("b1_reg_unip_t1_x_sub_3l", (0.3 + is_unip_t1) * rk_sub_lmr3 * prev_ldr_21, "Unipolar regime t1 x SUB 3L LMR x prev_leader")
    _emit("b1_reg_fast_t1_x_sw2_pull", (0.3 + is_fast_t1) * rk_sw2_lmr3 * rk_neg_r5_21, "FastRot regime t1 x SW2 3L LMR x 5d pullback")
    _emit("b1_reg_cold_t1_x_ovb", (0.3 + is_cold_t1) * rk_sw2_ovb * rk_dd60_21, "ColdDispersed regime t1 x overnight burst x dd60")
    _emit("b1_reg_low_ent_x_3l", (1.3 - np.nan_to_num(ent_n20, 0.85)) * dual_lmr3, "Low heat entropy (concentrated mainline) x dual 3L LMR")
    _emit("b1_reg_turn_low_x_sub_acc", (1.2 - np.nan_to_num(ldr_turn20, 0.5)) * cs_rank_pct(_m_sub("heat_accel_5v20"), trad_21), "Low leadership turnover x SUB heat acceleration")
    _emit("b1_reg_streak1_x_sub_ml", np.log1p(np.maximum(np.nan_to_num(t1_stk, 1.0), 0.0)) * rk_sub_ml120, "Top1 streak days x SUB mainline 20v120")
    _emit("b1_reg_20v120_streak_x_mid", (0.3 + 0.1 * np.clip(np.nan_to_num(t1_20_120_stk, 1.0), 0.0, 15.0)) * rk_sub_ml120 * (0.3 + 0.7 * (fmv_21 < 150.0).astype(np.float32)), "Top1 20v120 streak x SUB mainline x <150yi")
    _emit("b1_reg_top1_sh20_x_in_sw2", (0.3 + np.nan_to_num(top1_sh20, 0.08)) * cs_rank_pct(sw2_hz60, trad_21) * in_sw2_r20_21, "Top1 share 20d x SW2 heat Z60 x intra-SW2 leader")
    _emit("b1_reg_top3_j20v120_x_sub", (0.3 + np.nan_to_num(jacc20_120, 0.2)) * rk_sub_lmr3, "Top5 20v120 Jaccard x SUB 3L LMR")
    _emit("b1_reg_nsurg_anti_whack", np.where(np.nan_to_num(n_surg, 0.0) >= 9.0, -cs_rank_pct(_m_sw2("retail_lag_z"), trad_21), dual_lmr3).astype(np.float32), "Anti-whack-a-mole when >=9 themes surge simultaneously")
    _emit("b1_reg_surge_hhi5_x_brk", (0.5 + 10.0 * np.clip(surge_hhi5, 0.0, 0.1)) * cs_rank_pct(_m_sw2("surge_ratio_5d_vs_60d"), trad_21) * rk_spk5_21, "Surge HHI 5d x SW2 heat surge x vol spike")
    _emit("b1_sw2_top5_20d_x_jacc", (_m_sw2("top5_days_in_20d") / 20.0) * (0.4 + 0.6 * np.nan_to_num(jacc20, 0.2)), "SW2 top5-in-20d persistence x Jaccard20")
    _emit("b1_sub_top5_20d_x_jacc", (_m_sub("top5_days_in_20d") / 20.0) * (0.4 + 0.6 * np.nan_to_num(jacc20, 0.2)), "SUB top5-in-20d persistence x Jaccard20")
    _emit("b1_sw2_heat_accel_x_hhi", cs_rank_pct(_m_sw2("heat_accel_5v20"), trad_21) * (0.5 + 15.0 * np.clip(sw2_hhi5, 0.0, 0.1)), "SW2 flash 5v20 accel x SW2 HHI 5d")
    _emit("b1_sub_heat_accel_x_hhi", cs_rank_pct(_m_sub("heat_accel_5v20"), trad_21) * (0.5 + 15.0 * np.clip(hhi5, 0.0, 0.1)), "SUB flash 5v20 accel x heat HHI 5d")
    _emit("b1_sw2_flashir_x_unip", cs_rank_pct(sw2_fxir, trad_21) * (0.4 + 0.6 * np.nan_to_num(is_unip_t1, 0.5)), "SW2 flash*IR resonance x unipolar regime")
    _emit("b1_sub_flashir_x_unip", cs_rank_pct(sub_fxir, trad_21) * (0.4 + 0.6 * np.nan_to_num(is_unip_t1, 0.5)), "SUB flash*IR resonance x unipolar regime")
    _emit("b1_reg_mkt_top1z_x_20cm", (0.4 + 0.2 * np.clip(np.nan_to_num(mkt_t1_z, 1.0), 0.0, 5.0)) * (0.4 + 0.6 * is_20_21) * rk_sub_lmr3, "Market top1 surge Z x 20cm x SUB 3L LMR")
    del sw2_hz60, sub_hz60, sw2_fxir, sub_fxir
    gc.collect()

    # === 1E: early_inst_golden_flag x Non-Overheated Intra-SW2 Mid-Army & Mingmen (21 factors) ===
    sw2_g = _m_sw2("early_inst_golden_flag")
    sw2_g_t1 = _m_sw2("early_inst_golden_flag_t1")
    sub_g = _m_sub("early_inst_golden_flag", mode="max")
    mid_army = ((in_sw2_r20_21 >= 0.40) & (in_sw2_r20_21 <= 0.80)).astype(np.float32)
    cap_lt150 = (fmv_21 < 150.0).astype(np.float32)
    cap_30_150 = ((fmv_21 >= 30.0) & (fmv_21 <= 150.0)).astype(np.float32)
    not_ext20 = (r20_21 < 0.12).astype(np.float32)
    not_top_chased = (1.0 - 0.5 * (in_sw2_r20_21 > 0.85).astype(np.float32))

    _emit("b1_sw2_golden_flag", sw2_g, "SW2 early institutional golden flag (inst>=85% & retail<=65%)", "binary")
    _emit("b1_sub_golden_flag", sub_g, "SUB_THEME early institutional golden flag", "binary")
    _emit("b1_sw2_golden_t1_x_mid_army", (0.2 + sw2_g_t1) * (0.2 + 0.8 * mid_army) * (0.4 + 0.6 * cap_lt150), "SW2 golden t1 x intra-SW2 40-80% mid-army <150yi")
    _emit("b1_sub_golden_x_mid_army", (0.2 + sub_g) * (0.2 + 0.8 * mid_army) * (0.4 + 0.6 * cap_lt150), "SUB golden x intra-SW2 40-80% mid-army <150yi")
    _emit("b1_sw2_golden_x_low_r20", (0.2 + sw2_g) * (0.3 + 0.7 * not_ext20) * in_sw2_r5_21, "SW2 golden x non-extended r20<12% x intra-SW2 5d rank")
    _emit("b1_sub_golden_x_low_r20", (0.2 + sub_g) * (0.3 + 0.7 * not_ext20) * in_sw2_r5_21, "SUB golden x non-extended r20<12% x intra-SW2 5d rank")
    _emit("b1_sw2_golden_x_pull5", (0.2 + sw2_g) * (0.3 + 0.7 * (r5_21 <= 0.01).astype(np.float32)) * (1.0 - sw2_rl_rk), "SW2 golden x 5d pullback x quiet retail")
    _emit("b1_sub_golden_x_pull5", (0.2 + sub_g) * (0.3 + 0.7 * (r5_21 <= 0.01).astype(np.float32)) * (1.0 - sub_rl_rk), "SUB golden x 5d pullback x quiet retail")
    _emit("b1_sw2_golden_x_midcap", (0.2 + sw2_g) * (0.2 + 0.8 * cap_30_150) * rk_dd60_21, "SW2 golden x 30-150yi midcap x dd60")
    _emit("b1_sw2_golden_x_vol_break", (0.2 + sw2_g) * rk_spk5_21 * not_top_chased, "SW2 golden x 5d volume breakout (non-overchased)")
    _emit("b1_sub_golden_x_vol_break", (0.2 + sub_g) * rk_spk5_21 * not_top_chased, "SUB golden x 5d volume breakout (non-overchased)")
    _emit("b1_dual_golden_union", np.maximum(sw2_g, sub_g), "Union of SW2 & SUB early_inst_golden_flag", "binary")
    _emit("b1_dual_golden_mid_army_score", (0.2 + 0.5 * sw2_g + 0.5 * sub_g) * np.where(np.isfinite(in_sw2_r20_21), in_sw2_r20_21, 0.5) * (0.3 + 0.7 * not_ext20), "Dual golden x intra-SW2 leader non-extended")
    _emit("b1_mingmen_x_sub_lmr_3l", (0.3 + is_mingmen) * rk_sub_lmr3, "ProductTree is_mingmen bottleneck x SUB 3L LMR")
    _emit("b1_ptree_x_sub_golden", (0.3 + has_ptree) * (0.3 + sub_g) * (1.0 - sub_rl_rk), "ProductTree mapped stock x SUB golden x cold retail")
    _emit("b1_mingmen_x_sw2_mainline", (0.3 + is_mingmen) * rk_sw2_ml120 * (0.3 + 0.7 * not_ext20), "ProductTree is_mingmen x SW2 120d mainline non-extended")
    _emit("b1_sw2_3l_x_non_overheat_mid", rk_sw2_lmr3 * not_top_chased * (1.0 - 0.4 * (fmv_21 > 200.0).astype(np.float32)), "SW2 3L LMR x non-overheated non-megacap")
    _emit("b1_sub_3l_x_non_overheat_mid", rk_sub_lmr3 * not_top_chased * (1.0 - 0.4 * (fmv_21 > 200.0).astype(np.float32)), "SUB 3L LMR x non-overheated non-megacap")
    _emit("b1_sw2_3l_x_clv5", rk_sw2_lmr3 * cs_rank_pct(ds["clv5_e"][ge21_pos], trad_21), "SW2 3L LMR x 5d close-location-value")
    _emit("b1_sub_3l_x_20cm_mid", rk_sub_lmr3 * (0.4 + 0.6 * is_20_21) * (0.3 + 0.7 * cap_lt150), "SUB 3L LMR x 20cm x <150yi")
    _emit("b1_sw2_golden_x_3l_pull", (0.2 + sw2_g) * rk_sw2_lmr3 * (1.0 - 0.5 * rk_r20_21), "SW2 golden x 3L LMR x non-chased r20")
    _emit("b1_heat_3l_master_comp", (0.30 * rk_sw2_lmr3 + 0.30 * rk_sub_lmr3 + 0.20 * rk_sub_ml120 + 0.20 * rk_sw2_ovb) * (0.5 + 0.5 * (1.0 - rk_r20_21)), "Master 3-layer heat + 120d mainline + overnight anti-chase")

    del sw2_lut, sub_lut, sw2_m, sw2_m21, sub1_m21, sub2_m21, reg_sub
    gc.collect()
    check_mem("W2B_P1_Domain1")
    print(f"[S2-W2B-P1 D1 DONE] {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
bank_b_sector_heat_alt.py
Builds ~93 strictly PIT continuous SW2/SW3 Sector Breadth/Rotation/Crowding features,
`pit_flash_ir_industry_heat_2021_2026.parquet` (`*_t1` ONLY!), Broker/Industry Reports (ex 头豹研究院),
IR Q&A / Xueqiu / Guba (SQLite ?mode=ro), and Concept/Mainop (forbidding future cols).
Supports `--mode slice` and `--mode full_select` with optional `--cutoff 2024-12-31`.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1, peak RSS < 1.5 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from u_common import (
    CACHE_BANK_DIR,
    DATA_DIR,
    IND_TO_SW2_ALIASES,
    MINE_DIR,
    S2_W1A_DIR,
    TOP_INST_BROKERS,
    build_sw123_pit,
    check_mem,
    compute_trad_and_amt20_T,
    cs_rel_sw2_diff,
    lag_mat,
    load_grid_context,
    map_pub_dt_to_idx,
    map_report_dt_to_idx,
    rolling_sum,
    sel_rows,
    sqlite_ro,
)


def _unique_org_cnt(ei_arr: np.ndarray, cj_arr: np.ndarray, org_arr: np.ndarray, T_len: int, N: int, w: int) -> np.ndarray:
    if len(ei_arr) == 0:
        return np.zeros((T_len, N), dtype=np.float32)
    df_u = pd.DataFrame({"cj": cj_arr, "org": org_arr, "ei": ei_arr}).drop_duplicates().sort_values(["cj", "org", "ei"])
    c_u = df_u["cj"].to_numpy(np.int32)
    o_u = df_u["org"].to_numpy(np.int32)
    e_u = df_u["ei"].to_numpy(np.int32)
    del df_u
    n_rows = len(e_u)
    same_pair = np.zeros(n_rows, dtype=bool)
    same_pair[1:] = (c_u[1:] == c_u[:-1]) & (o_u[1:] == o_u[:-1])
    next_ei = np.full(n_rows, T_len + 1000, dtype=np.int32)
    if n_rows > 1:
        next_ei[:-1] = np.where(same_pair[1:], e_u[1:], T_len + 1000)
    diff = np.zeros((T_len + 1, N), dtype=np.int16)
    np.add.at(diff, (e_u, c_u), 1)
    end_i = np.minimum(next_ei, e_u + w)
    m_end = end_i < T_len
    if m_end.any():
        np.add.at(diff, (end_i[m_end], c_u[m_end]), -1)
    out = np.cumsum(diff[:T_len], axis=0, dtype=np.int32).astype(np.float32)
    del diff
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("slice", "full_select"), default="slice")
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--out-dir", default=str(CACHE_BANK_DIR))
    ap.add_argument("--keep-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    cutoff = args.cutoff.strip() or None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_set = set(json.loads(Path(args.keep_json).read_text())) if args.keep_json else None

    ctx = load_grid_context(cutoff=cutoff)
    cutoff_eff = ctx["cutoff"]
    dates_ev, i21_ev, T_ev, N = ctx["dates_ev"], ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    out_idx = np.load(MINE_DIR / "eval_base.npz")["eval_ev_indices"] if args.mode == "slice" else None
    d_ev_i = ctx["d_ev_to_i"]

    manifest: dict[str, dict] = {}

    def _emit(name: str, mat_ev: np.ndarray, group: str, era_scope: str = "10y_full", already_sliced: bool = False) -> None:
        manifest[name] = {"group": group, "era_scope": era_scope, "source": "bank_b_sector_heat_alt"}
        if keep_set is not None and name not in keep_set:
            return
        sl = (mat_ev if (already_sliced or out_idx is None) else mat_ev[out_idx]).astype(np.float32)
        np.save(out_dir / f"{name}.npy", sl)

    fl = compute_trad_and_amt20_T(ctx)
    ht_e = fl["ht_e"]
    trad_amt20_T = fl["trad_amt20_T"]
    del fl
    gc.collect()
    ht_sl = sel_rows(ht_e, out_idx)
    trad_sl = sel_rows(trad_amt20_T, out_idx)

    _, sw2_e, sw3_e, vocab = build_sw123_pit(ctx)
    sw2_names, sw3_names = vocab["sw2"], vocab["sw3"]
    unk2, unk3 = vocab["unk2"], vocab["unk3"]
    sw2_m2id = {s: i for i, s in enumerate(sw2_names)}
    sw3_m2id = {s: i for i, s in enumerate(sw3_names)}
    K2, K3 = len(sw2_names), len(sw3_names)
    sw2_clip = np.where((sw2_e >= 0) & (sw2_e < K2), sw2_e, K2).astype(np.int16)
    sw3_clip = np.where((sw3_e >= 0) & (sw3_e < K3), sw3_e, K3).astype(np.int16)
    sw2_sl = sel_rows(sw2_e, out_idx)
    del sw3_e
    gc.collect()

    req_rows = np.arange(T_ev, dtype=np.int32) if out_idx is None else out_idx
    sw2_req = sw2_clip[req_rows]
    sw3_req = sw3_clip[req_rows]
    ht_req = ht_e[req_rows]
    del sw2_clip, sw3_clip
    gc.collect()

    # 1. SW2 & SW3 Sector Features (`s2_sw2_sw3_daily_pit_2016_2026.parquet`)
    need_sw = (keep_set is None) or any(k.startswith(("sw2_", "sw3_")) for k in keep_set)
    if need_sw:
        sw2_cols = [
            ("ew_ret_5d", "sw2_ew_ret_5d", "10y_full"), ("ew_ret_20d", "sw2_ew_ret_20d", "10y_full"), ("ew_ret_60d", "sw2_ew_ret_60d", "10y_full"),
            ("ex_top3_ew_ret_5d", "sw2_ex3_ret_5d", "10y_full"), ("ex_top3_ew_ret_20d", "sw2_ex3_ret_20d", "10y_full"), ("ex_top3_ew_ret_60d", "sw2_ex3_ret_60d", "10y_full"),
            ("ex3_minus_cap_20d", "sw2_ex3_minus_cap_20d", "10y_full"), ("ind_amt_share", "sw2_amt_share", "10y_full"), ("ind_amt_share_20d", "sw2_amt_share_20d", "10y_full"),
            ("ind_amt_surge_5v20", "sw2_amt_surge_5v20", "10y_full"), ("ind_amt_surge_20v60", "sw2_amt_surge_20v60", "10y_full"),
            ("ind_amt_share_surge_5v60", "sw2_amt_share_surge_5v60", "10y_full"), ("ind_amt_share_z60", "sw2_amt_share_z60", "10y_full"),
            ("pct_above_ma5", "sw2_pct_ma5", "10y_full"), ("pct_above_ma20", "sw2_pct_ma20", "10y_full"), ("ex_top3_pct_above_ma20", "sw2_ex3_pct_ma20", "10y_full"),
            ("pct_above_ma60", "sw2_pct_ma60", "10y_full"), ("pct_above_ma20_chg5d", "sw2_pct_ma20_chg5d", "10y_full"),
            ("zt_pct_1d", "sw2_zt_pct_1d", "10y_full"), ("new_high_20d_pct", "sw2_nh20_pct", "10y_full"), ("new_high_60d_pct", "sw2_nh60_pct", "10y_full"),
            ("ind_ret20_disp", "sw2_ret20_disp", "10y_full"), ("desoe_strength_20d", "sw2_desoe_str_20d", "10y_full"),
            ("cs_rank_ex3_ret20", "sw2_rk_ex3_ret20", "10y_full"), ("cs_rank_amt_share_5v60", "sw2_rk_amt_sh_5v60", "10y_full"), ("cs_rank_pct_ma20", "sw2_rk_pct_ma20", "10y_full"),
            ("ind_rep_cnt_20d_t1", "sw2_ind_rep_cnt_20d_t1", "2021_plus_only"), ("ind_rep_share_20d_t1", "sw2_ind_rep_sh_20d_t1", "2021_plus_only"),
            ("ind_rep_z_20v120_t1", "sw2_ind_rep_z_20v120_t1", "2021_plus_only"), ("ind_rep_share_30d_pct250_t1", "sw2_ind_rep_pct250_t1", "2021_plus_only"),
        ]
        sw3_cols = [
            ("ex_top3_ew_ret_5d", "sw3_ex3_ret_5d", "10y_full"), ("ex_top3_ew_ret_20d", "sw3_ex3_ret_20d", "10y_full"), ("ex_top3_ew_ret_60d", "sw3_ex3_ret_60d", "10y_full"),
            ("ind_amt_share", "sw3_amt_share", "10y_full"), ("ind_amt_share_20d", "sw3_amt_share_20d", "10y_full"),
            ("ind_amt_surge_5v20", "sw3_amt_surge_5v20", "10y_full"), ("ind_amt_surge_20v60", "sw3_amt_surge_20v60", "10y_full"),
            ("pct_above_ma20", "sw3_pct_ma20", "10y_full"), ("ex_top3_pct_above_ma20", "sw3_ex3_pct_ma20", "10y_full"),
            ("pct_above_ma60", "sw3_pct_ma60", "10y_full"), ("pct_above_ma20_chg5d", "sw3_pct_ma20_chg5d", "10y_full"),
            ("new_high_20d_pct", "sw3_nh20_pct", "10y_full"), ("ind_ret20_disp", "sw3_ret20_disp", "10y_full"), ("desoe_strength_20d", "sw3_desoe_str_20d", "10y_full"),
            ("cs_rank_ex3_ret20", "sw3_rk_ex3_ret20", "10y_full"), ("cs_rank_pct_ma20", "sw3_rk_pct_ma20", "10y_full"),
            ("ind_rep_cnt_20d_t1", "sw3_ind_rep_cnt_20d_t1", "2021_plus_only"), ("ind_rep_z_20v120_t1", "sw3_ind_rep_z_20v120_t1", "2021_plus_only"),
        ]
        all_pcols = sorted({c for c, _, _ in sw2_cols + sw3_cols})
        sw2_lut = {c: np.full((len(req_rows), K2 + 1), np.nan, dtype=np.float32) for c, _, _ in sw2_cols}
        sw3_lut = {c: np.full((len(req_rows), K3 + 1), np.nan, dtype=np.float32) for c, _, _ in sw3_cols}
        req_map = {int(ev_i): r_i for r_i, ev_i in enumerate(req_rows)}

        pf = pq.ParquetFile(S2_W1A_DIR / "s2_sw2_sw3_daily_pit_2016_2026.parquet")
        for b in pf.iter_batches(batch_size=120_000, columns=["trade_date", "layer", "ind_name"] + all_pcols):
            df = b.to_pandas()
            df = df[df["trade_date"] <= cutoff_eff]
            if df.empty:
                continue
            df["evi"] = df["trade_date"].map(d_ev_i).fillna(-1).astype(np.int32)
            df["ri"] = df["evi"].map(req_map).fillna(-1).astype(np.int32)
            df = df[df["ri"] >= 0]
            if df.empty:
                continue
            m2 = df["layer"] == "SW2"
            if m2.any():
                s2 = df[m2]
                ki = s2["ind_name"].map(sw2_m2id).fillna(-1).to_numpy(np.int32)
                ok = ki >= 0
                if ok.any():
                    r_o, k_o = s2["ri"].to_numpy(np.int32)[ok], ki[ok]
                    for c in sw2_lut:
                        sw2_lut[c][r_o, k_o] = s2[c].to_numpy(np.float32)[ok]
            m3 = df["layer"] == "SW3"
            if m3.any():
                s3 = df[m3]
                ki = s3["ind_name"].map(sw3_m2id).fillna(-1).to_numpy(np.int32)
                ok = ki >= 0
                if ok.any():
                    r_o, k_o = s3["ri"].to_numpy(np.int32)[ok], ki[ok]
                    for c in sw3_lut:
                        sw3_lut[c][r_o, k_o] = s3[c].to_numpy(np.float32)[ok]
            pa.default_memory_pool().release_unused()

        r_ax = np.arange(len(req_rows), dtype=np.int32)[:, None]
        pre21_req = req_rows < i21_ev
        for col, fn, scope in sw2_cols:
            arr = np.where(ht_req, sw2_lut[col][r_ax, sw2_req], np.nan).astype(np.float32)
            if scope == "2021_plus_only":
                arr[pre21_req] = np.nan
            _emit(fn, arr, "Sector_SW2", era_scope=scope, already_sliced=True)
        for col, fn, scope in sw3_cols:
            arr = np.where(ht_req, sw3_lut[col][r_ax, sw3_req], np.nan).astype(np.float32)
            if scope == "2021_plus_only":
                arr[pre21_req] = np.nan
            _emit(fn, arr, "Sector_SW3", era_scope=scope, already_sliced=True)
        del sw2_lut, sw3_lut, pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    # 2. `pit_flash_ir_industry_heat_2021_2026.parquet` (STRICTLY `*_t1` ONLY!)
    need_heat = (keep_set is None) or any(k.startswith("heat_t1_") for k in keep_set)
    if need_heat:
        t1_map = [
            ("flash_share_t1", "heat_t1_flash_share"),
            ("flash_share_5d_t1", "heat_t1_flash_share_5d"),
            ("heat_z_60d_t1", "heat_t1_heat_z_60d"),
            ("mainline_20d_z120_t1", "heat_t1_mainline_20d_z120"),
            ("surge_ratio_5d_vs_60d_t1", "heat_t1_surge_5v60"),
            ("top3_streak_days_t1", "heat_t1_top3_streak_days"),
            ("top3_streak_20d_t1", "heat_t1_top3_streak_20d"),
            ("ir_surge_z_60d_t1", "heat_t1_ir_surge_z_60d"),
            ("flash_x_ir_resonance_t1", "heat_t1_flash_x_ir_res"),
            ("inst_ind_lead_z_t1", "heat_t1_inst_ind_lead_z"),
            ("retail_lag_z_t1", "heat_t1_retail_lag_z"),
            ("inst_lead_minus_retail_lag_t1", "heat_t1_inst_minus_retail"),
            ("sw2_ew_ret_1d_t1", "heat_t1_sw2_ew_ret_1d"),
            ("sw2_ew_ret_5d_t1", "heat_t1_sw2_ew_ret_5d"),
            ("sw2_ew_ret_20d_t1", "heat_t1_sw2_ew_ret_20d"),
            ("broker_report_share_t1", "heat_t1_br_share"),
            ("broker_report_share_z_60d_t1", "heat_t1_br_share_z_60d"),
            ("broker_first_cov_share_t1", "heat_t1_br_first_cov_share"),
            ("inst_ind_lead_z_3layer_t1", "heat_t1_inst_lead_3layer"),
            ("inst_lead_minus_retail_lag_3layer_t1", "heat_t1_inst_minus_retail_3layer"),
        ]
        t1_cols = [c for c, _ in t1_map]
        h_lut = {c: np.full((len(req_rows), K2 + 1), np.nan, dtype=np.float32) for c in t1_cols}
        req_map = {int(ev_i): r_i for r_i, ev_i in enumerate(req_rows)}
        pf = pq.ParquetFile(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet")
        for b in pf.iter_batches(batch_size=80_000, columns=["trade_date", "theme_layer", "theme_id"] + t1_cols):
            df = b.to_pandas()
            df = df[(df["theme_layer"] == "SW2") & (df["trade_date"] <= cutoff_eff)]
            if df.empty:
                continue
            df["evi"] = df["trade_date"].map(d_ev_i).fillna(-1).astype(np.int32)
            df["ri"] = df["evi"].map(req_map).fillna(-1).astype(np.int32)
            ki = df["theme_id"].map(sw2_m2id).fillna(-1).to_numpy(np.int32)
            ok = (df["ri"].to_numpy(np.int32) >= 0) & (ki >= 0)
            if ok.any():
                r_o, k_o = df["ri"].to_numpy(np.int32)[ok], ki[ok]
                for c in t1_cols:
                    h_lut[c][r_o, k_o] = df[c].to_numpy(np.float32)[ok]
        r_ax = np.arange(len(req_rows), dtype=np.int32)[:, None]
        pre21_req = req_rows < i21_ev
        for col, fn in t1_map:
            arr = np.where(ht_req, h_lut[col][r_ax, sw2_req], np.nan).astype(np.float32)
            arr[pre21_req] = np.nan
            _emit(fn, arr, "Heat_T1_3Layer", era_scope="2021_plus_only", already_sliced=True)
        del h_lut, pf
        pa.default_memory_pool().release_unused()
        gc.collect()

    # 3. Broker & Industry Reports (ex 头豹研究院, strict intraday cutoff, 2021+)
    need_rep = (keep_set is None) or any(k.startswith(("raw_br_", "raw_indrep_")) for k in keep_set)
    if need_rep:
        T_21 = T_ev - i21_ev
        dates_21 = dates_ev[i21_ev:]
        br = pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "publish_datetime", "code", "org_name", "is_first_coverage"])
        br["pd_d"] = br["publish_date"].astype(str).str.slice(0, 10)
        br = br[br["pd_d"] <= cutoff_eff].copy()
        ei_all = map_report_dt_to_idx(br["pd_d"].to_numpy(), br["publish_datetime"].to_numpy(), dates_ev)
        br["ei21"] = ei_all - i21_ev
        br["cj"] = br["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        br = br[(br["ei21"] >= 0) & (br["ei21"] < T_21) & (br["cj"] >= 0)].copy()

        br_cnt_d = np.zeros((T_21, N), dtype=np.float32)
        br_fc_d = np.zeros((T_21, N), dtype=np.float32)
        br_top_d = np.zeros((T_21, N), dtype=np.float32)
        e_arr = br["ei21"].to_numpy(np.int32)
        c_arr = br["cj"].to_numpy(np.int32)
        np.add.at(br_cnt_d, (e_arr, c_arr), 1.0)
        fc_m = br["is_first_coverage"].fillna(0).to_numpy(np.float32) > 0.5
        if fc_m.any():
            np.add.at(br_fc_d, (e_arr[fc_m], c_arr[fc_m]), 1.0)
        top_m = br["org_name"].astype(str).isin(TOP_INST_BROKERS).to_numpy()
        if top_m.any():
            np.add.at(br_top_d, (e_arr[top_m], c_arr[top_m]), 1.0)
        orgs, _ = pd.factorize(br["org_name"].astype(str))
        br_org_60 = _unique_org_cnt(e_arr, c_arr, orgs.astype(np.int32), T_21, N, 60)
        del br

        br_20 = rolling_sum(br_cnt_d, 20, min_p=1)
        br_60 = rolling_sum(br_cnt_d, 60, min_p=1)
        br_120 = rolling_sum(br_cnt_d, 120, min_p=1)
        br_fc60 = rolling_sum(br_fc_d, 60, min_p=1)
        br_top60 = rolling_sum(br_top_d, 60, min_p=1)
        del br_cnt_d, br_fc_d, br_top_d

        def _pad21(mat21: np.ndarray) -> np.ndarray:
            full = np.full((T_ev, N), np.nan, dtype=np.float32)
            full[i21_ev:] = np.where(ht_e[i21_ev:], mat21, np.nan)
            return full

        _emit("raw_br_cnt_20d", _pad21(br_20), "Broker_Report", "2021_plus_only")
        br60_full = _pad21(br_60)
        _emit("raw_br_cnt_60d", br60_full, "Broker_Report", "2021_plus_only")
        _emit("raw_br_rel_sw2_60d", cs_rel_sw2_diff(sel_rows(br60_full, out_idx), sw2_sl, trad_sl, unk2, K2), "Broker_Report", "2021_plus_only", already_sliced=True)
        del br60_full
        _emit("raw_br_org_cnt_60d", _pad21(br_org_60), "Broker_Report", "2021_plus_only")
        _emit("raw_br_first_cov_60d", _pad21(br_fc60), "Broker_Report", "2021_plus_only")
        _emit("raw_br_top_inst_60d", _pad21(br_top60), "Broker_Report", "2021_plus_only")
        with np.errstate(divide="ignore", invalid="ignore"):
            surge_br = (br_20 / 20.0 + 0.01) / (br_120 / 120.0 + 0.01)
        _emit("raw_br_surge_20v120", _pad21(surge_br), "Broker_Report", "2021_plus_only")
        del br_20, br_60, br_120, br_fc60, br_top60, br_org_60, surge_br

        # Industry reports (STRICTLY EXCLUDE 头豹研究院!)
        ir = pd.read_parquet(DATA_DIR / "a_industry_reports_5y_pit.parquet", columns=["publish_date", "publish_datetime", "org_name", "industry_name"])
        ir["pd_d"] = ir["publish_date"].astype(str).str.slice(0, 10)
        ir = ir[(ir["pd_d"] <= cutoff_eff) & (~ir["org_name"].astype(str).str.contains("头豹", na=False))].copy()
        ei_ir = map_report_dt_to_idx(ir["pd_d"].to_numpy(), ir["publish_datetime"].to_numpy(), dates_ev) - i21_ev
        ir["ei21"] = ei_ir
        ir = ir[(ir["ei21"] >= 0) & (ir["ei21"] < T_21)].copy()

        sw2_ir_cnt = np.zeros((T_21, K2 + 1), dtype=np.float32)
        tot_ir_d = np.zeros(T_21, dtype=np.float32)
        for r in ir.itertuples(index=False):
            ei = int(r.ei21)
            tot_ir_d[ei] += 1.0
            inm = str(r.industry_name or "").strip()
            targets = [inm] if inm in sw2_m2id else IND_TO_SW2_ALIASES.get(inm, [])
            for t_nm in targets:
                ki = sw2_m2id.get(t_nm)
                if ki is not None:
                    sw2_ir_cnt[ei, ki] += 1.0 / max(1, len(targets))
        del ir

        ir_20 = pd.DataFrame(sw2_ir_cnt).rolling(20, min_periods=1).sum().to_numpy(np.float32)
        ir_120 = pd.DataFrame(sw2_ir_cnt).rolling(120, min_periods=1).sum().to_numpy(np.float32)
        tot_20 = pd.Series(tot_ir_d).rolling(20, min_periods=1).sum().to_numpy(np.float32)[:, None]
        ir_sh20 = ir_20 / np.maximum(tot_20, 1.0)
        ir_surge = (ir_20 / 20.0 + 0.01) / (ir_120 / 120.0 + 0.01)

        ge21_req = req_rows >= i21_ev
        idx21 = np.clip(req_rows - i21_ev, 0, T_21 - 1)
        r_ax21 = idx21[:, None]
        for mat_k, fn in ((ir_20, "raw_indrep_sw2_cnt_20d"), (ir_sh20, "raw_indrep_sw2_share_20d"), (ir_surge, "raw_indrep_sw2_surge_20v120")):
            arr = np.where(ht_req & ge21_req[:, None] & (sw2_req < K2), mat_k[r_ax21, sw2_req], np.nan).astype(np.float32)
            _emit(fn, arr, "Broker_Report", "2021_plus_only", already_sliced=True)
        del sw2_ir_cnt, ir_20, ir_120, tot_20, ir_sh20, ir_surge
        gc.collect()

    # 4. IR Q&A + Xueqiu + Guba (SQLite ?mode=ro, strictly <= 15:00, 2021+)
    need_soc = (keep_set is None) or any(k.startswith(("raw_ir_qa_", "raw_xq_", "raw_gb_")) for k in keep_set)
    if need_soc:
        T_21 = T_ev - i21_ev
        pad_s0 = max(0, i21_ev - 150)
        off21 = i21_ev - pad_s0
        T_pad = T_ev - pad_s0
        d_min = str(dates_ev[pad_s0])

        def _pad21(mat21: np.ndarray) -> np.ndarray:
            full = np.full((T_ev, N), np.nan, dtype=np.float32)
            full[i21_ev:] = np.where(ht_e[i21_ev:], mat21, np.nan)
            return full

        # IR Q&A
        ir_cnt = np.zeros((T_pad, N), dtype=np.float32)
        conn_ir = sqlite_ro(DATA_DIR / "cninfo_ir_qa_5y_pit.db")
        cur = conn_ir.execute(
            "SELECT sec_code, pub_datetime_cst FROM ir_qa "
            "WHERE substr(pub_datetime_cst,1,10) >= ? AND substr(pub_datetime_cst,1,10) <= ? AND fetch_status='DONE'",
            (d_min, cutoff_eff),
        )
        rows = cur.fetchmany(10000)
        while rows:
            eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in rows], dtype=object), dates_ev, "15:00:00") - pad_s0
            c_arr = np.array([c6_j.get(str(r[0] or "").strip().zfill(6), -1) for r in rows], dtype=np.int32)
            ok = (eod >= 0) & (eod < T_pad) & (c_arr >= 0)
            if ok.any():
                np.add.at(ir_cnt, (eod[ok], c_arr[ok]), 1.0)
            rows = cur.fetchmany(10000)
        conn_ir.close()
        ir30 = rolling_sum(ir_cnt, 30, min_p=1)[off21:]
        ir60 = rolling_sum(ir_cnt, 60, min_p=1)[off21:]
        ir120 = rolling_sum(ir_cnt, 120, min_p=1)[off21:]
        _emit("raw_ir_qa_cnt_30d", _pad21(ir30), "IR_Social", "2021_plus_only")
        _emit("raw_ir_qa_cnt_60d", _pad21(ir60), "IR_Social", "2021_plus_only")
        _emit("raw_ir_qa_surge_30v120", _pad21((ir30 / 30.0 + 0.02) / (ir120 / 120.0 + 0.02)), "IR_Social", "2021_plus_only")
        del ir_cnt, ir30, ir60, ir120
        gc.collect()

        # Xueqiu & Guba
        xq_cnt = np.zeros((T_pad, N), dtype=np.float32)
        gb_cnt = np.zeros((T_pad, N), dtype=np.float32)
        gb_read = np.zeros((T_pad, N), dtype=np.float32)
        conn_sg = sqlite_ro(DATA_DIR / "xueqiu_guba_5y_pit.db")
        cur_x = conn_sg.execute(
            "SELECT symbol, created_time_str FROM xueqiu_posts "
            "WHERE substr(created_time_str,1,10) >= ? AND substr(created_time_str,1,10) <= ?",
            (d_min, cutoff_eff),
        )
        xb = cur_x.fetchmany(15000)
        while xb:
            eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in xb], dtype=object), dates_ev, "15:00:00") - pad_s0
            c_arr = np.array([c6_j.get(str(r[0] or "").strip().zfill(6), -1) for r in xb], dtype=np.int32)
            ok = (eod >= 0) & (eod < T_pad) & (c_arr >= 0)
            if ok.any():
                np.add.at(xq_cnt, (eod[ok], c_arr[ok]), 1.0)
            xb = cur_x.fetchmany(15000)

        cur_g = conn_sg.execute(
            "SELECT sec_code, pub_time, read_cnt FROM guba_posts "
            "WHERE substr(pub_time,1,10) >= ? AND substr(pub_time,1,10) <= ?",
            (d_min, cutoff_eff),
        )
        gb = cur_g.fetchmany(40000)
        while gb:
            eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in gb], dtype=object), dates_ev, "15:00:00") - pad_s0
            c_arr = np.array([c6_j.get(str(r[0] or "").strip().zfill(6), -1) for r in gb], dtype=np.int32)
            rd_arr = np.array([max(0.0, float(r[2] or 0.0)) for r in gb], dtype=np.float32)
            ok = (eod >= 0) & (eod < T_pad) & (c_arr >= 0)
            if ok.any():
                np.add.at(gb_cnt, (eod[ok], c_arr[ok]), 1.0)
                np.add.at(gb_read, (eod[ok], c_arr[ok]), rd_arr[ok])
            gb = cur_g.fetchmany(40000)
        conn_sg.close()

        xq20 = rolling_sum(xq_cnt, 20, min_p=1)[off21:]
        xq60 = rolling_sum(xq_cnt, 60, min_p=1)[off21:]
        xq120 = rolling_sum(xq_cnt, 120, min_p=1)[off21:]
        _emit("raw_xq_cnt_20d", _pad21(xq20), "IR_Social", "2021_plus_only")
        _emit("raw_xq_cnt_60d", _pad21(xq60), "IR_Social", "2021_plus_only")
        _emit("raw_xq_surge_20v120", _pad21((xq20 / 20.0 + 0.02) / (xq120 / 120.0 + 0.02)), "IR_Social", "2021_plus_only")
        del xq_cnt, xq20, xq60, xq120

        gb20 = rolling_sum(gb_cnt, 20, min_p=1)[off21:]
        gb60 = rolling_sum(gb_cnt, 60, min_p=1)[off21:]
        rd20 = rolling_sum(gb_read, 20, min_p=1)[off21:]
        _emit("raw_gb_cnt_20d", _pad21(gb20), "IR_Social", "2021_plus_only")
        _emit("raw_gb_cnt_60d", _pad21(gb60), "IR_Social", "2021_plus_only")
        _emit("raw_gb_read_per_post_20d", _pad21(np.where(gb20 > 0, rd20 / np.maximum(gb20, 1.0), np.nan)), "IR_Social", "2021_plus_only")
        del gb_cnt, gb_read, gb20, gb60, rd20
        gc.collect()

    # 5. Concept & Mainop (`a_concept_business_pit.parquet`, FORBID future cols!)
    need_cb = (keep_set is None) or any(k.startswith(("raw_kpl_", "raw_mainop_", "raw_ir_concept_")) for k in keep_set)
    if need_cb:
        # Strictly DO NOT read `last_seen_date`, `total_appear_days`, `is_emerging_year_add`!
        cb = pd.read_parquet(
            DATA_DIR / "a_concept_business_pit.parquet",
            columns=["record_type", "pit_avail_date", "first_seen_date", "code", "revenue_pct", "gross_margin"],
        )
        cb["pa_d"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
        cb = cb[cb["pa_d"] <= cutoff_eff].copy()
        cb["cj"] = cb["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        cb = cb[cb["cj"] >= 0].copy()
        cb["ei"] = np.searchsorted(dates_ev, cb["pa_d"].to_numpy("<U10"), side="right").astype(np.int32)
        cb = cb[cb["ei"] < T_ev].copy()

        # KPL concept cumulative & 60d new add
        kpl = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"]
        kpl_d = np.zeros((T_ev, N), dtype=np.float32)
        if not kpl.empty:
            np.add.at(kpl_d, (kpl["ei"].to_numpy(np.int32), kpl["cj"].to_numpy(np.int32)), 1.0)
        kpl_cum = np.cumsum(kpl_d, axis=0)
        kpl_60 = rolling_sum(kpl_d, 60, min_p=1)
        kpl_cum[:i21_ev] = np.nan
        kpl_60[:i21_ev] = np.nan
        _emit("raw_kpl_cum_cnt", np.where(ht_e, kpl_cum, np.nan), "Concept_Mainop", "2021_plus_only")
        _emit("raw_kpl_add_60d", np.where(ht_e, kpl_60, np.nan), "Concept_Mainop", "2021_plus_only")
        del kpl, kpl_d, kpl_cum, kpl_60

        # IR concept mentions 60d
        irc = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"]
        irc_d = np.zeros((T_ev, N), dtype=np.float32)
        if not irc.empty:
            np.add.at(irc_d, (irc["ei"].to_numpy(np.int32), irc["cj"].to_numpy(np.int32)), 1.0)
        irc_60 = rolling_sum(irc_d, 60, min_p=1)
        irc_60[:i21_ev] = np.nan
        _emit("raw_ir_concept_cnt_60d", np.where(ht_e, irc_60, np.nan), "Concept_Mainop", "2021_plus_only")
        del irc, irc_d, irc_60

        # MAINOP product top1 rev pct, top1 gm, HHI
        mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
        mp["rp"] = mp["revenue_pct"].fillna(0.0).clip(0.0, 1.0)
        mp["gm"] = mp["gross_margin"].clip(-0.5, 0.99)
        mp = mp.sort_values(["cj", "ei", "rp"], ascending=[True, True, False])
        grp = mp.groupby(["cj", "ei"], sort=False)
        top1_rp = grp["rp"].first().to_numpy(np.float32)
        top1_gm = grp["gm"].first().to_numpy(np.float32)
        hhi = grp["rp"].apply(lambda s: float(np.sum(s.to_numpy(np.float64) ** 2))).to_numpy(np.float32)
        keys = grp.size().index.to_frame(index=False)
        c_arr = keys["cj"].to_numpy(np.int32)
        e_arr = keys["ei"].to_numpy(np.int32)

        m_rp = np.full((T_ev, N), np.nan, dtype=np.float32)
        m_gm = np.full((T_ev, N), np.nan, dtype=np.float32)
        m_hh = np.full((T_ev, N), np.nan, dtype=np.float32)
        brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
        for s, e in zip(np.concatenate(([0], brk)), np.concatenate((brk, [len(c_arr)]))):
            j = int(c_arr[s])
            for k in range(s, e):
                lo = int(e_arr[k])
                hi = min(int(e_arr[k + 1]) if k + 1 < e else T_ev, lo + 260)
                m_rp[lo:hi, j] = top1_rp[k]
                m_gm[lo:hi, j] = top1_gm[k]
                m_hh[lo:hi, j] = hhi[k]
        for mat_x, fn in ((m_rp, "raw_mainop_top1_rev_pct"), (m_gm, "raw_mainop_top1_gm"), (m_hh, "raw_mainop_hhi")):
            mat_x[:i21_ev] = np.nan
            _emit(fn, np.where(ht_e, mat_x, np.nan), "Concept_Mainop", "2021_plus_only")
        del cb, mp, grp, keys, m_rp, m_gm, m_hh
        gc.collect()

    (out_dir / "_manifest_bank_b.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    check_mem("bank_b_sector_heat_alt")
    print(f"[Bank B DONE] {len(manifest)} features in {time.time()-t0:.1f}s (mode={args.mode}, cutoff={cutoff or 'full'})", flush=True)


if __name__ == "__main__":
    main()

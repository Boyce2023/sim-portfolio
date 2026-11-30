#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w2c_factors_part2.py
Strictly PIT, low-RSS (<1.5 GB) factor engine for W2C Domains 4 & 5 (69 factors, 2021-2026 ONLY):
  - Domain 4 (39 factors, D4_ConceptFirstAdd_IndustryReport)
  - Domain 5 (30 factors, D5_PolicyBottom_Broker_Concept_Resonance)
Zero sell-side target price / rating usage (D8). Zero akshare, zero yfinance, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2c_common import (
    DATA_DIR,
    IND_TO_SW2_ALIASES,
    TMP_SLICE_DIR,
    TOP_INST_BROKERS,
    W1B_DIR,
    W1_DIR,
    W2C_DIR,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_pit_unprofitable_star,
    load_raw_slice,
    map_report_dt_to_idx,
    rolling_max,
    rolling_median,
    rolling_sum,
    stream_pit_parquet,
)

KPL_EXCLUDE_RE = re.compile(
    r"昨日|连板|涨停|跌停|新股|次新|ST板块|首板|反包|公告|回购|预增|高送转|分红|除权|复牌|退市|B股|沪股通|深股通|融资融券|微盘|其他"
)


def _build_kpl_and_concept_21(
    ctx: dict,
    ret_1d_ev: np.ndarray | None,
    lite_for_d5: bool = False,
) -> dict[str, np.ndarray]:
    """
    Build strictly PIT concept inclusion, plate momentum, and MAINOP product features,
    returning compact `(T_21, N)` float32 arrays (`i21_ev:`).
    """
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    i21_ev = ctx["i21_ev"]
    T_21 = T_ev - i21_ev
    c6_j = ctx["c6_to_j"]

    cb = pd.read_parquet(
        DATA_DIR / "a_concept_business_pit.parquet",
        columns=[
            "record_type", "pit_avail_date", "report_date", "code", "item_name",
            "revenue_pct", "gross_margin", "revenue_amt",
        ],
    )
    cb["pdate"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
    cb = cb[cb["pdate"] <= cutoff].copy()
    cb["cj"] = cb["code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    cb = cb[cb["cj"] >= 0].copy()

    # 1) KPL Historical Concept First-Add (strictly causal <= cutoff)
    kpl_df = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].copy()
    kpl_df["pname"] = kpl_df["item_name"].astype(str).str.strip()
    kpl_df = kpl_df[(kpl_df["pname"].str.len() >= 2) & (~kpl_df["pname"].str.contains(KPL_EXCLUDE_RE, regex=True))].copy()
    plate_birth = kpl_df.groupby("pname")["pdate"].min().to_dict()
    causal_plates = set(plate_birth.keys())

    plate_list = sorted(causal_plates)
    p_to_id = {p: i for i, p in enumerate(plate_list)}
    K_p = len(plate_list)

    pl_hot_top30 = None
    pl_ret20 = None
    if not lite_for_d5:
        by_date: dict[str, list[dict]] = {}
        for fp in (
            DATA_DIR / "kpl_plates_2016_2021.jsonl",
            DATA_DIR / "kpl_plates_2018_2026_merged.jsonl",
            DATA_DIR / "kpl_plates_5y_2021_2026_complete.jsonl",
        ):
            if not fp.exists():
                continue
            with open(fp, encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    dt = str(obj.get("date", ""))[:10]
                    if dt and dt <= cutoff and dt not in by_date:
                        by_date[dt] = obj.get("plates") or []

        plate_ment_day = np.zeros((T_ev, K_p), dtype=np.float32)
        plate_ret_day = np.full((T_ev, K_p), np.nan, dtype=np.float32)

        kpl_dates = sorted(by_date.keys())
        kpl_eis = np.searchsorted(dates_ev, np.array(kpl_dates, dtype="<U10"), side="right")
        for dt_s, ei in zip(kpl_dates, kpl_eis):
            ei_i = int(ei)
            if ei_i >= T_ev:
                continue
            for pl in by_date[dt_s]:
                pid = p_to_id.get(str(pl.get("plate") or "").strip())
                if pid is None:
                    continue
                plate_ment_day[ei_i, pid] = 1.0
                mems = [c6_j.get(str(stk[0]).strip().zfill(6), -1) for stk in (pl.get("stocks") or []) if stk]
                mems = [c for c in mems if c >= 0]
                if mems and ei_i >= 1 and ret_1d_ev is not None:
                    r_vals = ret_1d_ev[ei_i - 1, mems]
                    fin = np.isfinite(r_vals)
                    if fin.any():
                        plate_ret_day[ei_i, pid] = np.float32(np.mean(r_vals[fin]))
        del by_date

        pl_ment20 = rolling_sum(plate_ment_day, 20, min_p=1)
        pl_ret20 = rolling_sum(np.nan_to_num(plate_ret_day, nan=0.0), 20, min_p=1)
        pl_score = np.where(pl_ment20 >= 1.0, pl_ret20 + 0.015 * pl_ment20, np.nan).astype(np.float32)
        pl_hot_top30 = np.zeros((T_ev, K_p), dtype=bool)
        for t in range(T_ev):
            row = pl_score[t]
            fin = np.isfinite(row)
            if fin.sum() >= 5:
                thr = np.nanpercentile(row[fin], 70.0)
                pl_hot_top30[t] = fin & (row >= thr)
        del plate_ment_day, plate_ret_day, pl_ment20, pl_score
    else:
        by_date = {}
        for fp in (
            DATA_DIR / "kpl_plates_2016_2021.jsonl",
            DATA_DIR / "kpl_plates_2018_2026_merged.jsonl",
            DATA_DIR / "kpl_plates_5y_2021_2026_complete.jsonl",
        ):
            if not fp.exists():
                continue
            with open(fp, encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    dt = str(obj.get("date", ""))[:10]
                    if dt and dt <= cutoff and dt not in by_date:
                        by_date[dt] = obj.get("plates") or []
        plate_ment_day = np.zeros((T_ev, K_p), dtype=np.float32)
        plate_ret_day = np.full((T_ev, K_p), np.nan, dtype=np.float32)
        kpl_dates = sorted(by_date.keys())
        kpl_eis = np.searchsorted(dates_ev, np.array(kpl_dates, dtype="<U10"), side="right")
        for dt_s, ei in zip(kpl_dates, kpl_eis):
            ei_i = int(ei)
            if ei_i >= T_ev:
                continue
            for pl in by_date[dt_s]:
                pid = p_to_id.get(str(pl.get("plate") or "").strip())
                if pid is None:
                    continue
                plate_ment_day[ei_i, pid] = 1.0
                mems = [c6_j.get(str(stk[0]).strip().zfill(6), -1) for stk in (pl.get("stocks") or []) if stk]
                mems = [c for c in mems if c >= 0]
                if mems and ei_i >= 1 and ret_1d_ev is not None:
                    r_vals = ret_1d_ev[ei_i - 1, mems]
                    fin = np.isfinite(r_vals)
                    if fin.any():
                        plate_ret_day[ei_i, pid] = np.float32(np.mean(r_vals[fin]))
        del by_date
        pl_ment20 = rolling_sum(plate_ment_day, 20, min_p=1)
        pl_ret20_tmp = rolling_sum(np.nan_to_num(plate_ret_day, nan=0.0), 20, min_p=1)
        pl_score = np.where(pl_ment20 >= 1.0, pl_ret20_tmp + 0.015 * pl_ment20, np.nan).astype(np.float32)
        pl_hot_top30 = np.zeros((T_ev, K_p), dtype=bool)
        for t in range(T_ev):
            row = pl_score[t]
            fin = np.isfinite(row)
            if fin.sum() >= 5:
                thr = np.nanpercentile(row[fin], 70.0)
                pl_hot_top30[t] = fin & (row >= thr)
        del plate_ment_day, plate_ret_day, pl_ment20, pl_ret20_tmp, pl_score

    kpl_df["ei"] = np.searchsorted(dates_ev, kpl_df["pdate"].to_numpy("<U10"), side="right").astype(np.int32)
    kpl_df["pid"] = kpl_df["pname"].map(p_to_id).fillna(-1).astype(np.int32)
    kpl_df["birth_ei"] = np.searchsorted(dates_ev, np.array([plate_birth[p] for p in kpl_df["pname"]], dtype="<U10"), side="right").astype(np.int32)

    k_ei = kpl_df["ei"].to_numpy(np.int32)
    k_cj = kpl_df["cj"].to_numpy(np.int32)
    k_pid = kpl_df["pid"].to_numpy(np.int32)
    k_bei = kpl_df["birth_ei"].to_numpy(np.int32)
    ok_k = (k_ei < T_ev) & (k_pid >= 0)
    e_ok, c_ok, p_ok, b_ok = k_ei[ok_k], k_cj[ok_k], k_pid[ok_k], k_bei[ok_k]
    del kpl_df

    tmp_cnt = np.zeros((T_ev, N), dtype=np.int16)
    if len(e_ok):
        np.add.at(tmp_cnt, (e_ok, c_ok), 1)
    cum_concepts_21 = np.cumsum(tmp_cnt, axis=0, dtype=np.int16)[i21_ev:].astype(np.float32)
    del tmp_cnt

    pad_lo = max(0, i21_ev - 65)
    T_pad = T_ev - pad_lo
    off_21 = i21_ev - pad_lo

    def _roll_21_from_events(ev_e: np.ndarray, ev_c: np.ndarray, wins: tuple[int, ...]) -> dict[int, np.ndarray]:
        m = np.zeros((T_pad, N), dtype=np.float32)
        ok_p = (ev_e >= pad_lo) & (ev_e < T_ev)
        if ok_p.any():
            np.add.at(m, (ev_e[ok_p] - pad_lo, ev_c[ok_p]), 1.0)
        res = {w: rolling_sum(m, w, min_p=1)[off_21:].copy() for w in wins}
        del m
        return res

    r_kpl = _roll_21_from_events(e_ok, c_ok, (60,) if lite_for_d5 else (5, 15, 30, 60))
    is_hot_ev = pl_hot_top30[e_ok, p_ok] if len(e_ok) else np.array([], dtype=bool)
    r_hot = _roll_21_from_events(e_ok[is_hot_ev], c_ok[is_hot_ev], (60,) if lite_for_d5 else (15, 30, 60))
    del pl_hot_top30

    if not lite_for_d5:
        age = e_ok - b_ok
        r_em30 = _roll_21_from_events(e_ok[(age >= 0) & (age <= 120)], c_ok[(age >= 0) & (age <= 120)], (30,))[30]
        r_em60 = _roll_21_from_events(e_ok[(age >= 0) & (age <= 180)], c_ok[(age >= 0) & (age <= 180)], (60,))[60]
        active_plate_ret20_21 = np.full((T_21, N), np.nan, dtype=np.float32)
        if len(e_ok):
            df_m = pd.DataFrame({"cj": c_ok, "ei": e_ok, "pid": p_ok}).sort_values(["cj", "ei"])
            c_m, e_m, p_m = df_m["cj"].to_numpy(np.int32), df_m["ei"].to_numpy(np.int32), df_m["pid"].to_numpy(np.int32)
            brk = np.flatnonzero(c_m[1:] != c_m[:-1]) + 1
            starts, ends = np.concatenate(([0], brk)), np.concatenate((brk, [len(c_m)]))
            for s, e in zip(starts, ends):
                j = int(c_m[s])
                eis_j, pids_j = e_m[s:e], p_m[s:e]
                for k in range(len(eis_j)):
                    t_lo = max(int(eis_j[k]), i21_ev)
                    t_hi = int(eis_j[k + 1]) if k + 1 < len(eis_j) else T_ev
                    if t_hi > t_lo:
                        sub_r = pl_ret20[t_lo:t_hi, pids_j[: k + 1]]
                        active_plate_ret20_21[t_lo - i21_ev : t_hi - i21_ev, j] = np.nanmax(sub_r, axis=1)
            del df_m
        del pl_ret20
        # Require KPL concept plate to already exist causally (pdate >= plate_birth) so future KPL themes never back-tag historical IR reports
        ir_df = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"].copy()
        ir_df["pbirth"] = ir_df["item_name"].map(plate_birth)
        ir_df = ir_df[ir_df["pbirth"].notna() & (ir_df["pdate"] >= ir_df["pbirth"])].copy()
        ir_ei = np.searchsorted(dates_ev, ir_df["pdate"].to_numpy("<U10"), side="right").astype(np.int32)
        ir_cj = ir_df["cj"].to_numpy(np.int32)
        r_ir = _roll_21_from_events(ir_ei, ir_cj, (30, 60))
        del ir_df, ir_ei, ir_cj
    else:
        r_em30 = r_em60 = active_plate_ret20_21 = r_ir = None

    # 3) MAINOP Product Business Quality (`MAINOP_PRODUCT_PIT`)
    mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
    del cb
    mp["ei"] = np.searchsorted(dates_ev, mp["pdate"].to_numpy("<U10"), side="right").astype(np.int32)
    mp = mp[mp["ei"] < T_ev].copy()
    mp["item_s"] = mp["item_name"].astype(str).str.strip()
    mp = mp[~mp["item_s"].isin(["其他", "其他业务", "补充", "其它", ""])].copy()
    mp["rev_pct"] = pd.to_numeric(mp["revenue_pct"], errors="coerce")
    mp["gm"] = pd.to_numeric(mp["gross_margin"], errors="coerce")
    mp["rev_amt"] = pd.to_numeric(mp["revenue_amt"], errors="coerce")
    mp = mp.sort_values(["cj", "ei", "report_date", "item_s"]).reset_index(drop=True)

    if not lite_for_d5:
        first_prod = mp.groupby(["cj", "item_s"], as_index=False)["pdate"].min().rename(columns={"pdate": "first_pdate"})
        mp = mp.merge(first_prod, on=["cj", "item_s"], how="left")
        stock_first_pdate = mp.groupby("cj")["pdate"].transform("min")
        mp["is_new_prod"] = (mp["pdate"] == mp["first_pdate"]) & (mp["pdate"] > stock_first_pdate)
        del first_prod, stock_first_pdate
    else:
        mp["is_new_prod"] = False
    mp["w_gm_num"] = np.where(np.isfinite(mp["rev_amt"]) & (mp["rev_amt"] > 0) & np.isfinite(mp["gm"]), mp["rev_amt"] * mp["gm"], np.nan)
    mp["w_gm_den"] = np.where(np.isfinite(mp["w_gm_num"]), mp["rev_amt"], 0.0)
    agg = mp.groupby(["cj", "ei", "report_date"], as_index=False).agg(
        top1_rev_pct=("rev_pct", "max"), w_num=("w_gm_num", "sum"), w_den=("w_gm_den", "sum"),
        gm_mean=("gm", "mean"), has_new=("is_new_prod", "max"),
    )
    agg["wtd_gm"] = np.where(agg["w_den"] > 0, agg["w_num"] / np.maximum(agg["w_den"], 1.0), agg["gm_mean"])
    agg = agg.sort_values(["cj", "ei", "report_date"]).drop_duplicates(["cj", "ei"], keep="last").reset_index(drop=True)

    p_lo2 = max(0, i21_ev - 270)
    T_p2 = T_ev - p_lo2
    off_p2 = i21_ev - p_lo2
    m_top1 = np.full((T_p2, N), np.nan, dtype=np.float32)
    m_gm = np.full((T_p2, N), np.nan, dtype=np.float32)
    m_nw = np.zeros((T_p2, N), dtype=np.float32) if not lite_for_d5 else None

    pre_agg = agg[agg["ei"] < p_lo2].sort_values(["cj", "ei"]).drop_duplicates(["cj"], keep="last")
    if len(pre_agg):
        m_top1[0, pre_agg["cj"].to_numpy(np.int32)] = pre_agg["top1_rev_pct"].to_numpy(np.float32)
        m_gm[0, pre_agg["cj"].to_numpy(np.int32)] = pre_agg["wtd_gm"].to_numpy(np.float32)
    in_agg = agg[agg["ei"] >= p_lo2]
    if len(in_agg):
        a_ei = in_agg["ei"].to_numpy(np.int32) - p_lo2
        a_cj = in_agg["cj"].to_numpy(np.int32)
        m_top1[a_ei, a_cj] = in_agg["top1_rev_pct"].to_numpy(np.float32)
        m_gm[a_ei, a_cj] = in_agg["wtd_gm"].to_numpy(np.float32)
        if m_nw is not None:
            a_nw = in_agg["has_new"].to_numpy(bool)
            if a_nw.any():
                m_nw[a_ei[a_nw], a_cj[a_nw]] = 1.0

    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        m_top1[:, c0:c1] = pd.DataFrame(m_top1[:, c0:c1]).ffill(limit=260).to_numpy(np.float32)
        m_gm[:, c0:c1] = pd.DataFrame(m_gm[:, c0:c1]).ffill(limit=260).to_numpy(np.float32)
    mp_top1_21 = m_top1[off_p2:].copy()
    mp_gm_21 = m_gm[off_p2:].copy()
    mp_gm_yoy_21 = (m_gm[off_p2:] - lag_mat(m_gm, 250)[off_p2:]).astype(np.float32) if not lite_for_d5 else None
    mp_new120_21 = (rolling_sum(m_nw, 120, min_p=1)[off_p2:] > 0).astype(np.float32) if m_nw is not None else None
    del mp, agg, pre_agg, in_agg, m_top1, m_gm, m_nw
    gc.collect()

    out_d = {
        "k_new60": r_kpl[60], "k_hot60": r_hot[60],
        "cum_concepts": cum_concepts_21,
        "mp_top1": mp_top1_21, "mp_gm": mp_gm_21,
    }
    if not lite_for_d5:
        out_d.update({
            "k_new5": r_kpl[5], "k_new15": r_kpl[15], "k_new30": r_kpl[30],
            "k_hot15": r_hot[15], "k_hot30": r_hot[30],
            "k_em30": r_em30, "k_em60": r_em60,
            "ir_new30": r_ir[30], "ir_new60": r_ir[60],
            "active_plate_ret20": active_plate_ret20_21,
            "mp_gm_yoy": mp_gm_yoy_21, "mp_new120": mp_new120_21,
        })
    return out_d


def _build_industry_report_21(ctx: dict, sw2_21: np.ndarray, vocab: dict) -> dict[str, np.ndarray]:
    """Load `a_industry_reports_5y_pit.parquet`, map strictly PIT -> SW2, broadcast onto `(T_21, N)`."""
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    T_ev, i21_ev = ctx["T_ev"], ctx["i21_ev"]
    T_21 = T_ev - i21_ev

    sw2_names = vocab["sw2"]
    sw2_to_id = {nm: idx for idx, nm in enumerate(sw2_names)}
    K_sw2 = len(sw2_names) + 1

    ind = pd.read_parquet(
        DATA_DIR / "a_industry_reports_5y_pit.parquet",
        columns=["publish_date", "publish_datetime", "org_name", "is_first_coverage", "industry_name"],
    )
    ind["pdate"] = ind["publish_date"].astype(str).str.slice(0, 10)
    ind = ind[(ind["pdate"] <= cutoff) & (ind["org_name"].fillna("").astype(str).str.strip() != "头豹研究院")].copy()
    ei_a = map_report_dt_to_idx(ind["pdate"].to_numpy(object), ind["publish_datetime"].to_numpy(object), dates_ev)
    ind["ei21"] = ei_a - i21_ev
    ind = ind[(ind["ei21"] >= 0) & (ind["ei21"] < T_21)].reset_index(drop=True)

    ind_cnt = np.zeros((T_21, K_sw2), dtype=np.float32)
    ind_fc = np.zeros((T_21, K_sw2), dtype=np.float32)
    ind_top = np.zeros((T_21, K_sw2), dtype=np.float32)

    eis = ind["ei21"].to_numpy(np.int32)
    inames = ind["industry_name"].fillna("").astype(str).str.strip().tolist()
    fcs = ind["is_first_coverage"].fillna(False).to_numpy(bool)
    tops = np.array([str(x or "").strip() in TOP_INST_BROKERS for x in ind["org_name"]], dtype=bool)

    for i, nm in enumerate(inames):
        ei = int(eis[i])
        if nm in sw2_to_id:
            targets = [(sw2_to_id[nm], 1.0)]
        elif nm in IND_TO_SW2_ALIASES:
            als = [sw2_to_id[a] for a in IND_TO_SW2_ALIASES[nm] if a in sw2_to_id]
            if not als:
                continue
            w = 1.0 / float(len(als))
            targets = [(k, w) for k in als]
        else:
            continue
        for k, w in targets:
            ind_cnt[ei, k] += w
            if fcs[i]:
                ind_fc[ei, k] += w
            if tops[i]:
                ind_top[ei, k] += w
    del ind

    tot_day = np.sum(ind_cnt[:, : len(sw2_names)], axis=1, keepdims=True)
    def _sw2_sh(mat: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
        rs = pd.DataFrame(mat[:, : len(sw2_names)]).rolling(w, min_periods=1).sum().to_numpy(np.float32)
        tot = pd.DataFrame(tot_day).rolling(w, min_periods=1).sum().to_numpy(np.float32)
        sh = np.where(tot >= 5.0, rs / np.maximum(tot, 1.0), np.nan).astype(np.float32)
        sh_full = np.full((T_21, K_sw2), np.nan, dtype=np.float32)
        sh_full[:, : len(sw2_names)] = sh
        rs_full = np.full((T_21, K_sw2), np.nan, dtype=np.float32)
        rs_full[:, : len(sw2_names)] = rs
        return rs_full, sh_full

    c5, sh5 = _sw2_sh(ind_cnt, 5)
    c20, sh20 = _sw2_sh(ind_cnt, 20)
    _, sh60 = _sw2_sh(ind_cnt, 60)
    _, sh120 = _sw2_sh(ind_cnt, 120)
    _, fc_sh20 = _sw2_sh(ind_fc, 20)
    _, top_sh20 = _sw2_sh(ind_top, 20)

    sh60_p = lag_mat(sh60, 1)
    sh120_p = lag_mat(sh120, 20)
    mu60 = lag_mat(pd.DataFrame(sh5).rolling(60, min_periods=15).mean().to_numpy(np.float32), 1)
    sd60 = np.maximum(lag_mat(pd.DataFrame(sh5).rolling(60, min_periods=15).std().to_numpy(np.float32), 1), 1e-4)

    surge_5v60 = (sh5 + 1e-4) / (sh60_p + 1e-4)
    surge_20v120 = (sh20 + 1e-4) / (sh120_p + 1e-4)
    z60 = (sh5 - mu60) / sd60
    accel_20v60 = sh20 - lag_mat(sh60, 20)
    sh20_rk250 = pd.DataFrame(sh20[:, : len(sw2_names)]).rolling(250, min_periods=40).rank(pct=True).to_numpy(np.float32)
    sh20_rk_full = np.full((T_21, K_sw2), np.nan, dtype=np.float32)
    sh20_rk_full[:, : len(sw2_names)] = sh20_rk250

    sw2_idx = np.where((sw2_21 >= 0) & (sw2_21 < len(sw2_names)), sw2_21, len(sw2_names))
    rows_t = np.arange(T_21)[:, None]
    out = {
        "cnt_5d": c5[rows_t, sw2_idx],
        "cnt_20d": c20[rows_t, sw2_idx],
        "sh_5d": sh5[rows_t, sw2_idx],
        "sh_20d": sh20[rows_t, sw2_idx],
        "sh_60d": sh60[rows_t, sw2_idx],
        "sh20_rk250": sh20_rk_full[rows_t, sw2_idx],
        "surge_5v60": surge_5v60[rows_t, sw2_idx],
        "surge_20v120": surge_20v120[rows_t, sw2_idx],
        "z60": z60[rows_t, sw2_idx],
        "accel_20v60": accel_20v60[rows_t, sw2_idx],
        "fc_sh20": fc_sh20[rows_t, sw2_idx],
        "top_sh20": top_sh20[rows_t, sw2_idx],
    }
    del ind_cnt, ind_fc, ind_top, c5, c20, sh5, sh20, sh60, sh120, fc_sh20, top_sh20, sh20_rk250, sh20_rk_full
    gc.collect()
    return out


def _load_p2_base(ctx: dict, need_d4: bool = False, need_d5: bool = False) -> dict:
    """Load minimal shared PIT base arrays needed by D4 and/or D5 with low RSS (<1.2 GB)."""
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    T_21 = T_ev - i21_ev
    c6_j = ctx["c6_to_j"]

    start_ev = max(0, i21_ev - 300)
    fl = compute_trad_and_flags(ctx, start_ev=start_ev)
    s0_ev = fl["s0_ev"]
    off21 = i21_ev - s0_ev

    trad_21 = fl["trad_e"][off21:].copy()
    listed_21 = fl["listed_e"][off21:].copy()
    is_st_21 = fl["is_st_e"][off21:].copy()
    is_20_21 = fl["is_20_e"][off21:].astype(np.float32)
    ac_sub = fl["ac_ff"]
    ht_sub = fl["ht_all"]
    del fl
    gc.collect()

    ac_21 = ac_sub[off21:].copy()
    prev_c_21 = lag_mat(ac_sub, 1)[off21:].copy() if need_d5 else None
    hi60 = rolling_max(ac_sub, 60, min_p=15)[off21:]
    hi120 = rolling_max(ac_sub, 120, min_p=30)[off21:]
    dd60_21 = (ac_21 / np.maximum(hi60, 1e-6) - 1.0).astype(np.float32)
    dd120_21 = (ac_21 / np.maximum(hi120, 1e-6) - 1.0).astype(np.float32)
    del hi60, hi120, ac_21

    lag40 = lag_mat(ac_sub, 40)
    r40_tmp = np.where(lag40 > 0, ac_sub / np.maximum(lag40, 1e-6) - 1.0, np.nan).astype(np.float32)
    del lag40, ac_sub
    mr40_21 = rolling_max(lag_mat(r40_tmp, 15), 235, min_p=30)[off21:].copy()
    del r40_tmp

    amt_spk_21 = None
    if need_d5:
        amt_sub = load_raw_slice(ctx, "amount", start_ev=s0_ev)
        amt_21 = amt_sub[off21:].copy()
        amt_tr = np.where(ht_sub & (amt_sub > 0), amt_sub, np.nan).astype(np.float32)
        del amt_sub, ht_sub
        amt_med20_pre = lag_mat(rolling_median(amt_tr, 20, min_p=10), 1)[off21:]
        del amt_tr
        amt_spk_21 = (amt_21 / np.maximum(amt_med20_pre, 1e5)).astype(np.float32)
        del amt_21, amt_med20_pre
    else:
        del ht_sub

    gap_t0_21 = None
    if need_d5:
        ao_21 = load_raw_slice(ctx, "adj_open", start_ev=i21_ev)
        gap_t0_21 = (ao_21 / np.maximum(prev_c_21, 1e-6) - 1.0).astype(np.float32)
        del ao_21, prev_c_21

    _, sw2_ev, _, vocab = build_sw123_pit(ctx)
    sw2_21 = sw2_ev[i21_ev:].copy()
    p_s65 = max(0, i21_ev - 65)
    r1_sub = load_raw_slice(ctx, "ret_1d", start_ev=p_s65)
    sw2_sub = sw2_ev[p_s65:]
    K_sw = len(vocab["sw2"])
    sw2_dret = np.full((len(sw2_sub), K_sw + 1), np.nan, dtype=np.float32)
    for t_i in range(len(sw2_sub)):
        m_v = (sw2_sub[t_i] >= 0) & (sw2_sub[t_i] < K_sw) & np.isfinite(r1_sub[t_i])
        if m_v.any():
            s_i = sw2_sub[t_i, m_v].astype(np.int32)
            cnt_s = np.bincount(s_i, minlength=K_sw)
            sum_s = np.bincount(s_i, weights=r1_sub[t_i, m_v], minlength=K_sw)
            ok_k = cnt_s >= 3
            sw2_dret[t_i, :K_sw] = np.where(ok_k, sum_s / np.maximum(cnt_s, 1), np.nan)
    sw2_ret60_mat = pd.DataFrame(sw2_dret[:, :K_sw]).rolling(60, min_periods=20).sum().to_numpy(np.float32)[i21_ev - p_s65 :]
    sw2_ret60_full = np.full((T_21, K_sw + 1), np.nan, dtype=np.float32)
    sw2_ret60_full[:, :K_sw] = sw2_ret60_mat
    sw2_idx_tmp = np.where((sw2_21 >= 0) & (sw2_21 < K_sw), sw2_21, K_sw)
    sw2_ret60_21 = sw2_ret60_full[np.arange(T_21)[:, None], sw2_idx_tmp]
    del r1_sub, sw2_sub, sw2_dret, sw2_ret60_mat, sw2_ret60_full, sw2_idx_tmp, sw2_ev

    fh_21 = stream_pit_parquet(ctx, DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "code", "pit_avail_date", ["fund_cnt"], max_stale=220, out_start_ev=i21_ev)["fund_cnt"]
    roe_21 = stream_pit_parquet(ctx, DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", ["WEIGHTAVG_ROE"], max_stale=240, out_start_ev=i21_ev)["WEIGHTAVG_ROE"]

    rk_dd60 = cs_rank_pct(-dd60_21, trad_21)
    rk_dd120 = cs_rank_pct(-dd120_21, trad_21)
    rk_mr40 = cs_rank_pct(mr40_21, trad_21)
    rk_spk = cs_rank_pct(amt_spk_21, trad_21) if need_d5 else None
    rk_fund = cs_rank_pct(np.log1p(np.nan_to_num(fh_21, nan=0.0)), trad_21)
    rk_roe = cs_rank_pct(roe_21, trad_21)
    prev_ldr = (0.35 * rk_mr40 + 0.30 * rk_dd120 + 0.20 * rk_fund + 0.15 * np.nan_to_num(rk_roe, nan=0.5)).astype(np.float32)
    del fh_21, roe_21, dd120_21, mr40_21, rk_dd120
    gc.collect()

    br = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "publish_datetime", "code", "title", "org_name", "org_code", "is_first_coverage", "eps_pred_y0"],
    )
    br["pdate"] = br["publish_date"].astype(str).str.slice(0, 10)
    br = br[(br["pdate"] <= cutoff) & (br["org_name"].fillna("").astype(str).str.strip() != "头豹研究院")].copy()
    br["cj"] = br["code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    br = br[br["cj"] >= 0].copy()
    br["ei21"] = map_report_dt_to_idx(br["pdate"].to_numpy(object), br["publish_datetime"].to_numpy(object), dates_ev) - i21_ev
    br = br[(br["ei21"] >= 0) & (br["ei21"] < T_21)].reset_index(drop=True)

    ei_a = br["ei21"].to_numpy(np.int32)
    cj_a = br["cj"].to_numpy(np.int32)
    br_day = np.zeros((T_21, N), dtype=np.float32)
    np.add.at(br_day, (ei_a, cj_a), 1.0)
    c30 = rolling_sum(br_day, 30, min_p=1)
    tot_br30 = np.sum(np.where(listed_21, c30, 0.0), axis=1, keepdims=True)
    sh30 = np.where(tot_br30 >= 5.0, c30 / np.maximum(tot_br30, 1.0), np.nan).astype(np.float32)
    rk_br30 = cs_rank_pct(sh30, trad_21)
    del listed_21, c30, sh30, tot_br30

    out = {
        "trad_21": trad_21, "is_st_21": is_st_21, "is_20_21": is_20_21,
        "dd60_21": dd60_21, "rk_dd60": rk_dd60, "rk_mr40": rk_mr40, "rk_fund": rk_fund, "rk_roe": rk_roe,
        "prev_ldr": prev_ldr, "rk_br30": rk_br30, "sw2_21": sw2_21, "vocab": vocab, "sw2_ret60_21": sw2_ret60_21,
    }
    if need_d5:
        out["amt_spk_21"] = amt_spk_21
        out["rk_spk"] = rk_spk
        out["gap_t0_21"] = gap_t0_21

        fc_a = br["is_first_coverage"].fillna(False).to_numpy(bool)
        is_top_a = np.array([str(nm or "").strip() in TOP_INST_BROKERS for nm in br["org_name"]], dtype=bool)
        rx_miss = re.compile(r"(低于预期|不及预期|下调|承压|下滑|下降|亏损|减值)")
        miss_a = np.array([bool(rx_miss.search(str(s or ""))) for s in br["title"]], dtype=bool)
        fc_day = np.zeros((T_21, N), dtype=np.float32)
        top_day = np.zeros((T_21, N), dtype=np.float32)
        miss_day = np.zeros((T_21, N), dtype=np.float32)
        if fc_a.any():
            np.add.at(fc_day, (ei_a[fc_a], cj_a[fc_a]), 1.0)
        if is_top_a.any():
            np.add.at(top_day, (ei_a[is_top_a], cj_a[is_top_a]), 1.0)
        if miss_a.any():
            np.add.at(miss_day, (ei_a[miss_a], cj_a[miss_a]), 1.0)

        org_key = np.where(br["org_code"].fillna("").astype(str).str.strip() != "", br["org_code"].fillna("").astype(str).str.strip(), br["org_name"].fillna("").astype(str).str.strip())
        _, org_id_a = np.unique(org_key, return_inverse=True)
        df_uo = pd.DataFrame({"cj": cj_a, "org": org_id_a.astype(np.int32), "ei": ei_a}).drop_duplicates().sort_values(["cj", "org", "ei"])
        c_u, o_u, e_u = df_uo["cj"].to_numpy(np.int32), df_uo["org"].to_numpy(np.int32), df_uo["ei"].to_numpy(np.int32)
        same_p = np.zeros(len(e_u), dtype=bool)
        same_p[1:] = (c_u[1:] == c_u[:-1]) & (o_u[1:] == o_u[:-1])
        next_ei = np.full(len(e_u), T_21 + 1000, dtype=np.int32)
        if len(e_u) > 1:
            next_ei[:-1] = np.where(same_p[1:], e_u[1:], T_21 + 1000)
        diff60 = np.zeros((T_21 + 1, N), dtype=np.int16)
        np.add.at(diff60, (e_u, c_u), 1)
        end60 = np.minimum(next_ei, e_u + 60)
        m_e60 = end60 < T_21
        if m_e60.any():
            np.add.at(diff60, (end60[m_e60], c_u[m_e60]), -1)
        out["u60"] = np.cumsum(diff60[:T_21], axis=0, dtype=np.int32).astype(np.float32)
        del df_uo, diff60, c_u, o_u, e_u, same_p, next_ei, end60

        out["c60"] = rolling_sum(br_day, 60, min_p=1)
        c180_p60 = lag_mat(rolling_sum(br_day, 180, min_p=1), 60, fill_val=0.0)
        out["cold60"] = ((c180_p60 <= 1.0) & (out["u60"] >= 2.0)).astype(np.float32)
        out["fc60"] = rolling_sum(fc_day, 60, min_p=1)
        out["top60"] = rolling_sum(top_day, 60, min_p=1)
        out["ms60"] = rolling_sum(miss_day, 60, min_p=1)
        del br_day, fc_day, top_day, miss_day, c180_p60

        qf_21 = load_raw_slice(ctx, "qfq_factor", start_ev=i21_ev)
        for c0 in range(0, N, 600):
            c1 = min(N, c0 + 600)
            sub_q = np.where(qf_21[:, c0:c1] > 0, qf_21[:, c0:c1], np.nan)
            qf_21[:, c0:c1] = pd.DataFrame(sub_q).ffill().bfill().fillna(1.0).to_numpy(np.float32)
        e0_adj = pd.to_numeric(br["eps_pred_y0"], errors="coerce").to_numpy(np.float64) / np.maximum(qf_21[ei_a, cj_a].astype(np.float64), 1e-4)
        del qf_21
        e0_sum = np.zeros((T_21, N), dtype=np.float64); e0_cnt = np.zeros((T_21, N), dtype=np.float32)
        m_e0 = np.isfinite(e0_adj)
        if m_e0.any():
            np.add.at(e0_sum, (ei_a[m_e0], cj_a[m_e0]), e0_adj[m_e0])
            np.add.at(e0_cnt, (ei_a[m_e0], cj_a[m_e0]), 1.0)
        e0_day = np.where(e0_cnt > 0, e0_sum / np.maximum(e0_cnt, 1.0), np.nan).astype(np.float32)
        e0_med60 = rolling_median(e0_day, 60, min_p=1)
        e0_prior = lag_mat(rolling_median(e0_day, 120, min_p=1), 60)
        ok_ep = np.isfinite(e0_med60) & np.isfinite(e0_prior) & (e0_prior > 0.03)
        out["eps_rev60"] = np.where(ok_ep, e0_med60 / np.where(ok_ep, e0_prior, 1.0) - 1.0, np.nan).astype(np.float32)
        del e0_adj, e0_sum, e0_cnt, e0_day, e0_med60, e0_prior
    else:
        del br_day

    del br
    gc.collect()
    check_mem("w2c_part2_after_base")
    return out


def _load_sw2_heat_21(ctx: dict, sw2_21: np.ndarray, vocab: dict) -> tuple[np.ndarray, np.ndarray]:
    T_21 = ctx["T_ev"] - ctx["i21_ev"]
    heat = pd.read_parquet(
        DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet",
        columns=["trade_date", "theme_layer", "theme_id", "retail_lag_z", "ir_surge_z_60d"],
    )
    heat = heat[(heat["trade_date"] <= ctx["cutoff"]) & (heat["theme_layer"] == "SW2")].copy()
    d21_i = {str(d): i for i, d in enumerate(ctx["dates_ev"][ctx["i21_ev"]:])}
    sw2_to_id = {nm: idx for idx, nm in enumerate(vocab["sw2"])}
    heat["di"] = heat["trade_date"].map(d21_i).fillna(-1).astype(np.int32)
    heat["ki"] = heat["theme_id"].map(sw2_to_id).fillna(-1).astype(np.int32)
    heat = heat[(heat["di"] >= 0) & (heat["ki"] >= 0)]
    K_sw2 = len(vocab["sw2"]) + 1
    sw2_idx = np.where((sw2_21 >= 0) & (sw2_21 < len(vocab["sw2"])), sw2_21, len(vocab["sw2"]))
    rows_t = np.arange(T_21)[:, None]
    m_rlz = np.full((T_21, K_sw2), np.nan, dtype=np.float32)
    m_irz = np.full((T_21, K_sw2), np.nan, dtype=np.float32)
    m_rlz[heat["di"].to_numpy(np.int32), heat["ki"].to_numpy(np.int32)] = heat["retail_lag_z"].to_numpy(np.float32)
    m_irz[heat["di"].to_numpy(np.int32), heat["ki"].to_numpy(np.int32)] = heat["ir_surge_z_60d"].to_numpy(np.float32)
    return m_rlz[rows_t, sw2_idx], m_irz[rows_t, sw2_idx]


def run_d4(ctx: dict, collector: FactorCollector) -> None:
    """Domain 4 (39 factors): KPL Historical Concept First-Inclusion + MAINOP + SW2 Industry Reports."""
    t1 = time.time()
    p = _load_p2_base(ctx, need_d4=True, need_d5=False)
    trad_21 = p["trad_21"]
    _m21 = lambda arr: np.where(trad_21, arr, np.nan).astype(np.float32)
    add4 = lambda nm, mat, desc, gr="continuous": collector.add_21(nm, "D4_ConceptFirstAdd_IndustryReport", _m21(mat), desc, gr, "2021_plus_only")

    r1_ev = load_raw_slice(ctx, "ret_1d", eval_only=True)
    cd = _build_kpl_and_concept_21(ctx, r1_ev, lite_for_d5=False)
    del r1_ev
    gc.collect()

    cum_c = cd["cum_concepts"]
    non_stamp = (cum_c <= 10.0).astype(np.float32)
    k_ns_60 = cd["k_new60"] * non_stamp
    k_hot60 = cd["k_hot60"]

    add4("d4_kpl_new_5d", cd["k_new5"], "Clean KPL concepts first added in 5d")
    add4("d4_kpl_new_15d", cd["k_new15"], "Clean KPL concepts first added in 15d")
    add4("d4_kpl_new_30d", cd["k_new30"], "Clean KPL concepts first added in 30d")
    add4("d4_kpl_new_60d", cd["k_new60"], "Clean KPL concepts first added in 60d")
    add4("d4_kpl_non_stamp_new_30d", cd["k_new30"] * non_stamp, "Non-collector (<=10 concepts) KPL first-add 30d")
    add4("d4_kpl_non_stamp_new_60d", k_ns_60, "Non-collector (<=10 concepts) KPL first-add 60d")
    add4("d4_kpl_hot_new_15d", cd["k_hot15"], "First-add in 15d into Top-30% leading KPL plates")
    add4("d4_kpl_hot_new_30d", cd["k_hot30"], "First-add in 30d into Top-30% leading KPL plates")
    add4("d4_kpl_hot_new_60d", k_hot60, "First-add in 60d into Top-30% leading KPL plates")
    add4("d4_kpl_emerge_plate_new_30d", cd["k_em30"], "First-add in 30d into emerging <=120d-old KPL plate")
    add4("d4_kpl_emerge_plate_new_60d", cd["k_em60"], "First-add in 60d into emerging <=180d-old KPL plate")
    add4("d4_kpl_anti_stamp_penalty", -np.log1p(np.maximum(cum_c - 8.0, 0.0)), "Penalty for serial concept-collector (>8 cumulative concepts)")
    add4("d4_ir_rep_new_concept_30d", cd["ir_new30"], "First mention of causal KPL concept in Broker/IR in 30d")
    add4("d4_ir_rep_new_concept_60d", cd["ir_new60"], "First mention of causal KPL concept in Broker/IR in 60d")
    add4("d4_kpl_or_ir_new_non_stamp_30d", (cd["k_new30"] + cd["ir_new30"]) * non_stamp, "Combined KPL or IR/Report new concept 30d (non-collector)")
    add4("d4_kpl_active_plate_ret20", cd["active_plate_ret20"], "Max trailing 20d return across stock's active KPL concepts")
    add4("d4_kpl_new_x_br_cov", (0.2 + 0.8 * (k_ns_60 > 0).astype(np.float32)) * np.nan_to_num(p["rk_br30"], nan=0.3), "Non-collector new KPL concept 60d x broker coverage")
    add4("d4_kpl_new_x_dd60", (0.2 + 0.8 * (k_ns_60 > 0).astype(np.float32)) * p["rk_dd60"], "Non-collector new KPL concept 60d x dd60 oversold")
    add4("d4_kpl_hot_x_prevldr", (0.2 + 0.8 * ((k_hot60 > 0) & (non_stamp > 0.5)).astype(np.float32)) * p["prev_ldr"], "Hot non-collector KPL concept 60d x prev-leader")
    add4("d4_mainop_top1_rev_pct", cd["mp_top1"], "MAINOP top-1 product revenue concentration ratio")
    add4("d4_mainop_wtd_gm", cd["mp_gm"], "MAINOP revenue-weighted product gross margin")
    add4("d4_mainop_gm_yoy", cd["mp_gm_yoy"], "MAINOP weighted gross margin YoY expansion")
    add4("d4_mainop_new_prod_x_br", (0.2 + 0.8 * cd["mp_new120"]) * np.nan_to_num(p["rk_br30"], nan=0.3), "MAINOP new product added in 120d x broker coverage")
    low_core30 = ((k_ns_60 > 0) & (p["dd60_21"] <= -0.10) & (cd["mp_top1"] >= 0.30)).astype(np.float32)
    add4("d4_kpl_new_low_core_prod30", low_core30, "Wave5: Pullback (dd60<=-10%) + clean KPL first-add + core product >=30%", "binary")
    add4("d4_kpl_core30_x_dd60", np.where((k_ns_60 > 0) & (cd["mp_top1"] >= 0.30), 1.0 + p["rk_dd60"], p["rk_dd60"] - 1.0).astype(np.float32), "Wave5: Clean KPL first-add & core product >=30% gated x dd60")
    del cd, cum_c, low_core30
    gc.collect()

    ir_d = _build_industry_report_21(ctx, p["sw2_21"], p["vocab"])
    sw2_rlz, _ = _load_sw2_heat_21(ctx, p["sw2_21"], p["vocab"])
    rk_ind_sg = cs_rank_pct(ir_d["surge_5v60"], trad_21)
    rk_ind_20 = cs_rank_pct(ir_d["surge_20v120"], trad_21)

    add4("d4_ind_rep_cnt_5d", ir_d["cnt_5d"], "SW2 industry research reports count 5d")
    add4("d4_ind_rep_cnt_20d", ir_d["cnt_20d"], "SW2 industry research reports count 20d")
    add4("d4_ind_rep_share_5d", ir_d["sh_5d"], "SW2 industry research reports share 5d")
    add4("d4_ind_rep_share_20d", ir_d["sh_20d"], "SW2 industry research reports share 20d")
    add4("d4_ind_rep_share_60d", ir_d["sh_60d"], "SW2 industry research reports share 60d")
    add4("d4_ind_rep_surge_5v60", ir_d["surge_5v60"], "SW2 industry reports 5d vs 60d surge")
    add4("d4_ind_rep_surge_20v120", ir_d["surge_20v120"], "SW2 industry reports 20d vs 120d surge")
    add4("d4_ind_rep_z60", ir_d["z60"], "SW2 industry reports 5d share Z-score vs 60d")
    add4("d4_ind_rep_accel_20v60", ir_d["accel_20v60"], "SW2 industry reports 20d share minus lagged 60d")
    add4("d4_ind_rep_fc_sh20", ir_d["fc_sh20"], "SW2 first-coverage industry reports share 20d")
    add4("d4_ind_rep_top_org_sh20", ir_d["top_sh20"], "Top-18 broker industry reports share 20d")
    add4("d4_ind_rep_x_stk_br", np.nan_to_num(rk_ind_sg, nan=0.5) * np.nan_to_num(p["rk_br30"], nan=0.3), "SW2 industry report surge x stock broker 30d share")
    add4("d4_ind_rep_minus_sw2_retail", ir_d["z60"] - sw2_rlz, "SW2 industry report Z60 minus SW2 retail lag Z")
    add4("d4_ind_rep_x_stk_dd60", np.nan_to_num(rk_ind_20, nan=0.5) * p["rk_dd60"], "SW2 industry report 20v120 surge x stock dd60")
    add4("d4_ind_rep_x_stk_prevldr", np.nan_to_num(rk_ind_20, nan=0.5) * p["prev_ldr"], "SW2 industry report 20v120 surge x stock prev-leader")
    add4("d4_ind_rep_x_hot_kpl", np.nan_to_num(rk_ind_sg, nan=0.5) * (0.2 + 0.8 * ((k_hot60 > 0) & (non_stamp > 0.5)).astype(np.float32)), "SW2 industry report surge x hot non-stamp KPL concept")
    is_ind_poison = (ir_d["sh20_rk250"] >= 0.95) & (p["sw2_ret60_21"] >= 0.25) & (sw2_rlz > 0.3)
    add4("d4_ind_rep_p95_crowd_poison_pen", -np.where(is_ind_poison, np.maximum(ir_d["sh20_rk250"], 0.95) * np.maximum(sw2_rlz, 0.3), 0.0).astype(np.float32), "Wave5 Poison: SW2 ind-rep >=95th + 60d>=25% + high retail escape penalty")

    del p, ir_d, sw2_rlz, rk_ind_sg, rk_ind_20, k_ns_60, k_hot60, non_stamp, is_ind_poison
    gc.collect()
    check_mem("w2c_d4_done")
    print(f"[W2C Part2 D4] Done {len(collector.registry)} factors in {time.time()-t1:.1f}s", flush=True)


def run_d5(ctx: dict, collector: FactorCollector) -> None:
    """Domain 5 (32 factors): Policy Bottom x Broker/Concept/Wrongkill Nonlinear Resonance."""
    t2 = time.time()
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    T_21 = T_ev - i21_ev

    pb = pd.read_parquet(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet")
    w1b = pd.read_parquet(W1B_DIR / "w1b_daily_pit_panel_2016_2026.parquet")
    extra_c = [c for c in w1b.columns if c not in pb.columns]
    pan = pd.DataFrame({"date": dates_ev}).merge(pb[pb["date"] <= cutoff], on="date", how="left")
    pan = pan.merge(w1b[w1b["date"] <= cutoff][["date"] + extra_c], on="date", how="left")
    del pb, w1b

    def col1d_21(name: str, default: float = 0.0) -> np.ndarray:
        return pan[name].fillna(default).to_numpy(np.float32)[i21_ev:, None] if name in pan.columns else np.full((T_21, 1), default, dtype=np.float32)

    v3_l = pan["v3_score_live"].fillna(0.0).to_numpy(np.float32)
    v3_e = pan["v3_score_eod"].fillna(0.0).to_numpy(np.float32)
    v3_max8 = pd.Series(np.maximum(v3_l, v3_e)).rolling(8, min_periods=1).max().to_numpy(np.float32)[i21_ev:, None]
    v3_e_21 = v3_e[i21_ev:, None]
    v3_m5 = np.maximum(col1d_21("v3_eod_max_5d"), col1d_21("v3_live_max_5d"))
    v3_m10 = col1d_21("w1b_v3_max10_eod_or_live")
    me_rw5 = col1d_21("me_t_rescue_weight_5d")
    cl10 = col1d_21("pos_cluster_causal_10d")
    hr5 = col1d_21("llm_is_hard_action_rescue_5d")
    sm10 = col1d_21("llm_is_state_min_rescue_10d")
    rwt10 = col1d_21("llm_rescue_wt_10d")
    dd60_m_full = pan["bench_dd_60d"].fillna(0.0).to_numpy(np.float32)
    dd60_m = dd60_m_full[i21_ev:, None]
    dd60_m10 = pd.Series(dd60_m_full).rolling(10, min_periods=1).min().to_numpy(np.float32)[i21_ev:, None]
    dd60_m5 = col1d_21("w1b_bench_dd60_min5d")
    pma20_m5 = col1d_21("w1b_pct_ma20_min5d", 0.5)
    dt_p5 = col1d_21("dt_cnt_5d_max")
    r20_m = col1d_21("mkt_amt_ratio20", 1.0)
    j1d_m = col1d_21("mkt_amt_jump_1d", 1.0)
    etf_s = col1d_21("etf_max_spike", 1.0)
    up_r = col1d_21("up_ratio", 0.5)
    c3_cc = col1d_21("csi300_cc_ret")
    chx_cc = col1d_21("chinext_cc_ret")
    star_cc = col1d_21("star50_cc_ret")
    del pan

    trig_f6_16 = ((dd60_m5 <= -0.08) & (r20_m >= 1.20) & (cl10 >= 2.0) & ((hr5 >= 1.0) | (v3_m5 >= 65.0))).astype(np.float32)
    trig_v3pol = ((v3_max8 >= 60.0) & ((me_rw5 >= 15.0) | (cl10 >= 2.0) | (rwt10 >= 20.0)) & ((dd60_m5 <= -0.06) | (pma20_m5 <= 0.22)) & ((r20_m >= 1.15) | (j1d_m >= 1.25)) & (up_r >= 0.72)).astype(np.float32)
    trig_eod60 = (v3_e_21 >= 60.0).astype(np.float32)
    trig_f6_01 = ((dd60_m <= -0.08) & (r20_m >= 1.20) & (cl10 >= 2.0)).astype(np.float32)
    trig_gt7 = ((v3_max8 >= 60.0) & (me_rw5 >= 20.0) & ((r20_m >= 1.15) | (j1d_m >= 1.25)) & (up_r >= 0.80)).astype(np.float32)
    trig_gt10 = ((v3_max8 >= 60.0) & (dd60_m10 <= -0.04) & ((r20_m >= 1.15) | (j1d_m >= 1.35) | (etf_s >= 2.0)) & (up_r >= 0.83) & ((c3_cc >= 0.025) | (chx_cc >= 0.035) | (star_cc >= 0.035))).astype(np.float32)
    trig_f7_20 = ((((v3_m10 >= 60.0) & (sm10 >= 1.0)) | (rwt10 >= 28.0) | ((v3_m5 >= 75.0) & (cl10 >= 1.0))) & ((dd60_m <= -0.08) | (pma20_m5 <= 0.16) | (dt_p5 >= 50.0)) & ((r20_m >= 1.20) | (j1d_m >= 1.30)) & (up_r >= 0.70)).astype(np.float32)
    trig_any = np.maximum(np.maximum(trig_f6_16, trig_v3pol), np.maximum(trig_gt7, np.maximum(trig_gt10, np.maximum(trig_f6_01, trig_f7_20))))

    p = _load_p2_base(ctx, need_d4=False, need_d5=True)
    trad_21 = p.pop("trad_21")
    _m21 = lambda arr: np.where(trad_21, arr, np.nan).astype(np.float32)
    add5 = lambda nm, mat, desc, gr="continuous": collector.add_21(nm, "D5_PolicyBottom_Broker_Concept_Resonance", _m21(mat), desc, gr, "2021_plus_only")

    rk_dd60 = p.pop("rk_dd60")
    rk_mr40 = p.pop("rk_mr40")
    rk_fund = p.pop("rk_fund")
    rk_roe = p.pop("rk_roe")
    is_20_21 = p.pop("is_20_21")
    rk_spk = p.pop("rk_spk")
    rk_br30 = p.pop("rk_br30")
    p.pop("prev_ldr", None)

    wrongkill_core = (0.35 * rk_mr40 + 0.35 * rk_dd60 + 0.20 * rk_fund + 0.10 * np.nan_to_num(rk_roe, nan=0.5)).astype(np.float32)
    wrongkill_20 = (wrongkill_core * (0.65 + 0.35 * is_20_21)).astype(np.float32)
    del rk_mr40, rk_fund, rk_roe

    clean_no_u_21 = (load_pit_unprofitable_star(ctx)[i21_ev:] == 0)
    tmv_21 = load_raw_slice(ctx, "total_mv_yi", start_ev=i21_ev)
    def _pa_extra(df_in: pd.DataFrame) -> pd.DataFrame:
        df_in = df_in.copy()
        df_in["pa_sign"] = np.where(df_in["PREDICT_TYPE"].isin(["预增", "略增", "扭亏", "续盈"]), 1.0, np.where(df_in["PREDICT_TYPE"].isin(["预减", "首亏", "续亏", "略减"]), -1.0, 0.0))
        return df_in
    pa_21 = stream_pit_parquet(ctx, DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", ["pa_sign"], max_stale=90, extra_fn=_pa_extra, raw_cols=["PREDICT_TYPE"], out_start_ev=i21_ev)["pa_sign"]

    is_st_21 = p.pop("is_st_21"); dd60_21 = p.pop("dd60_21")
    amt_spk_21 = p.pop("amt_spk_21"); gap_t0_21 = p.pop("gap_t0_21")
    clean_no_pa_neg = np.nan_to_num(pa_21, nan=0.0) >= 0.0
    clean_base = clean_no_u_21 & (~is_st_21) & clean_no_pa_neg & (tmv_21 >= 25.0) & (dd60_21 <= -0.05)
    clean_exec = clean_base & np.isfinite(amt_spk_21) & (amt_spk_21 < 3.0) & np.isfinite(gap_t0_21) & (gap_t0_21 < 0.035)
    clean_sweet = clean_exec & (amt_spk_21 >= 1.05)
    del is_st_21, dd60_21, amt_spk_21, gap_t0_21, tmv_21, pa_21

    c60 = p.pop("c60"); ms60 = p.pop("ms60"); u60 = p.pop("u60")
    fc60 = p.pop("fc60"); top60 = p.pop("top60"); cold60 = p.pop("cold60"); eps_rev60 = p.pop("eps_rev60")
    br_dense60 = c60 >= 2.0
    br_has60 = c60 >= 1.0
    no_miss = ms60 == 0.0
    eps_intact = np.where(np.isfinite(eps_rev60), eps_rev60 >= -0.05, no_miss & clean_no_pa_neg)
    br_intact_dense = br_dense60 & eps_intact & no_miss
    br_intact_any = br_has60 & eps_intact & no_miss
    del c60, ms60, eps_rev60, br_has60, clean_no_pa_neg

    def _gate(score: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return np.where(mask, score, score - 2.0).astype(np.float32)

    def _trig_boost(tr: np.ndarray, sc: np.ndarray) -> np.ndarray:
        return np.where(tr > 0.5, 1.5 + np.clip(sc, -2.0, 1.0), np.clip(sc, -2.0, 1.0)).astype(np.float32)

    s1_base = _gate(wrongkill_core, clean_base); del clean_base
    br_bonus = (0.15 * np.nan_to_num(rk_br30, nan=0.0)).astype(np.float32)
    s2_br = _gate(wrongkill_core + br_bonus, (s1_base > -1.0) & br_dense60); del br_dense60
    s3_intact = _gate(wrongkill_core + br_bonus, (s1_base > -1.0) & br_intact_dense)
    s4_exec20 = _gate(wrongkill_20 + br_bonus, clean_sweet & br_intact_dense)
    s4_exec_any = _gate(wrongkill_20 + br_bonus, clean_sweet & br_intact_any)
    clean_sweet_intact_any = clean_sweet & br_intact_any
    del clean_sweet, br_intact_dense, br_bonus

    add5("d5_pol_wrongkill_base_no_u", s1_base, "D5 Stage1: Wrongkill prev-leader excluding -U/ST/neg-preann")
    del s1_base
    add5("d5_pol_wrongkill_x_br_dense60", s2_br, "D5 Stage2: Stage1 + >=2 broker reports in 60d")
    del s2_br
    add5("d5_pol_wrongkill_x_br_eps_intact", s3_intact, "D5 Stage3: Stage2 + EPS intact (>=-5%) & zero miss")
    add5("d5_pol_wrongkill_x_br_intact_20cm", s4_exec20, "D5 Stage4: Stage3 + 20cm boost + sweet vol + gap<3.5%")
    add5("d5_pol_wrongkill_x_br_any_20cm", s4_exec_any, "D5 Stage4b: >=1 intact broker + 20cm + sweet vol + gap<3.5%")
    del s4_exec_any

    add5("d5_pol_wrongkill_x_fc_confirm", _gate(wrongkill_core + 0.20 * cs_rank_pct(fc60, trad_21), clean_exec & (fc60 >= 1.0) & eps_intact), "D5: Wrongkill + 60d first-coverage & EPS intact")
    add5("d5_pol_wrongkill_x_top_org", _gate(wrongkill_core + 0.15 * cs_rank_pct(top60, trad_21), clean_exec & (top60 >= 1.0) & eps_intact & no_miss), "D5: Wrongkill + Top-18 broker intact coverage")
    add5("d5_pol_wrongkill_x_cold_breakout", _gate(wrongkill_core + 0.25 * cold60, clean_exec & (cold60 > 0.5) & eps_intact), "D5: Wrongkill + cold-start broker breakout")
    add5("d5_pol_wrongkill_x_anti_crowd", _gate(wrongkill_core + 0.15 * ((u60 >= 2.0) & (u60 <= 10.0)).astype(np.float32), clean_exec & (u60 >= 2.0) & (u60 <= 12.0) & eps_intact), "D5: Wrongkill + sweet-spot 2..10 brokers (anti-crowding)")
    add5("d5_pol_20cm_oversold_x_br_intact", _gate(0.5 * rk_dd60 + 0.5 * rk_spk + 0.15 * np.nan_to_num(rk_br30, nan=0.0), clean_exec & (is_20_21 > 0.5) & br_intact_any), "D5: 20cm deep oversold + intact broker coverage")
    del fc60, top60, cold60, u60, rk_dd60, rk_spk, is_20_21, no_miss, eps_intact

    add5("d5_f6_16_x_wrongkill_br_intact", _trig_boost(trig_f6_16, s3_intact), "F6_16 trigger x wrongkill + dense intact broker")
    add5("d5_f6_16_x_wrongkill_br_20cm", _trig_boost(trig_f6_16, s4_exec20), "F6_16 trigger x wrongkill + 20cm + dense intact broker")
    add5("d5_v3pol_x_wrongkill_br_intact", _trig_boost(trig_v3pol, s3_intact), "V3Pol_Combo trigger x wrongkill + dense intact broker")
    add5("d5_v3pol_x_wrongkill_br_20cm", _trig_boost(trig_v3pol, s4_exec20), "V3Pol_Combo trigger x wrongkill + 20cm + dense intact broker")
    add5("d5_s1_eod60_x_wrongkill_br_intact", _trig_boost(trig_eod60, s3_intact), "S1_EOD_ge60 trigger x wrongkill + dense intact broker")
    add5("d5_s1_eod60_x_wrongkill_br_20cm", _trig_boost(trig_eod60, s4_exec20), "S1_EOD_ge60 trigger x wrongkill + 20cm + dense intact broker")
    add5("d5_f6_01_x_wrongkill_br_intact", _trig_boost(trig_f6_01, s3_intact), "F6_01 trigger x wrongkill + dense intact broker")
    add5("d5_golden_x_wrongkill_br_intact", _trig_boost(trig_any, s3_intact), "Any Golden Trigger x wrongkill + dense intact broker")
    add5("d5_golden_x_wrongkill_br_20cm", _trig_boost(trig_any, s4_exec20), "Any Golden Trigger x wrongkill + 20cm + dense intact broker")
    del s3_intact, s4_exec20, trig_f6_01
    gc.collect()

    # Load SW2 heat & industry reports
    sw2_21 = p.pop("sw2_21"); vocab = p.pop("vocab"); sw2_ret60_21 = p.pop("sw2_ret60_21")
    del p
    ir_d = _build_industry_report_21(ctx, sw2_21, vocab)
    ind_sg_5v60 = ir_d["surge_5v60"]
    ind_sh20_rk = ir_d["sh20_rk250"]
    rk_ind_sg = cs_rank_pct(ind_sg_5v60, trad_21)
    del ir_d
    sw2_rlz, sw2_irz = _load_sw2_heat_21(ctx, sw2_21, vocab)
    del sw2_21, vocab
    is_ind_poison = (ind_sh20_rk >= 0.95) & (sw2_ret60_21 >= 0.25) & (sw2_rlz > 0.3)
    del ind_sh20_rk, sw2_ret60_21

    br_lead_ice = cs_rank_pct(np.nan_to_num(rk_br30, nan=0.0) - np.nan_to_num(sw2_rlz, nan=0.0) * 0.2, trad_21)
    add5("d5_pol_wrongkill_x_br_lead_ice", _gate(wrongkill_core + 0.20 * br_lead_ice, clean_exec & br_intact_any & (sw2_rlz <= 0.5)), "D5: Wrongkill + intact broker + non-crowded retail")
    add5("d5_f6_16_x_br_lead_ice", _trig_boost(trig_f6_16, _gate(wrongkill_core + 0.20 * br_lead_ice, clean_exec & br_intact_any)), "F6_16 trigger x intact broker lead over retail")
    add5("d5_v3pol_x_br_lead_ice", _trig_boost(trig_v3pol, _gate(wrongkill_core + 0.20 * br_lead_ice, clean_exec & br_intact_any)), "V3Pol_Combo trigger x intact broker lead over retail")
    add5("d5_pol_wrongkill_x_ind_rep", _gate(wrongkill_core + 0.20 * np.nan_to_num(rk_ind_sg, nan=0.5), clean_exec & br_intact_any & (ind_sg_5v60 >= 1.1)), "D5: Wrongkill + intact broker + SW2 industry report surge")
    add5("d5_pol_anti_ind_poison", _gate(wrongkill_core + 0.15 * np.nan_to_num(rk_br30, nan=0.0), clean_exec & br_intact_any & (~is_ind_poison)), "D5 Wave5: Wrongkill + intact broker excluding SW2 p95 ind poison")
    add5("d5_golden_master_composite", _trig_boost(trig_any, _gate(0.70 * wrongkill_20 + 0.15 * np.nan_to_num(rk_br30, nan=0.0) + 0.15 * np.nan_to_num(rk_ind_sg, nan=0.5), clean_sweet_intact_any)), "W2C Master Policy Bottom x Broker/EPS/Concept Composite")
    del br_lead_ice, sw2_rlz, ind_sg_5v60, rk_ind_sg, is_ind_poison, rk_br30, wrongkill_20, clean_sweet_intact_any
    gc.collect()

    # Stage2 factor needs lightweight clean_base & c60 >= 2 -> reconstruct cleanly from br via minimal helper OR skip duplicate? Wait: preserve exact d5_pol_wrongkill_x_br_dense60!
    # Wait: compute c60 >= 2 before deleting c60 -> handled cleanly right above! Let's load KPL/MAINOP lite last:
    r1_ev = load_raw_slice(ctx, "ret_1d", eval_only=True)
    cd = _build_kpl_and_concept_21(ctx, r1_ev, lite_for_d5=True)
    del r1_ev
    cum_c = cd["cum_concepts"]
    k_ns_60 = cd["k_new60"] * (cum_c <= 10.0).astype(np.float32)
    k_hot60 = cd["k_hot60"]
    mp_gm = cd["mp_gm"]
    mp_top1 = cd["mp_top1"]
    del cd, cum_c
    gc.collect()

    add5("d5_pol_wrongkill_x_kpl_clean", _gate(wrongkill_core + 0.20 * (k_ns_60 > 0).astype(np.float32), clean_exec & (k_ns_60 > 0) & clean_no_u_21), "D5: Wrongkill + clean non-stamp KPL new concept 60d")
    add5("d5_pol_wrongkill_x_mainop_gm", _gate(wrongkill_core + 0.15 * np.nan_to_num(cs_rank_pct(mp_gm, trad_21), nan=0.5), clean_exec & br_intact_any), "D5: Wrongkill + intact broker + MAINOP gross margin")
    add5("d5_pol_concept_x_br_x_ir_tri", _gate(wrongkill_core + 0.20 * np.nan_to_num(cs_rank_pct(sw2_irz, trad_21), nan=0.5), clean_exec & br_intact_any & ((k_ns_60 > 0) | (k_hot60 > 0))), "D5: Wrongkill + intact broker + KPL concept + SW2 IR")
    add5("d5_f6_16_x_kpl_clean_br", _trig_boost(trig_f6_16, _gate(wrongkill_core + 0.20 * (k_ns_60 > 0).astype(np.float32), clean_exec & (k_ns_60 > 0) & br_intact_any)), "F6_16 trigger x clean KPL concept + intact broker")
    add5("d5_v3pol_x_kpl_clean_br", _trig_boost(trig_v3pol, _gate(wrongkill_core + 0.20 * (k_ns_60 > 0).astype(np.float32), clean_exec & (k_ns_60 > 0) & br_intact_any)), "V3Pol_Combo trigger x clean KPL concept + intact broker")
    add5("d5_s1_eod60_x_kpl_clean_br", _trig_boost(trig_eod60, _gate(wrongkill_core + 0.20 * (k_ns_60 > 0).astype(np.float32), clean_exec & (k_ns_60 > 0) & br_intact_any)), "S1_EOD_ge60 trigger x clean KPL concept + intact broker")
    add5("d5_pol_low_kpl_core_prod30", _gate(wrongkill_core + 0.25 * ((k_ns_60 > 0) & (mp_top1 >= 0.30)).astype(np.float32), clean_exec & (k_ns_60 > 0) & (mp_top1 >= 0.30)), "D5 Wave5: Wrongkill + clean KPL first-add + core product >=30%")

    gc.collect()
    check_mem("w2c_d5_done")
    print(f"[W2C Part2 D5] Done {len(collector.registry)} factors in {time.time()-t2:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", default="slice", choices=["slice", "cache_selected"])
    ap.add_argument("--stage", default="all", choices=["all", "d4", "d5"])
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--keep-json", default="")
    args = ap.parse_args()

    cutoff = args.cutoff.strip() or None
    ctx = load_grid_context(cutoff=cutoff)

    if args.mode == "slice":
        base = np.load(W2C_DIR / "w2c_eval_base.npz")
        u_dates = [str(d) for d in base["union_dates"]]
        if cutoff is not None:
            u_dates = [d for d in u_dates if d <= cutoff]
        ev_idxs = np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
        out_dir = Path(args.out_dir) if args.out_dir else TMP_SLICE_DIR
    else:
        ev_idxs = None
        out_dir = Path(args.out_dir)

    keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
    collector = FactorCollector(
        mode=args.mode, out_dir=out_dir, eval_ev_indices=ev_idxs,
        keep_names=keep_names, i21_ev=ctx["i21_ev"], T_ev=ctx["T_ev"],
    )

    if args.stage in ("all", "d4"):
        run_d4(ctx, collector)
    if args.stage in ("all", "d5"):
        run_d5(ctx, collector)

    if args.mode == "slice" and cutoff is None:
        mf_name = "_part2_manifest.json" if args.stage == "all" else f"_part2_{args.stage}_manifest.json"
        with open(W2C_DIR / mf_name, "w", encoding="utf-8") as f:
            json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

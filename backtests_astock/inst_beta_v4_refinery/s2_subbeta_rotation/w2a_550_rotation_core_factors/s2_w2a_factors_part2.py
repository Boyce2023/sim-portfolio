#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w2a_factors_part2.py
Staged ultra-low-RSS (<1.4 GB) strictly PIT factor engine for InstBeta V4 S2_SubBetaRotation W2A Domains 3, 4 & 5 (222 factors):
  - Domain 3 (74): Anti-Lagging Old-King Trap (S3_D5 PV/Li-ion graveyard) & Regime-Switching New Faces
  - Domain 4 (74): E_DUAL Dual-Engine PM Aesthetic (prev_year_top50_pit 1-5 early vs >=6-10 crowd + low-base fund ramp) & 0.5-4y Sub-New Light Chip Inflections
  - Domain 5 (74): Forward 3-Statement Acceleration (contract liab, CIP/CapEx, GM inflection, rev-vs-PS scissor, OCF quality; downgrading pure lagging YoY)
Supports `--mode slice`, `--mode cache_selected`, `--cutoff 2024-12-31`, `--stage (all|store_base|store_3stmt|store_pm|d3|d4|d5)`.
ZERO akshare, ZERO yfinance, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w2a_common import (
    DATA_DIR,
    TMP_SLICE_DIR,
    V3_PM_DIR,
    W2A_DIR,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_rank_pct,
    sel_rows,
    within_sw_rank_pct,
)


def _stage_store_base(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Compute price/volume/valuation/preannounce intermediates one at a time, sliced by out_idx."""
    i16, T_all, N = ctx["i16"], ctx["T_all"], ctx["N"]
    cutoff, dates_all, c6_j = ctx["cutoff"], ctx["dates_all"], ctx["c6_to_j"]

    fl = compute_trad_and_flags(ctx, need_zt=False)
    trad_e = sel_rows(fl["trad_e"], out_idx).copy()
    ht_full = fl["ht_e"]
    ht_e = sel_rows(ht_full, out_idx).copy()
    dl_e = sel_rows(fl["dl_e"], out_idx).copy()
    ac_ff = fl["ac_ff"]
    ht_all = fl["ht_all"]
    del fl
    ds.put("trad_e", trad_e)
    ds.put("ht_e", ht_e)
    ds.put("dl_e", dl_e)
    del dl_e
    gc.collect()

    ac_full = ac_ff[i16:]
    ac_e = sel_rows(ac_full, out_idx).copy()
    ds.put("ac_e", ac_e)

    # MAs & reclaims
    for m, rec_lag in [(20, None), (60, 10), (120, 15)]:
        ma = rolling_mean(ac_ff, m, min_p=max(10, m // 3))[i16:]
        ds.put(f"ma{m}_e", sel_rows(ma, out_idx).copy())
        if rec_lag is not None:
            rec = ((ac_full > ma) & (lag_mat(ac_full, rec_lag) < lag_mat(ma, rec_lag))).astype(np.float32)
            ds.put(f"reclaim_ma{m}", sel_rows(rec, out_idx).copy())
            del rec
        del ma
        gc.collect()

    # Return slices & pos_250
    p20 = lag_mat(ac_ff, 20)[i16:]
    ret_20 = np.where((p20 > 0) & ht_full, ac_full / p20 - 1.0, np.nan).astype(np.float32)
    ret_20_sl = sel_rows(ret_20, out_idx).copy()
    ds.put("ret_20", ret_20_sl)
    ds.put("rk_r20", cs_rank_pct(ret_20_sl, trad_e))
    del p20, ret_20, ret_20_sl

    p60 = lag_mat(ac_ff, 60)[i16:]
    ret_60 = np.where((p60 > 0) & ht_full, ac_full / p60 - 1.0, np.nan).astype(np.float32)
    ret_60_sl = sel_rows(ret_60, out_idx).copy()
    ds.put("ret_60", ret_60_sl)
    ds.put("rk_r60", cs_rank_pct(ret_60_sl, trad_e))
    del ret_60, ret_60_sl

    p250 = lag_mat(ac_ff, 250)[i16:]
    ret_250 = np.where((p250 > 0) & ht_full, ac_full / p250 - 1.0, np.nan).astype(np.float32)
    lag_ret_250_60 = np.where((p250 > 0) & (p60 > 0) & ht_full, p60 / p250 - 1.0, np.nan).astype(np.float32)
    ds.put("ret_250", sel_rows(ret_250, out_idx).copy())
    ds.put("lag_ret_250_60", sel_rows(lag_ret_250_60, out_idx).copy())
    del p60, p250, ret_250, lag_ret_250_60, ac_full, ac_e
    gc.collect()

    # max_r60_p250
    p60_all = lag_mat(ac_ff, 60)
    with np.errstate(divide="ignore", invalid="ignore"):
        r60_all = np.where(p60_all > 0, ac_ff / np.maximum(p60_all, 1e-6) - 1.0, np.nan).astype(np.float32)
    del p60_all
    max_r60_p250 = rolling_max(lag_mat(r60_all, 20), 230, min_p=40)[i16:]
    ds.put("max_r60_p250", sel_rows(max_r60_p250, out_idx).copy())
    del r60_all, max_r60_p250
    gc.collect()

    # pos_250 & pos_250_pre60
    hi250_all = rolling_max(ac_ff, 250, min_p=60)
    lo250_all = rolling_min(ac_ff, 250, min_p=60)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_250_all = np.where(hi250_all > lo250_all, (ac_ff - lo250_all) / np.maximum(hi250_all - lo250_all, 1e-6), np.nan).astype(np.float32)
    del hi250_all, lo250_all, ac_ff
    ds.put("pos_250", sel_rows(pos_250_all[i16:], out_idx).copy())
    ds.put("pos_250_pre60", sel_rows(lag_mat(pos_250_all, 60)[i16:], out_idx).copy())
    del pos_250_all
    gc.collect()

    # Amount spk5_60
    amt = load_raw_slice(ctx, "amount")
    amt_tr = np.where(ht_all & (amt > 0), amt, np.nan).astype(np.float32)
    del amt, ht_all
    amt5 = rolling_mean(amt_tr, 5, min_p=3)[i16:]
    amt60_pre = lag_mat(rolling_mean(amt_tr, 60, min_p=20), 1)[i16:]
    del amt_tr
    spk5_60 = np.where(ht_full, amt5 / np.maximum(amt60_pre, 1e5), np.nan).astype(np.float32)
    del amt5, amt60_pre
    spk5_60_sl = sel_rows(spk5_60, out_idx).copy()
    ds.put("spk5_60_e", spk5_60_sl)
    ds.put("rk_spk5_60", cs_rank_pct(spk5_60_sl, trad_e))
    del spk5_60, spk5_60_sl
    gc.collect()

    # SW2 + valuations
    _, sw2_e, _, vocab = build_sw123_pit(ctx)
    ds.put("sw2_e", sel_rows(sw2_e, out_idx).copy())
    ds.put_meta("vocab", vocab)
    del sw2_e

    ds.put("pe_pit", load_raw_slice(ctx, "peTTM_pit", eval_only=True, out_idx=out_idx))
    ds.put("fmv_e", load_raw_slice(ctx, "float_mv_yi", eval_only=True, out_idx=out_idx))
    tmv_e = load_raw_slice(ctx, "total_mv_yi", eval_only=True, out_idx=out_idx)
    ds.put("tmv_e", tmv_e)
    ds.put("pb_e", load_raw_slice(ctx, "pbMRQ", eval_only=True, out_idx=out_idx))

    ps_full = load_raw_slice(ctx, "psTTM", eval_only=True)
    ds.put("ps_e", sel_rows(ps_full, out_idx).copy())
    ht_ps = np.where(ht_full, ps_full, np.nan).astype(np.float32)
    del ps_full, ht_full
    ps_pct3 = (1.0 - rolling_rank_pct(ht_ps, 720, min_p=80)).astype(np.float32)
    del ht_ps
    ds.put("ps_pct3", sel_rows(ps_pct3, out_idx).copy())
    del ps_pct3
    gc.collect()

    # Preannouncement PIT arrays (for D5)
    pred = pd.read_parquet(DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet")
    pred["c6"] = pred["SECURITY_CODE"].astype(str).str.zfill(6)
    pred["ntc"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pred["rpt"] = pd.to_datetime(pred["REPORT_DATE"]).dt.strftime("%Y-%m-%d")
    pred = pred[pred["ntc"] <= cutoff].copy()
    pred["ai"] = np.searchsorted(dates_all, pred["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
    pred["cj"] = pred["c6"].map(c6_j).fillna(-1).astype(np.int32)
    pred = pred[(pred["ai"] < T_all) & (pred["cj"] >= 0)].copy()
    pred["amp_mid"] = ((pred["ADD_AMP_LOWER"] + pred["ADD_AMP_UPPER"]) / 2.0).fillna(pred["ADD_AMP_LOWER"]).fillna(pred["ADD_AMP_UPPER"])
    pred["amt_mid"] = ((pred["PREDICT_AMT_LOWER"] + pred["PREDICT_AMT_UPPER"]) / 2.0).fillna(pred["PREDICT_AMT_LOWER"]).fillna(pred["PREDICT_AMT_UPPER"])
    pred["tight"] = 1.0 / (1.0 + (pred["ADD_AMP_UPPER"] - pred["ADD_AMP_LOWER"]).abs().fillna(50.0) / np.maximum(pred["amp_mid"].abs().fillna(20.0), 20.0))
    prio = {"归属于上市公司股东的净利润": 0, "净利润": 1, "扣除非经常性损益后的净利润": 2}
    p_np = pred[pred["PREDICT_FINANCE"].isin(prio.keys())].copy()
    p_np["_pr"] = p_np["PREDICT_FINANCE"].map(prio).astype(np.int8)
    p_np = p_np.sort_values(["cj", "ai", "_pr", "rpt"]).drop_duplicates(["cj", "ai"], keep="first").reset_index(drop=True)

    ts = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=["code", "report_date", "NOTICE_DATE", "PARENT_NETPROFIT"])
    ts = ts[ts["NOTICE_DATE"] <= cutoff].copy()
    ts["ai"] = np.searchsorted(dates_all, ts["NOTICE_DATE"].to_numpy("<U10"), side="right").astype(np.int32)
    ts["cj"] = ts["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    ts = ts[(ts["ai"] < T_all) & (ts["cj"] >= 0) & ts["report_date"].str.endswith("12-31")].sort_values(["ai", "cj", "report_date"]).drop_duplicates(["cj", "ai"], keep="last")
    p_np = pd.merge_asof(p_np.sort_values(["ai", "cj"]), ts[["cj", "ai", "PARENT_NETPROFIT"]].rename(columns={"PARENT_NETPROFIT": "last_fy_np"}).sort_values(["ai", "cj"]), on="ai", by="cj", direction="backward")
    qm = p_np["rpt"].str.slice(5, 7).astype(np.int32) // 3
    rest = np.where(qm == 4, 0.0, p_np["last_fy_np"].fillna(0.0) - p_np["PREYEAR_SAME_PERIOD"].fillna(0.0))
    p_np["imp_np"] = np.where(qm == 4, p_np["amt_mid"], np.where(p_np["last_fy_np"].notna() & p_np["PREYEAR_SAME_PERIOD"].notna(), p_np["amt_mid"] + rest, p_np["amt_mid"] * (4.0 / np.maximum(qm, 1))))
    p_np = p_np.sort_values(["cj", "ai", "rpt"]).reset_index(drop=True)
    POS, SPOS, NEG = {"预增", "略增", "扭亏", "续盈", "减亏"}, {"预增", "扭亏"}, {"预减", "略减", "首亏", "续亏", "增亏"}
    p_np["is_pos"] = p_np["PREDICT_TYPE"].isin(POS).astype(np.float32)
    p_np["is_neg"] = p_np["PREDICT_TYPE"].isin(NEG).astype(np.float32)
    p_np["net_sc"] = np.where(p_np["PREDICT_TYPE"].isin(SPOS), 1.0, np.where(p_np["is_pos"] > 0, 0.5, np.where(p_np["is_neg"] > 0, -1.0, 0.0))).astype(np.float32)

    def _fill_ev(sub, col, win, default=0.0, clp=None):
        m = np.full((T_all, N), default, dtype=np.float32)
        for cj, g in sub.groupby("cj", sort=False):
            ais = g["ai"].to_numpy(np.int32)
            vs = g[col].to_numpy(np.float32) if col else np.ones(len(ais), dtype=np.float32)
            if clp is not None:
                vs = np.clip(vs, clp[0], clp[1])
            for k in range(len(ais)):
                hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, int(ais[k]) + win)
                if np.isfinite(vs[k]):
                    m[int(ais[k]):hi, int(cj)] = vs[k]
        sub_o = sel_rows(m[i16:], out_idx).copy()
        del m
        return sub_o

    ds.put("pre_amp90", _fill_ev(p_np, "amp_mid", 90, np.nan, (-150, 500)))
    imp_np_e = _fill_ev(p_np, "imp_np", 90, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ds.put("pre_imp_ep", np.where((tmv_e > 0) & np.isfinite(imp_np_e), np.clip(imp_np_e / (tmv_e * 1e8), -0.5, 0.5), np.nan).astype(np.float32))
    del imp_np_e, tmv_e
    ds.put("pre_net_sc60", _fill_ev(p_np, "net_sc", 60, 0.0))
    ds.put("pre_tight90", _fill_ev(p_np, "tight", 90, np.nan))

    fresh = np.zeros((T_all, N), dtype=np.float32)
    for cj, g in p_np.groupby("cj", sort=False):
        ais, ns = g["ai"].to_numpy(np.int32), g["net_sc"].to_numpy(np.float32)
        for k in range(len(ais)):
            lo = int(ais[k])
            hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, lo + 90)
            fresh[lo:hi, int(cj)] = np.exp(-np.arange(hi - lo, dtype=np.float32) / 20.0) * np.sign(ns[k])
    ds.put("pre_fresh_e", sel_rows(fresh[i16:], out_idx).copy())
    del fresh, pred, p_np, ts
    gc.collect()
    check_mem("Part2_StoreBase")


def _stage_store_3stmt(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Parse `a_three_statements_pit_2015_2026.parquet` strictly by NOTICE_DATE <= cutoff, streaming 1 matrix at a time."""
    print("[S2-P2] Streaming 3-statement PIT panel...", flush=True)
    cutoff, dates_all = ctx["cutoff"], ctx["dates_all"]
    i16, T_all, N = ctx["i16"], ctx["T_all"], ctx["N"]
    c6_j = ctx["c6_to_j"]

    read_cols = [
        "code", "report_date", "NOTICE_DATE", "ORG_TYPE", "TOTAL_PARENT_EQUITY",
        "ACCOUNTS_RECE", "PREPAYMENT", "INVENTORY", "contract_liab_eff", "FIXED_ASSET",
        "CIP", "GOODWILL", "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST", "RESEARCH_EXPENSE",
        "SALE_EXPENSE", "MANAGE_EXPENSE", "OPERATE_PROFIT", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT",
        "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET", "rev_yoy", "np_yoy", "contract_liab_yoy", "contract_liab_qoq",
    ]
    df = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=read_cols)
    df["ntc"] = df["NOTICE_DATE"].astype(str).str.slice(0, 10)
    df = df[df["ntc"] <= cutoff].copy()
    df["avail_idx"] = np.searchsorted(dates_all, df["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
    df["cj"] = df["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    df = df[(df["avail_idx"] < T_all) & (df["cj"] >= 0)].copy()
    df["yr"] = df["report_date"].astype(str).str.slice(0, 4).astype(np.int32)
    df["qm"] = df["report_date"].astype(str).str.slice(5, 7).astype(np.int32) // 3
    df = df.sort_values(["cj", "avail_idx", "report_date"]).drop_duplicates(["cj", "avail_idx"], keep="last").reset_index(drop=True)

    metrics = [
        "cl_yoy", "cl_qoq", "cl_accel", "cl_to_rev_q", "cl_to_rev_chg_qoq", "cl_to_rev_chg_yoy",
        "prep_yoy", "inv_yoy", "prep_inv_scissors", "inv_to_rev", "inv_to_rev_chg_yoy",
        "cip_yoy", "cip_qoq", "cip_to_fa", "cip_fa_turning", "fa_yoy",
        "capex_to_rev_ttm", "capex_to_rev_q", "capex_slope_4q", "capex_yoy", "rd_to_rev_ttm", "rd_to_rev_chg_yoy",
        "gm_q", "gm_chg_qoq", "gm_chg_qoq_prev", "gm_chg_yoy", "gm_8q_pos", "gm_first_up",
        "opm_q", "opm_chg_qoq", "opm_chg_yoy", "gm_sga_diff_q", "gm_sga_chg_yoy",
        "rev_yoy_q", "rev_accel_qoq", "rev_q_vs_ttm", "deduct_np_yoy_q", "deduct_np_accel_qoq",
        "np_to_rev_elast", "dbl_inflect_score", "roe_ttm", "roe_chg_yoy",
        "ocf_to_ni_ttm", "ocf_to_rev_ttm", "ocf_to_rev_chg_yoy", "fcf_to_rev_ttm", "fcf_improve_yoy",
        "ar_health_diff", "deduct_ratio", "neg_goodwill_to_eq", "gp_ttm_yuan", "fcf_ttm_yuan", "dnp_ttm_yi",
    ]
    n = len(df)
    res = {k: np.full(n, np.nan, dtype=np.float32) for k in metrics}
    res["dbl_inflect_score"] = np.zeros(n, dtype=np.float32)
    res["gm_first_up"] = np.zeros(n, dtype=np.float32)

    def _pct(cur, prv, floor=1e5, lo=-0.95, hi=5.0):
        return float(np.clip((cur - prv) / prv, lo, hi)) if (cur is not None and prv is not None and np.isfinite(cur) and np.isfinite(prv) and prv > floor) else np.nan
    def _sgn(cur, prv, floor=1e6, lo=-3.0, hi=6.0):
        return float(np.clip((cur - prv) / abs(prv), lo, hi)) if (cur is not None and prv is not None and np.isfinite(cur) and np.isfinite(prv) and abs(prv) > floor) else np.nan

    rev_ytd = df["OPERATE_INCOME"].where(df["OPERATE_INCOME"] > 0, df["TOTAL_OPERATE_INCOME"]).to_numpy(np.float64)
    cogs_ytd = df["OPERATE_COST"].to_numpy(np.float64); rd_ytd = df["RESEARCH_EXPENSE"].to_numpy(np.float64)
    sale_ytd = df["SALE_EXPENSE"].to_numpy(np.float64); mgmt_ytd = df["MANAGE_EXPENSE"].to_numpy(np.float64)
    op_ytd = df["OPERATE_PROFIT"].to_numpy(np.float64); np_ytd = df["PARENT_NETPROFIT"].to_numpy(np.float64)
    dnp_ytd = df["DEDUCT_PARENT_NETPROFIT"].to_numpy(np.float64); ocf_ytd = df["NETCASH_OPERATE"].to_numpy(np.float64)
    cap_ytd = df["CONSTRUCT_LONG_ASSET"].to_numpy(np.float64)
    cl_bs = df["contract_liab_eff"].to_numpy(np.float64); prep_bs = df["PREPAYMENT"].to_numpy(np.float64)
    inv_bs = df["INVENTORY"].to_numpy(np.float64); fa_bs = df["FIXED_ASSET"].to_numpy(np.float64)
    cip_bs = df["CIP"].to_numpy(np.float64); ar_bs = df["ACCOUNTS_RECE"].to_numpy(np.float64)
    gw_bs = df["GOODWILL"].to_numpy(np.float64); eq_bs = df["TOTAL_PARENT_EQUITY"].to_numpy(np.float64)
    pre_ry, pre_ny = df["rev_yoy"].to_numpy(np.float64), df["np_yoy"].to_numpy(np.float64)
    pre_cly, pre_clq = df["contract_liab_yoy"].to_numpy(np.float64), df["contract_liab_qoq"].to_numpy(np.float64)
    c_arr, yrs, qms, orgs = df["cj"].to_numpy(np.int32), df["yr"].to_numpy(), df["qm"].to_numpy(), df["ORG_TYPE"].to_numpy()
    a_arr = df["avail_idx"].to_numpy(np.int32)
    del df
    gc.collect()

    prev_c = -1; h_ytd, h_q, h_m = {}, {}, {}; gm_hist, stk = [], 0
    for i in range(n):
        c = int(c_arr[i])
        if c != prev_c:
            prev_c = c; h_ytd.clear(); h_q.clear(); h_m.clear(); gm_hist.clear(); stk = 0
        yr, qm = int(yrs[i]), int(qms[i]); is_gen = (orgs[i] == "通用")
        ytd = (rev_ytd[i], cogs_ytd[i], rd_ytd[i], sale_ytd[i], mgmt_ytd[i], op_ytd[i], np_ytd[i], dnp_ytd[i], ocf_ytd[i], cap_ytd[i])
        h_ytd[(yr, qm)] = ytd

        def _fq(k):
            if qm == 1:
                return ytd[k]
            p = h_ytd.get((yr, qm - 1))
            return (ytd[k] - p[k]) if (p is not None and np.isfinite(ytd[k]) and np.isfinite(p[k])) else np.nan

        def _ft(k):
            if qm == 4:
                return ytd[k]
            fy, sq = h_ytd.get((yr - 1, 4)), h_ytd.get((yr - 1, qm))
            if fy is not None and sq is not None and np.isfinite(ytd[k]) and np.isfinite(fy[k]) and np.isfinite(sq[k]):
                return ytd[k] + fy[k] - sq[k]
            return ytd[k] * (4.0 / qm) if np.isfinite(ytd[k]) else np.nan

        rq, cgq, rdq, slq, mgq, opq, npq, dnpq, ocfq, capq = [_fq(k) for k in range(10)]
        rt, cogst, rdt, _, _, _, npt, dnpt, ocft, capt = [_ft(k) for k in range(10)]
        pq = (yr - 1, 4) if qm == 1 else (yr, qm - 1)
        pq2 = (yr - 1, 3) if qm == 1 else ((yr - 1, 4) if qm == 2 else (yr, qm - 2))
        p1, p2, p4 = h_m.get(pq, {}), h_m.get(pq2, {}), h_m.get((yr - 1, qm), {})
        hq1, hq4 = h_q.get(pq), h_q.get((yr - 1, qm))

        gm_q = float(np.clip((rq - cgq) / rq, -0.5, 0.99)) if (is_gen and np.isfinite(rq) and rq > 1e5 and np.isfinite(cgq)) else np.nan
        opm_q = float(np.clip(opq / rq, -1.5, 1.0)) if (np.isfinite(rq) and rq > 1e5 and np.isfinite(opq)) else np.nan
        ryq = _pct(rq, hq4[0]) if hq4 is not None else np.nan
        if np.isnan(ryq) and np.isfinite(pre_ry[i]):
            ryq = float(np.clip(pre_ry[i], -0.95, 5.0))
        dnyq = _sgn(dnpq, hq4[2]) if hq4 is not None else np.nan
        if np.isnan(dnyq) and np.isfinite(pre_ny[i]):
            dnyq = float(np.clip(pre_ny[i], -3.0, 6.0))
        ryt = _pct(rt, p4.get("rt"))
        h_q[(yr, qm)] = (rq, cgq, dnpq, cl_bs[i], prep_bs[i], inv_bs[i], fa_bs[i], cip_bs[i], ar_bs[i], eq_bs[i], rt, capt)

        if is_gen:
            cly = _pct(cl_bs[i], hq4[3], 1e4, -0.95, 8.0) if hq4 else (float(np.clip(pre_cly[i], -0.95, 8.0)) if np.isfinite(pre_cly[i]) else np.nan)
            clq = _pct(cl_bs[i], hq1[3], 1e4, -0.95, 8.0) if hq1 else (float(np.clip(pre_clq[i], -0.95, 8.0)) if np.isfinite(pre_clq[i]) else np.nan)
            cl_r = float(np.clip(cl_bs[i] / rq, 0.0, 5.0)) if (np.isfinite(cl_bs[i]) and np.isfinite(rq) and rq > 1e5) else np.nan
            prpy = _pct(prep_bs[i], hq4[4], 1e4, -0.95, 8.0) if hq4 else np.nan
            invy = _pct(inv_bs[i], hq4[5], 1e4, -0.95, 8.0) if hq4 else np.nan
            inv_rv = float(np.clip(inv_bs[i] / rt, 0.0, 5.0)) if (np.isfinite(inv_bs[i]) and np.isfinite(rt) and rt > 1e5) else np.nan
            cipy = _pct(cip_bs[i], hq4[7], 1e4, -0.95, 8.0) if hq4 else np.nan
            cipq = _pct(cip_bs[i], hq1[7], 1e4, -0.95, 8.0) if hq1 else np.nan
            fay = _pct(fa_bs[i], hq4[6], 1e5, -0.8, 5.0) if hq4 else np.nan
            cip_fa = float(np.clip(cip_bs[i] / fa_bs[i], 0.0, 5.0)) if (np.isfinite(cip_bs[i]) and np.isfinite(fa_bs[i]) and fa_bs[i] > 1e5) else np.nan
            cap_rt = float(np.clip(capt / rt, 0.0, 2.0)) if (np.isfinite(capt) and np.isfinite(rt) and rt > 1e5) else np.nan
            cap_rq = float(np.clip(capq / rq, 0.0, 2.0)) if (np.isfinite(capq) and np.isfinite(rq) and rq > 1e5) else np.nan
            capy = _pct(capt, hq4[11], 1e4, -0.95, 5.0) if hq4 else np.nan
            rd_rt = float(np.clip(rdt / rt, 0.0, 0.8)) if (np.isfinite(rdt) and np.isfinite(rt) and rt > 1e5) else np.nan
            tot_exp_r = float(np.clip(((slq if np.isfinite(slq) else 0.0) + (mgq if np.isfinite(mgq) else 0.0) + (rdq if np.isfinite(rdq) else 0.0)) / rq, 0.0, 1.5)) if (np.isfinite(rq) and rq > 1e5) else np.nan
            gs_d = (gm_q - tot_exp_r) if (np.isfinite(gm_q) and np.isfinite(tot_exp_r)) else np.nan
            ary = _pct(ar_bs[i], hq4[8], 1e4, -0.95, 6.0) if hq4 else np.nan
            gp_ttm = (rt - cogst) if (np.isfinite(rt) and np.isfinite(cogst)) else np.nan
        else:
            cly = clq = cl_r = prpy = invy = inv_rv = cipy = cipq = fay = cip_fa = cap_rt = cap_rq = capy = rd_rt = gs_d = ary = gp_ttm = np.nan

        ocf_ni = float(np.clip(ocft / npt, -5.0, 10.0)) if (np.isfinite(ocft) and np.isfinite(npt) and npt > 1e5) else np.nan
        ocf_rv = float(np.clip(ocft / rt, -1.5, 2.0)) if (np.isfinite(ocft) and np.isfinite(rt) and rt > 1e5) else np.nan
        fcf_y = (ocft - capt) if (np.isfinite(ocft) and np.isfinite(capt)) else np.nan
        fcf_rv = float(np.clip(fcf_y / rt, -2.0, 2.0)) if (np.isfinite(fcf_y) and np.isfinite(rt) and rt > 1e5) else np.nan
        ded_r = float(np.clip(dnpt / npt, -1.0, 2.0)) if (np.isfinite(dnpt) and np.isfinite(npt) and abs(npt) > 1e5) else np.nan
        avg_eq = (0.5 * (eq_bs[i] + hq4[9])) if (hq4 and np.isfinite(eq_bs[i]) and np.isfinite(hq4[9])) else eq_bs[i]
        roe_t = float(np.clip(npt / avg_eq, -1.0, 1.5)) if (np.isfinite(npt) and np.isfinite(avg_eq) and avg_eq > 1e5) else np.nan
        ngw = float(np.clip(-(gw_bs[i] if np.isfinite(gw_bs[i]) else 0.0) / eq_bs[i], -2.0, 0.0)) if (np.isfinite(eq_bs[i]) and eq_bs[i] > 1e5) else np.nan

        gm_qoq = (gm_q - p1["gm"]) if (np.isfinite(gm_q) and np.isfinite(p1.get("gm", np.nan))) else np.nan
        gm_qoq_prev = p1.get("gm_qoq", np.nan)
        gm_qoq_p2 = p2.get("gm_qoq", np.nan)
        if np.isfinite(gm_qoq) and gm_qoq >= 0.005 and np.isfinite(gm_qoq_prev) and gm_qoq_prev < 0.0:
            gm_first_up = 1.0 if (not np.isfinite(gm_qoq_p2) or gm_qoq_p2 <= 0.0) else 0.5
        else:
            gm_first_up = 0.0

        ry_acc = (ryq - p1["ryq"]) if (np.isfinite(ryq) and np.isfinite(p1.get("ryq", np.nan))) else np.nan
        dn_acc = (dnyq - p1["dnyq"]) if (np.isfinite(dnyq) and np.isfinite(p1.get("dnyq", np.nan))) else np.nan
        if np.isfinite(gm_q):
            gm_hist.append(gm_q); gm_w = gm_hist[-8:]
            gm8 = float((gm_q - min(gm_w)) / max(max(gm_w) - min(gm_w), 0.01)) if len(gm_w) >= 4 else np.nan
        else:
            gm8 = np.nan
        if np.isfinite(ry_acc) and np.isfinite(gm_qoq):
            stk = min(stk + 1, 6) if (ry_acc > 0 and gm_qoq > 0) else 0
        dbl_sc = float((1 if (np.isfinite(ry_acc) and ry_acc > 0) else 0) + (1 if (np.isfinite(gm_qoq) and gm_qoq > 0) else 0) + (1 if (np.isfinite(dn_acc) and dn_acc > 0) else 0) + 0.5 * stk)

        res["cl_yoy"][i] = cly; res["cl_qoq"][i] = clq
        res["cl_accel"][i] = (cly - p1["cly"]) if (np.isfinite(cly) and np.isfinite(p1.get("cly", np.nan))) else np.nan
        res["cl_to_rev_q"][i] = cl_r
        res["cl_to_rev_chg_qoq"][i] = (cl_r - p1["cl_r"]) if (np.isfinite(cl_r) and np.isfinite(p1.get("cl_r", np.nan))) else np.nan
        res["cl_to_rev_chg_yoy"][i] = (cl_r - p4["cl_r"]) if (np.isfinite(cl_r) and np.isfinite(p4.get("cl_r", np.nan))) else np.nan
        res["prep_yoy"][i] = prpy; res["inv_yoy"][i] = invy
        res["prep_inv_scissors"][i] = (prpy - invy) if (np.isfinite(prpy) and np.isfinite(invy)) else np.nan
        res["inv_to_rev"][i] = inv_rv
        res["inv_to_rev_chg_yoy"][i] = (inv_rv - p4["inv_rv"]) if (np.isfinite(inv_rv) and np.isfinite(p4.get("inv_rv", np.nan))) else np.nan
        res["cip_yoy"][i] = cipy; res["cip_qoq"][i] = cipq; res["cip_to_fa"][i] = cip_fa; res["fa_yoy"][i] = fay
        if np.isfinite(cip_fa) and np.isfinite(p1.get("cip_fa", np.nan)):
            res["cip_fa_turning"][i] = -(cip_fa - p1["cip_fa"]) if (np.isfinite(fay) and fay > 0.05) else 0.0
        res["capex_to_rev_ttm"][i] = cap_rt; res["capex_to_rev_q"][i] = cap_rq
        res["capex_slope_4q"][i] = (cap_rt - p4["cap_rt"]) if (np.isfinite(cap_rt) and np.isfinite(p4.get("cap_rt", np.nan))) else np.nan
        res["capex_yoy"][i] = capy; res["rd_to_rev_ttm"][i] = rd_rt
        res["rd_to_rev_chg_yoy"][i] = (rd_rt - p4["rd_rt"]) if (np.isfinite(rd_rt) and np.isfinite(p4.get("rd_rt", np.nan))) else np.nan
        res["gm_sga_diff_q"][i] = gs_d
        res["gm_sga_chg_yoy"][i] = (gs_d - p4["gs_d"]) if (np.isfinite(gs_d) and np.isfinite(p4.get("gs_d", np.nan))) else np.nan
        res["gm_q"][i] = gm_q; res["gm_chg_qoq"][i] = gm_qoq; res["gm_chg_qoq_prev"][i] = gm_qoq_prev
        res["gm_chg_yoy"][i] = (gm_q - p4["gm"]) if (np.isfinite(gm_q) and np.isfinite(p4.get("gm", np.nan))) else np.nan
        res["gm_8q_pos"][i] = gm8; res["gm_first_up"][i] = gm_first_up; res["opm_q"][i] = opm_q
        res["opm_chg_qoq"][i] = (opm_q - p1["opm"]) if (np.isfinite(opm_q) and np.isfinite(p1.get("opm", np.nan))) else np.nan
        res["opm_chg_yoy"][i] = (opm_q - p4["opm"]) if (np.isfinite(opm_q) and np.isfinite(p4.get("opm", np.nan))) else np.nan
        res["rev_yoy_q"][i] = ryq; res["rev_accel_qoq"][i] = ry_acc
        res["rev_q_vs_ttm"][i] = (ryq - ryt) if (np.isfinite(ryq) and np.isfinite(ryt)) else np.nan
        res["deduct_np_yoy_q"][i] = dnyq; res["deduct_np_accel_qoq"][i] = dn_acc
        res["np_to_rev_elast"][i] = (dnyq - ryq) if (np.isfinite(dnyq) and np.isfinite(ryq)) else np.nan
        res["dbl_inflect_score"][i] = dbl_sc
        res["ocf_to_ni_ttm"][i] = ocf_ni; res["ocf_to_rev_ttm"][i] = ocf_rv
        res["ocf_to_rev_chg_yoy"][i] = (ocf_rv - p4["ocf_rv"]) if (np.isfinite(ocf_rv) and np.isfinite(p4.get("ocf_rv", np.nan))) else np.nan
        res["fcf_to_rev_ttm"][i] = fcf_rv
        res["fcf_improve_yoy"][i] = (fcf_rv - p4["fcf_rv"]) if (np.isfinite(fcf_rv) and np.isfinite(p4.get("fcf_rv", np.nan))) else np.nan
        res["ar_health_diff"][i] = (ryq - ary) if (np.isfinite(ryq) and np.isfinite(ary)) else np.nan
        res["deduct_ratio"][i] = ded_r; res["roe_ttm"][i] = roe_t
        res["roe_chg_yoy"][i] = (roe_t - p4["roe_t"]) if (np.isfinite(roe_t) and np.isfinite(p4.get("roe_t", np.nan))) else np.nan
        res["neg_goodwill_to_eq"][i] = ngw; res["gp_ttm_yuan"][i] = gp_ttm
        res["fcf_ttm_yuan"][i] = fcf_y
        res["dnp_ttm_yi"][i] = np.float32(dnpt / 1e8) if np.isfinite(dnpt) else np.nan

        h_m[(yr, qm)] = {"rt": rt, "cly": cly, "cl_r": cl_r, "inv_rv": inv_rv, "cip_fa": cip_fa,
                         "cap_rt": cap_rt, "rd_rt": rd_rt, "gs_d": gs_d, "gm": gm_q, "gm_qoq": gm_qoq,
                         "opm": opm_q, "ryq": ryq, "dnyq": dnyq, "ocf_rv": ocf_rv, "fcf_rv": fcf_rv, "roe_t": roe_t}

    del rev_ytd, cogs_ytd, rd_ytd, sale_ytd, mgmt_ytd, op_ytd, np_ytd, dnp_ytd, ocf_ytd, cap_ytd
    del cl_bs, prep_bs, inv_bs, fa_bs, cip_bs, ar_bs, gw_bs, eq_bs, pre_ry, pre_ny, pre_cly, pre_clq, yrs, qms, orgs
    gc.collect()

    brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts, ends = np.concatenate(([0], brk)), np.concatenate((brk, [len(c_arr)]))
    for col in metrics:
        vals = res.pop(col)
        mat = np.full((T_all, N), np.nan, dtype=np.float32)
        for s, e in zip(starts, ends):
            j, ais, vs = int(c_arr[s]), a_arr[s:e], vals[s:e]
            for k in range(len(ais)):
                lo = int(ais[k])
                hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, lo + 220)
                if np.isfinite(vs[k]):
                    mat[lo:hi, j] = vs[k]
        ds.put(f"ts_{col}", sel_rows(mat[i16:], out_idx).copy())
        del mat, vals
    del res, c_arr, a_arr
    gc.collect()
    check_mem("Part2_3StmtStore")


def _stage_store_pm(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Load strictly PIT `prev_year_top50_pit` & `a_fund_holdings_pit` one sliced matrix at a time."""
    print("[S2-P2] Loading PM Top50 (prev_year_top50_pit) & Fund Holdings PIT...", flush=True)
    cutoff, dates_all = ctx["cutoff"], ctx["dates_all"]
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    sw2_e = ds["sw2_e"]
    vocab = ds.get("vocab")
    unk2 = vocab["unk2"]
    n_sw2 = len(vocab["sw2"])
    dl_e = ds["dl_e"]
    post_q_sl = dl_e >= 60
    ht_e = ds["ht_e"]
    del dl_e

    pm = pd.read_parquet(V3_PM_DIR / "top50_pm_quarterly_consensus_2016_2026.parquet")
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["avail"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
    pm = pm[pm["avail"] <= cutoff].copy()
    pm["ai"] = np.searchsorted(dates_all, pm["avail"].to_numpy("<U10"), side="right").astype(np.int32)
    pm["cj"] = pm["stock_code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    pm = pm[(pm["ai"] < T_all) & (pm["cj"] >= 0)].copy()

    q_order = sorted(pm["quarter"].unique())
    q_to_qi = {q: idx for idx, q in enumerate(q_order)}
    pm["qi"] = pm["quarter"].map(q_to_qi).astype(np.int32)
    Q = len(q_order)
    q_hold = np.zeros((Q, N), dtype=np.float32)
    q_wsum = np.zeros((Q, N), dtype=np.float32)
    q_nh = np.zeros((Q, N), dtype=np.float32)
    q_new = np.zeros((Q, N), dtype=np.float32)
    q_wchg = np.zeros((Q, N), dtype=np.float32)
    q_ai = np.full(Q, T_all, dtype=np.int32)

    for r in pm.itertuples(index=False):
        qi, j = int(r.qi), int(r.cj)
        q_hold[qi, j] = float(r.n_top_pm_hold)
        q_wsum[qi, j] = float(r.sum_nav_weight)
        q_nh[qi, j] = float(r.n_top_pm_new_or_heavy_add)
        q_new[qi, j] = float(r.n_top_pm_new_entry)
        q_wchg[qi, j] = float(r.sum_weight_chg_pp)
        q_ai[qi] = min(q_ai[qi], int(r.ai))

    q_hold_p1 = np.vstack([np.zeros((1, N), dtype=np.float32), q_hold[:-1]]) if Q > 0 else q_hold
    q_wsum_p1 = np.vstack([np.zeros((1, N), dtype=np.float32), q_wsum[:-1]]) if Q > 0 else q_wsum
    q_peak4 = pd.DataFrame(q_hold).rolling(4, min_periods=1).max().to_numpy(np.float32) if Q > 0 else q_hold
    valid_q = np.flatnonzero(q_ai < T_all)

    def _bcast_q(qm: np.ndarray) -> np.ndarray:
        mat = np.full((T_ev, N), np.nan, dtype=np.float32)
        for idx_pos, qi in enumerate(valid_q):
            lo = int(q_ai[qi])
            nxt = int(q_ai[valid_q[idx_pos + 1]]) if idx_pos + 1 < len(valid_q) else T_all
            hi = min(nxt, lo + 140)
            if hi <= i16:
                continue
            mat[max(0, lo - i16):hi - i16] = qm[qi][None, :]
        out = sel_rows(mat, out_idx).copy()
        del mat
        return out

    pm_hold = _bcast_q(q_hold)
    pm_hold_p1 = _bcast_q(q_hold_p1)
    pm_wchg = _bcast_q(q_wchg)
    ds.put("pm_hold", pm_hold)
    ds.put("pm_hold_p1", pm_hold_p1)
    ds.put("pm_wchg", pm_wchg)
    ds.put("pm_wsum", _bcast_q(q_wsum))
    ds.put("pm_nh", _bcast_q(q_nh))
    ds.put("pm_new", _bcast_q(q_new))
    ds.put("pm_trim", _bcast_q(np.maximum(q_peak4 - q_hold, 0.0)))
    ds.put("pm_cnt_chg1q", _bcast_q(q_hold - q_hold_p1))
    ds.put("pm_w_chg1q", _bcast_q(q_wsum - q_wsum_p1))

    # SW2-level PM totals & exodus (computed cleanly on M rows — zero temporal op!)
    M = len(ht_e)
    sw2_pm_tot = np.full((M, N), np.nan, dtype=np.float32)
    sw2_pm_prev = np.full((M, N), np.nan, dtype=np.float32)
    sw2_pm_wchg = np.full((M, N), np.nan, dtype=np.float32)
    for t in range(M):
        if not np.isfinite(pm_hold[t, 0]):
            continue
        g = sw2_e[t]
        ok = (g != unk2) & (g >= 0) & ht_e[t]
        if not ok.any():
            continue
        gi = g[ok].astype(np.int32)
        s_cur = np.bincount(gi, weights=np.nan_to_num(pm_hold[t, ok], 0.0), minlength=n_sw2)
        s_prv = np.bincount(gi, weights=np.nan_to_num(pm_hold_p1[t, ok], 0.0), minlength=n_sw2)
        s_wc = np.bincount(gi, weights=np.nan_to_num(pm_wchg[t, ok], 0.0), minlength=n_sw2)
        sc = np.clip(g, 0, n_sw2 - 1)
        sw2_pm_tot[t] = np.where(g != unk2, s_cur[sc], np.nan)
        sw2_pm_prev[t] = np.where(g != unk2, s_prv[sc], np.nan)
        sw2_pm_wchg[t] = np.where(g != unk2, s_wc[sc], np.nan)
    ds.put("sw2_pm_tot", sw2_pm_tot)
    ds.put("sw2_pm_prev", sw2_pm_prev)
    ds.put("sw2_pm_wchg", sw2_pm_wchg)
    del pm, q_hold, q_wsum, q_nh, q_new, q_wchg, q_hold_p1, q_wsum_p1, q_peak4
    del pm_hold, pm_hold_p1, pm_wchg, sw2_pm_tot, sw2_pm_prev, sw2_pm_wchg, sw2_e, ht_e
    gc.collect()

    # 2) All-market mutual fund holdings (`a_fund_holdings_pit_2015_2026.parquet`)
    quarters = [f"{y}-{md}" for y in range(2014, 2027) for md in ("03-31", "06-30", "09-30", "12-31") if "2014-12-31" <= f"{y}-{md}" <= "2026-09-30"]
    qmap = {q: i for i, q in enumerate(quarters)}
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_pct_float", "prev_q_fund_cnt", "fund_cnt_qoq", "prev_yoy_fund_cnt", "fund_cnt_yoy", "hold_pct_float_yoy"],
    )
    fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
    fh = fh[fh["pit_avail_date"] <= cutoff].copy()
    fh["_qi"] = fh["report_date"].map(qmap).fillna(-1).astype(np.int32)
    fh = fh[fh["_qi"] >= 0].sort_values(["code", "_qi"]).reset_index(drop=True)
    fh["fc_yoy_lchg"] = np.log((fh["fund_cnt"].clip(lower=0) + 5.0) / (fh["prev_yoy_fund_cnt"].clip(lower=0) + 5.0))
    fh["ai"] = np.searchsorted(dates_all, fh["pit_avail_date"].to_numpy("<U10"), side="right").astype(np.int32)
    fh["cj"] = fh["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    fh = fh[(fh["ai"] < T_all) & (fh["cj"] >= 0)].sort_values(["cj", "ai", "report_date"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)

    c_arr, a_arr = fh["cj"].to_numpy(np.int32), fh["ai"].to_numpy(np.int32)
    brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts, ends = np.concatenate(([0], brk)), np.concatenate((brk, [len(c_arr)]))

    def _fill_fh(col, fill0=True, max_stale=220):
        vals = fh[col].to_numpy(np.float32)
        m = np.full((T_all, N), 0.0 if fill0 else np.nan, dtype=np.float32)
        for s, e in zip(starts, ends):
            j, ais, vs = int(c_arr[s]), a_arr[s:e], vals[s:e]
            for k in range(len(ais)):
                hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, int(ais[k]) + max_stale)
                if np.isfinite(vs[k]):
                    m[int(ais[k]):hi, j] = vs[k]
        sub = sel_rows(m[i16:], out_idx).copy()
        del m
        return np.where(post_q_sl, sub, np.nan).astype(np.float32)

    for col, nm, fill0 in [
        ("fund_cnt", "fh_cnt", True),
        ("hold_pct_float", "fh_hp", True),
        ("prev_q_fund_cnt", "fh_prev_q_cnt", True),
        ("fund_cnt_qoq", "fh_cnt_qoq", True),
        ("prev_yoy_fund_cnt", "fh_prev_yoy_cnt", True),
        ("fund_cnt_yoy", "fh_cnt_yoy", True),
        ("hold_pct_float_yoy", "fh_hp_yoy", True),
        ("fc_yoy_lchg", "fh_yoy_lchg", True),
    ]:
        ds.put(nm, _fill_fh(col, fill0))

    sa = fh[fh["report_date"].str.endswith(("-06-30", "-12-31"))].sort_values(["cj", "ai", "report_date"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)
    del fh
    sa["sa_cnt_lchg"] = np.log((sa["fund_cnt"].clip(lower=0) + 5.0) / (sa.groupby("cj")["fund_cnt"].shift(1).fillna(0.0).clip(lower=0) + 5.0))
    sa["sa_hp_chg"] = sa["hold_pct_float"] - sa.groupby("cj")["hold_pct_float"].shift(1).fillna(0.0)
    sa["sa_hp_chg_prev"] = sa.groupby("cj")["sa_hp_chg"].shift(1).fillna(0.0)
    sa["sa_hp_accel"] = sa["sa_hp_chg"] - sa["sa_hp_chg_prev"]
    sa["sa_hp_peak2y"] = sa.groupby("cj")["hold_pct_float"].transform(lambda s: s.rolling(4, min_periods=1).max())
    sa["sa_trimmed"] = np.maximum(sa["sa_hp_peak2y"] - sa["hold_pct_float"], 0.0)

    sa_c, sa_a = sa["cj"].to_numpy(np.int32), sa["ai"].to_numpy(np.int32)
    sb = np.flatnonzero(sa_c[1:] != sa_c[:-1]) + 1
    s_st, s_en = np.concatenate(([0], sb)), np.concatenate((sb, [len(sa_c)]))

    def _fill_sa(col):
        vals = sa[col].to_numpy(np.float32)
        m = np.full((T_all, N), 0.0, dtype=np.float32)
        for s, e in zip(s_st, s_en):
            j, ais, vs = int(sa_c[s]), sa_a[s:e], vals[s:e]
            for k in range(len(ais)):
                hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, int(ais[k]) + 320)
                if np.isfinite(vs[k]):
                    m[int(ais[k]):hi, j] = vs[k]
        sub = sel_rows(m[i16:], out_idx).copy()
        del m
        return np.where(post_q_sl, sub, np.nan).astype(np.float32)

    for col, nm in [
        ("fund_cnt", "sa_cnt"),
        ("hold_pct_float", "sa_hp"),
        ("sa_cnt_lchg", "sa_cnt_lchg"),
        ("sa_hp_chg", "sa_hp_chg"),
        ("sa_hp_accel", "sa_hp_accel"),
        ("sa_trimmed", "sa_trimmed"),
    ]:
        ds.put(nm, _fill_sa(col))
    del sa
    gc.collect()
    check_mem("Part2_PMFundStore")


def _build_domain3(ctx: dict, collector: FactorCollector, ds: DiskArrayStore) -> None:
    """Domain 3: Anti-Lagging Old-King Trap (S3_D5) & Regime-Switching New Faces (74 factors)."""
    print("[S2-P2] Building Domain 3 (AntiLagging_OldKing_NewFace, 74 factors)...", flush=True)
    trad_e = ds["trad_e"]
    ht_e = ds["ht_e"]

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    def _emit_d3(nm: str, mat: np.ndarray, gran: str = "continuous") -> None:
        collector.add(nm, "D3_AntiLagging_OldKing_NewFace", _m(mat), granularity=gran)

    # --- Compute trap components sequentially using ds (max_ram_items=2) to keep peak RAM tiny ---
    ac_e = ds["ac_e"]
    above_ma60 = (ac_e > ds["ma60_e"]).astype(np.float32)
    below_ma60 = (ac_e < ds["ma60_e"]).astype(np.float32)
    above_ma120 = (ac_e > ds["ma120_e"]).astype(np.float32)
    below_ma120 = (ac_e < ds["ma120_e"]).astype(np.float32)
    ma20_lt_60 = (ds["ma20_e"] < ds["ma60_e"]).astype(np.float32)
    del ac_e
    ds._lru.clear()

    ret_250 = ds["ret_250"]
    max_r60_p250 = ds["max_r60_p250"]
    ret_20 = ds["ret_20"]
    pos_250 = ds["pos_250"]
    old_stagnate = (((np.nan_to_num(ret_250, 0.0) >= 0.80) | (np.nan_to_num(max_r60_p250, 0.0) >= 0.90)) & (np.nan_to_num(ret_20, 0.0) <= 0.02) & (np.nan_to_num(pos_250, 0.0) >= 0.55)).astype(np.float32)
    _emit_d3("d3_anti_max_r60_p250", -max_r60_p250)
    _emit_d3("d3_anti_old_king_stagnate", -old_stagnate, "binary")
    _emit_d3("d3_anti_ret250_x_stagnate", -np.maximum(np.nan_to_num(ret_250, 0.0) - 0.5, 0.0) * (np.nan_to_num(ret_20, 0.0) < 0.02).astype(np.float32))
    _emit_d3("d3_anti_high_pos_neg_r20", -(np.nan_to_num(pos_250, 0.0) >= 0.70).astype(np.float32) * np.maximum(-np.nan_to_num(ret_20, 0.0), 0.0))
    old_ma60_brk = ((np.nan_to_num(ret_250, 0.0) >= 0.60) & (below_ma60 > 0) & (np.nan_to_num(ds["rk_r60"], 0.5) <= 0.40)).astype(np.float32)
    _emit_d3("d3_anti_old_king_ma60_brk", -old_ma60_brk, "binary")
    del max_r60_p250, pos_250
    ds._lru.clear()

    np_yoy = ds["ts_deduct_np_yoy_q"]
    gm_qoq = ds["ts_gm_chg_qoq"]
    lag_boom_gm_roll = ((np.nan_to_num(np_yoy, 0.0) >= 0.30) & (np.nan_to_num(gm_qoq, 0.0) <= -0.015)).astype(np.float32)
    _emit_d3("d3_anti_lag_boom_gm_roll", -lag_boom_gm_roll, "binary")
    _emit_d3("d3_anti_lag_boom_2q_gm", -((lag_boom_gm_roll > 0) & (np.nan_to_num(ds["ts_gm_chg_qoq_prev"], 0.0) <= 0.0)).astype(np.float32), "binary")
    np_acc = ds["ts_deduct_np_accel_qoq"]
    _emit_d3("d3_anti_lag_boom_np_decel", -((np.nan_to_num(np_yoy, 0.0) >= 0.30) & (np.nan_to_num(np_acc, 0.0) <= -0.15)).astype(np.float32), "binary")
    _emit_d3("d3_anti_lag_yoy_trap_score", -np.clip(np.nan_to_num(np_yoy, 0.0), 0.0, 3.0) * (np.nan_to_num(np_acc, 0.0) < -0.10).astype(np.float32) * (np.nan_to_num(gm_qoq, 0.0) < 0.0).astype(np.float32))
    ma60_brk_eps_boom = ((below_ma60 > 0) & (ma20_lt_60 > 0) & (np.nan_to_num(ds["rk_r60"], 0.5) <= 0.35) & (np.nan_to_num(np_yoy, 0.0) >= 0.20)).astype(np.float32)
    _emit_d3("d3_anti_ma60_brk_eps_boom", -ma60_brk_eps_boom, "binary")
    del np_acc, ma20_lt_60
    ds._lru.clear()

    pe_pit = ds["pe_pit"]
    roe = ds["ts_roe_ttm"]
    low_pe_hi_roe_peak = ((pe_pit > 0.0) & (pe_pit <= 16.0) & (np.nan_to_num(roe, 0.0) >= 0.16) & (np.nan_to_num(gm_qoq, 0.0) < 0.0)).astype(np.float32)
    _emit_d3("d3_anti_low_pe_hi_roe_peak", -low_pe_hi_roe_peak, "binary")
    _emit_d3("d3_anti_pe_trap_score", np.where((pe_pit > 0) & (pe_pit <= 15.0) & (np.nan_to_num(gm_qoq, 0.0) < -0.005), -np.nan_to_num(roe, 0.0), 0.0).astype(np.float32))
    del pe_pit, roe
    lag_ret_250_60 = ds["lag_ret_250_60"]
    ret_60 = ds["ret_60"]
    _emit_d3("d3_anti_lag_ret250_60", -lag_ret_250_60)
    _emit_d3("d3_anti_low_pe_hi_roe_stag", -((low_pe_hi_roe_peak > 0) & (np.nan_to_num(lag_ret_250_60, 0.0) >= 0.35) & (np.nan_to_num(ret_60, 0.0) <= 0.0)).astype(np.float32), "binary")
    _emit_d3("d3_anti_inv_pile_weak", -(np.clip(np.nan_to_num(ds["ts_inv_to_rev_chg_yoy"], 0.0), 0.0, 0.5) * (np.nan_to_num(ret_60, 0.0) < 0.0).astype(np.float32)))
    del ret_60
    cap_rt = ds["ts_capex_to_rev_ttm"]
    _emit_d3("d3_anti_capex_cliff", -((np.nan_to_num(cap_rt, 0.0) >= 0.10) & (np.nan_to_num(ds["ts_capex_yoy"], 0.0) <= -0.10) & (np.nan_to_num(ds["ts_gm_chg_yoy"], 0.0) <= -0.01)).astype(np.float32), "binary")
    ds._lru.clear()

    pm_h = ds["pm_hold"]
    pm_ge6 = (np.nan_to_num(pm_h, 0.0) >= 6.0).astype(np.float32)
    _emit_d3("d3_anti_pm_crowd_ge6", -pm_ge6, "binary")
    _emit_d3("d3_anti_pm_crowd_ge11", -(np.nan_to_num(pm_h, 0.0) >= 11.0).astype(np.float32), "binary")
    _emit_d3("d3_anti_pm_hold_excess_log", -np.log1p(np.maximum(np.nan_to_num(pm_h, 0.0) - 5.0, 0.0)))
    _emit_d3("d3_anti_pm_crowd_w30", -(np.nan_to_num(ds["pm_wsum"], 0.0) >= 30.0).astype(np.float32), "binary")
    _emit_d3("d3_anti_pm_crowd_gm_decel", -pm_ge6 * (np.nan_to_num(gm_qoq, 0.0) < -0.01).astype(np.float32), "binary")
    _emit_d3("d3_anti_pv_graveyard_4lock", -((pm_ge6 > 0) & (np.nan_to_num(np_yoy, 0.0) >= 0.25) & (np.nan_to_num(gm_qoq, 0.0) < 0.0) & (below_ma60 > 0)).astype(np.float32), "binary")
    _emit_d3("d3_anti_below_ma60_crowd", -below_ma60 * pm_ge6, "binary")
    _emit_d3("d3_anti_below_ma120_crowd", -below_ma120 * pm_ge6, "binary")
    _emit_d3("d3_anti_capex_peak_x_pm", -np.clip(np.nan_to_num(cap_rt, 0.0) - 0.08, 0.0, 0.5) * pm_ge6)
    del np_yoy, below_ma60, below_ma120, cap_rt

    pm_wc = ds["pm_wchg"]
    pm_crowd_exit = ((np.nan_to_num(pm_h, 0.0) >= 6.0) & (np.nan_to_num(pm_wc, 0.0) < -1.0)).astype(np.float32)
    _emit_d3("d3_anti_pm_crowd_exit", -pm_crowd_exit, "binary")
    _emit_d3("d3_anti_pm_wchg_neg_crowd", np.minimum(np.nan_to_num(pm_wc, 0.0), 0.0) * pm_ge6)
    del pm_wc

    fh_hp = ds["fh_hp"]
    _emit_d3("d3_anti_fund_hp_ge18", -np.maximum(np.nan_to_num(fh_hp, 0.0) - 18.0, 0.0))
    _emit_d3("d3_anti_pm_overhang", -((np.nan_to_num(fh_hp, 0.0) >= 12.0) & (np.nan_to_num(ds["sa_hp_chg"], 0.0) < 0.0) & (np.nan_to_num(pm_h, 0.0) < np.nan_to_num(ds["pm_hold_p1"], 0.0))).astype(np.float32), "binary")
    ds._lru.clear()

    sw2_pm = ds["sw2_pm_tot"]
    sw2_pm_p = ds["sw2_pm_prev"]
    sw2_pm_wc = ds["sw2_pm_wchg"]
    sw2_exodus = ((np.nan_to_num(sw2_pm_p, 0.0) >= 8.0) & (np.nan_to_num(sw2_pm, 0.0) / np.maximum(sw2_pm_p, 1.0) <= 0.65) & (np.nan_to_num(sw2_pm_wc, 0.0) < 0.0)).astype(np.float32)
    _emit_d3("d3_anti_sw2_pm_exodus", -sw2_exodus, "binary")
    _emit_d3("d3_anti_sw2_pm_shrinking", np.where(np.nan_to_num(sw2_pm_p, 0.0) >= 5.0, np.clip(np.nan_to_num(sw2_pm, 0.0) / np.maximum(sw2_pm_p, 1.0) - 1.0, -0.8, 1.0), 0.0).astype(np.float32))
    del sw2_pm, sw2_pm_p
    ds._lru.clear()

    old_king_trap_score = (
        old_stagnate + old_ma60_brk + lag_boom_gm_roll + low_pe_hi_roe_peak
        + pm_ge6 + 1.5 * pm_crowd_exit + 1.5 * sw2_exodus + ma60_brk_eps_boom
    ).astype(np.float32)
    del old_stagnate, old_ma60_brk, lag_boom_gm_roll, low_pe_hi_roe_peak, pm_ge6, pm_crowd_exit, sw2_exodus, ma60_brk_eps_boom

    _emit_d3("d3_anti_old_king_composite", -old_king_trap_score)
    pos_250_pre60 = ds["pos_250_pre60"]
    _emit_d3("d3_anti_pos250_pre60", 1.0 - pos_250_pre60)
    clean_no_trap = (old_king_trap_score == 0.0).astype(np.float32)
    rk_r20 = ds["rk_r20"]
    rk_spk5_60 = ds["rk_spk5_60"]
    _emit_d3("d3_anti_clean_no_trap_bin", clean_no_trap, "binary")
    _emit_d3("d3_anti_clean_x_rk20", clean_no_trap * rk_r20)
    _emit_d3("d3_anti_clean_x_spk", clean_no_trap * rk_spk5_60)
    _emit_d3("d3_anti_clean_x_r60", clean_no_trap * ds["rk_r60"])
    gc.collect()

    # --- C. Regime-Switching New Faces (37 factors -> total 74) ---
    low_base_1y = (np.nan_to_num(pos_250_pre60, 0.5) <= 0.45).astype(np.float32)
    sweet_low_base = np.exp(-0.5 * ((np.nan_to_num(pos_250_pre60, 0.5) - 0.25) / 0.18) ** 2).astype(np.float32)
    del pos_250_pre60
    non_crowded = ((np.nan_to_num(pm_h, 0.0) <= 5.0) & (np.nan_to_num(fh_hp, 0.0) < 10.0)).astype(np.float32)
    rev_acc = ds["ts_rev_accel_qoq"]
    cl_yoy = ds["ts_cl_yoy"]
    fund_inflect = ((np.nan_to_num(gm_qoq, -1.0) > 0.0) | (np.nan_to_num(rev_acc, -1.0) > 0.0) | (np.nan_to_num(cl_yoy, -1.0) > 0.15)).astype(np.float32)
    spk5_60 = ds["spk5_60_e"]
    reclaim_ma60 = ds["reclaim_ma60"]
    reclaim_ma120 = ds["reclaim_ma120"]

    nf_break = low_base_1y * np.clip(np.nan_to_num(spk5_60, 0.0), 0.5, 4.0) * np.clip(np.nan_to_num(ret_20, 0.0), -0.1, 0.5) * above_ma60
    nf_reclaim = low_base_1y * (reclaim_ma60 + reclaim_ma120) * rk_spk5_60
    nf_inflect_combo = sweet_low_base * non_crowded * fund_inflect * rk_spk5_60 * (np.nan_to_num(ret_20, 0.0) > 0.0).astype(np.float32)
    rk_nf = cs_rank_pct(nf_inflect_combo, trad_e)
    rk_anti = cs_rank_pct(-old_king_trap_score, trad_e)

    _emit_d3("d3_nf_low_base_1y", low_base_1y, "binary")
    _emit_d3("d3_nf_sweet_low_base", sweet_low_base)
    _emit_d3("d3_nf_non_crowded", non_crowded, "binary")
    _emit_d3("d3_nf_reclaim_ma60", reclaim_ma60, "binary")
    _emit_d3("d3_nf_reclaim_ma120", reclaim_ma120, "binary")
    _emit_d3("d3_nf_reclaim_x_vol", (reclaim_ma60 + reclaim_ma120) * rk_spk5_60)
    _emit_d3("d3_nf_low_base_x_r20", low_base_1y * np.clip(np.nan_to_num(ret_20, 0.0), -0.2, 0.6))
    _emit_d3("d3_nf_low_base_x_spk60", low_base_1y * rk_spk5_60)
    _emit_d3("d3_nf_breakout_core", nf_break)
    _emit_d3("d3_nf_reclaim_core", nf_reclaim)
    _emit_d3("d3_nf_low_crowd_x_vol_break", non_crowded * (np.nan_to_num(spk5_60, 0.0) >= 1.35).astype(np.float32) * rk_r20)
    _emit_d3("d3_nf_low_base_x_fund_inflect", sweet_low_base * fund_inflect)
    _emit_d3("d3_nf_inflect_vol_combo", nf_inflect_combo)
    del nf_break, nf_reclaim, nf_inflect_combo, spk5_60, reclaim_ma60, reclaim_ma120, fund_inflect

    _emit_d3("d3_nf_low_base_x_cl_yoy", sweet_low_base * cs_rank_pct(cl_yoy, trad_e))
    _emit_d3("d3_nf_low_base_x_gm_qoq", sweet_low_base * cs_rank_pct(gm_qoq, trad_e))
    _emit_d3("d3_nf_low_base_x_rev_acc", sweet_low_base * cs_rank_pct(rev_acc, trad_e))
    _emit_d3("d3_nf_low_base_x_np_acc", sweet_low_base * cs_rank_pct(ds["ts_deduct_np_accel_qoq"], trad_e))
    _emit_d3("d3_nf_low_base_x_rd", sweet_low_base * cs_rank_pct(ds["ts_rd_to_rev_ttm"], trad_e))
    _emit_d3("d3_nf_low_base_x_capex", sweet_low_base * cs_rank_pct(ds["ts_capex_to_rev_ttm"], trad_e))
    _emit_d3("d3_nf_non_crowd_x_gm_up", non_crowded * ds["ts_gm_first_up"], "binary")
    _emit_d3("d3_nf_non_crowd_x_dbl_inflect", non_crowded * cs_rank_pct(ds["ts_dbl_inflect_score"], trad_e))
    _emit_d3("d3_nf_fresh_turn_ma60", ((low_base_1y > 0) & (above_ma60 > 0) & (np.nan_to_num(ret_20, 0.0) > 0.04) & (np.nan_to_num(ret_250, 0.0) < 0.25)).astype(np.float32), "binary")
    _emit_d3("d3_nf_fresh_turn_ma120", ((low_base_1y > 0) & (above_ma120 > 0) & (np.nan_to_num(ret_20, 0.0) > 0.04) & (np.nan_to_num(ret_250, 0.0) < 0.25)).astype(np.float32), "binary")
    del above_ma60, above_ma120, low_base_1y, ret_250

    _emit_d3("d3_nf_anti_lag_spread", rk_nf * rk_anti)
    _emit_d3("d3_nf_minus_old_king_rk", rk_nf - cs_rank_pct(old_king_trap_score, trad_e))
    _emit_d3("d3_nf_low_base_x_anti_trap", sweet_low_base * clean_no_trap * rk_r20)
    _emit_d3("d3_nf_early_pm_x_low_base", ((pm_h >= 1.0) & (pm_h <= 4.0)).astype(np.float32) * sweet_low_base)
    _emit_d3("d3_nf_fund_low_x_low_base", ((fh_hp > 0.0) & (fh_hp <= 8.0)).astype(np.float32) * sweet_low_base * rk_spk5_60)
    del pm_h, fh_hp, sweet_low_base, non_crowded

    anti_w = 1.0 - np.clip(old_king_trap_score / 3.0, 0.0, 1.0)
    _emit_d3("d3_nf_anti_trap_x_r20_rk", anti_w * rk_r20)
    _emit_d3("d3_nf_anti_trap_x_rev_acc", anti_w * cs_rank_pct(rev_acc, trad_e))
    _emit_d3("d3_nf_anti_trap_x_cl_yoy", anti_w * cs_rank_pct(cl_yoy, trad_e))
    _emit_d3("d3_nf_anti_trap_x_gm_qoq", anti_w * cs_rank_pct(gm_qoq, trad_e))
    del anti_w, rev_acc, cl_yoy, gm_qoq

    _emit_d3("d3_nf_clean_shift_score", 0.4 * rk_anti + 0.3 * rk_nf + 0.3 * cs_rank_pct(ret_20 - np.nan_to_num(lag_ret_250_60, 0.0) * 0.2, trad_e))
    _emit_d3("d3_nf_mom_rot_20_vs_250", np.clip(np.nan_to_num(ret_20, 0.0), -0.3, 0.6) - 0.15 * np.clip(np.nan_to_num(lag_ret_250_60, 0.0), -0.5, 2.5))
    rk_lag250 = cs_rank_pct(lag_ret_250_60, trad_e)
    _emit_d3("d3_nf_mom_rot_rk_diff", rk_r20 - rk_lag250)
    _emit_d3("d3_nf_clean_mom_rot", clean_no_trap * (rk_r20 - 0.5 * rk_lag250))
    _emit_d3("d3_nf_sw2_clean_lead", (np.nan_to_num(sw2_pm_wc, 0.0) >= 0.0).astype(np.float32) * rk_nf)

    del old_king_trap_score, clean_no_trap, ret_20, lag_ret_250_60, rk_r20, rk_spk5_60, rk_nf, rk_anti, rk_lag250, sw2_pm_wc
    ds._lru.clear(); gc.collect()
    check_mem("Part2_Domain3")


def _build_domain4(ctx: dict, collector: FactorCollector, ds: DiskArrayStore) -> None:
    """Domain 4: E_DUAL Dual-Engine PM Aesthetic & 0.5-4y Sub-New Light-Chip Inflections (74 factors)."""
    print("[S2-P2] Building Domain 4 (DualEngine_PM_SubNew_Chip, 74 factors)...", flush=True)
    trad_e = ds["trad_e"]
    ht_e = ds["ht_e"]
    sw2_e = ds["sw2_e"]
    unk2 = ds.get("vocab")["unk2"]

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    def _emit_d4(nm: str, mat: np.ndarray, gran: str = "continuous") -> None:
        collector.add(nm, "D4_DualEngine_PM_SubNew_Chip", _m(mat), granularity=gran)

    pe_pit = ds["pe_pit"]
    val_pe35 = ((pe_pit > 0.0) & (pe_pit <= 35.0)).astype(np.float32)
    val_pe45 = ((pe_pit > 0.0) & (pe_pit <= 45.0)).astype(np.float32)
    del pe_pit
    gm_qoq = ds["ts_gm_chg_qoq"]
    rev_acc = ds["ts_rev_accel_qoq"]
    fund_inf_or = ((np.nan_to_num(rev_acc, -1.0) > 0.0) | (np.nan_to_num(gm_qoq, -1.0) > 0.0)).astype(np.float32)
    fund_inf_both = ((np.nan_to_num(rev_acc, -1.0) > 0.0) & (np.nan_to_num(gm_qoq, -1.0) > 0.0)).astype(np.float32)
    ret_60 = ds["ret_60"]
    non_chase_35 = (np.nan_to_num(ret_60, 0.0) <= 0.35).astype(np.float32)
    sweet_r60 = np.exp(-0.5 * ((np.nan_to_num(ret_60, 0.0) - 0.15) / 0.18) ** 2).astype(np.float32)
    del ret_60

    # 1) prev_year_top50_pit early 1-5 vs >=6-10 crowding penalty (22 factors)
    pm_h = ds["pm_hold"]
    pm_p1 = ds["pm_hold_p1"]
    pm_nh = ds["pm_nh"]
    pm_bell_3 = np.where(pm_h >= 1.0, np.exp(-0.5 * ((pm_h - 3.0) / 2.2) ** 2) - 0.35 * np.maximum(pm_h - 6.0, 0.0) / 10.0, 0.0).astype(np.float32)
    _emit_d4("d4_pm_sweet_1_5", ((pm_h >= 1.0) & (pm_h <= 5.0)).astype(np.float32), "binary")
    _emit_d4("d4_pm_sweet_3_5", ((pm_h >= 3.0) & (pm_h <= 5.0)).astype(np.float32), "binary")
    _emit_d4("d4_pm_early_new", ((pm_p1 <= 2.0) & (pm_h >= 1.0) & (pm_h <= 5.0) & (pm_nh >= 1.0)).astype(np.float32), "binary")
    _emit_d4("d4_pm_anti_crowd_bell", pm_bell_3)
    _emit_d4("d4_pm_crowd_penalty_ge6", np.where(pm_h >= 6.0, -np.log1p(pm_h - 5.0), 0.0).astype(np.float32))
    _emit_d4("d4_pm_nh_ratio", np.where(pm_h > 0, pm_nh / np.maximum(pm_h, 1.0), 0.0).astype(np.float32))

    e1_exact = ((pm_p1 <= 2.0) & (pm_h >= 1.0) & (pm_h <= 6.0) & (val_pe35 > 0) & (fund_inf_or > 0) & (non_chase_35 > 0)).astype(np.float32)
    e1_soft = pm_bell_3 * np.clip(pm_nh + 0.5, 0.0, 5.0) * (0.5 + 0.5 * val_pe45) * (0.5 + 0.5 * fund_inf_or) * sweet_r60
    del pm_p1, pm_nh, val_pe45, non_chase_35

    pm_w = ds["pm_wsum"]
    _emit_d4("d4_pm_weight_sweet_bell", np.where(pm_w > 0.0, np.exp(-0.5 * ((pm_w - 15.0) / 12.0) ** 2) - 0.3 * np.maximum(pm_w - 30.0, 0.0) / 30.0, 0.0).astype(np.float32))
    del pm_w
    _emit_d4("d4_pm_new_cnt", ds["pm_new"], "discrete")
    _emit_d4("d4_pm_cnt_chg_1q", ds["pm_cnt_chg1q"])
    _emit_d4("d4_pm_wchg_pp", ds["pm_wchg"])
    _emit_d4("d4_pm_w_chg_1q", ds["pm_w_chg1q"])
    _emit_d4("d4_pm_trimmed_peak4", ds["pm_trim"])
    _emit_d4("d4_pm_early_x_sweet_r60", pm_bell_3 * sweet_r60)
    _emit_d4("d4_pm_early_x_gm_up", pm_bell_3 * cs_rank_pct(gm_qoq, trad_e))
    _emit_d4("d4_pm_early_x_rev_acc", pm_bell_3 * cs_rank_pct(rev_acc, trad_e))
    _emit_d4("d4_pm_early_x_cl_yoy", pm_bell_3 * cs_rank_pct(ds["ts_cl_yoy"], trad_e))
    _emit_d4("d4_pm_early_x_sw2_rk", within_sw_rank_pct(pm_bell_3, sw2_e, trad_e, unk2, 4))
    _emit_d4("d4_edual_e1_exact", e1_exact, "binary")
    _emit_d4("d4_edual_e1_soft", e1_soft)
    tmv_e = ds["tmv_e"]
    _emit_d4("d4_edual_e1_midcap_100_800", pm_bell_3 * ((tmv_e >= 100.0) & (tmv_e <= 800.0)).astype(np.float32) * sweet_r60)
    del tmv_e
    _emit_d4("d4_edual_e1_x_pe35", pm_bell_3 * val_pe35 * (0.5 + 0.5 * fund_inf_or))
    _emit_d4("d4_edual_e1_x_dbl_inf", pm_bell_3 * cs_rank_pct(ds["ts_dbl_inflect_score"], trad_e))
    ds._lru.clear(); gc.collect()

    # 2) All-market mutual fund low-base ramp & semi-annual / YoY chip (28 factors)
    fh_hp = ds["fh_hp"]
    fh_prev_q = ds["fh_prev_q_cnt"]
    fh_qoq = ds["fh_cnt_qoq"]
    e2_ramp_bin = ((fh_hp <= 12.0) & (fh_prev_q <= 15.0) & (fh_qoq >= 8.0)).astype(np.float32)
    e2_ramp_yoy = ((fh_hp <= 12.0) & (fh_prev_q <= 15.0) & (fh_qoq >= 8.0) & (ds["fh_cnt_yoy"] > 0.0)).astype(np.float32)
    ret_60_now = ds["ret_60"]
    e2_exact = ((e2_ramp_bin > 0) & (val_pe35 > 0) & (fund_inf_both > 0) & (np.nan_to_num(ret_60_now, -1.0) >= 0.0) & (np.nan_to_num(ret_60_now, 1.0) <= 0.30)).astype(np.float32)
    del ret_60_now
    e2_soft = ((fh_hp <= 12.0) & (fh_prev_q <= 20.0) & (fh_qoq >= 4.0)).astype(np.float32) * np.log1p(np.maximum(fh_qoq, 0.0)) * (0.5 + 0.5 * fund_inf_or) * sweet_r60
    edual_comb_soft = (0.5 * cs_rank_pct(e1_soft, trad_e) + 0.5 * cs_rank_pct(e2_soft, trad_e)).astype(np.float32)
    del fh_prev_q, e1_soft, e2_soft, fund_inf_or, fund_inf_both

    _emit_d4("d4_edual_e2_ramp_bin", e2_ramp_bin, "binary")
    _emit_d4("d4_edual_e2_ramp_yoy_conf", e2_ramp_yoy, "binary")
    _emit_d4("d4_edual_e2_exact", e2_exact, "binary")
    _emit_d4("d4_edual_e2_soft", ((fh_hp <= 12.0) & (ds["fh_prev_q_cnt"] <= 20.0) & (fh_qoq >= 4.0)).astype(np.float32) * np.log1p(np.maximum(fh_qoq, 0.0)) * (0.5 + 0.5 * ((np.nan_to_num(rev_acc, -1.0) > 0.0) | (np.nan_to_num(gm_qoq, -1.0) > 0.0)).astype(np.float32)) * sweet_r60)
    _emit_d4("d4_edual_combined_bin", np.maximum(e1_exact, e2_exact).astype(np.float32), "binary")
    _emit_d4("d4_edual_combined_soft", edual_comb_soft)
    _emit_d4("d4_edual_soft_x_spk", edual_comb_soft * ds["rk_spk5_60"])
    _emit_d4("d4_edual_soft_x_r20", edual_comb_soft * ds["rk_r20"])
    _emit_d4("d4_fh_ramp_x_cl_yoy", np.log1p(np.maximum(fh_qoq, 0.0)) * (fh_hp <= 12.0).astype(np.float32) * cs_rank_pct(ds["ts_cl_yoy"], trad_e))
    del e1_exact, e2_ramp_bin, e2_ramp_yoy, e2_exact, edual_comb_soft

    fh_cnt = ds["fh_cnt"]
    fh_yoy_l = ds["fh_yoy_lchg"]
    fh_prev_yoy = ds["fh_prev_yoy_cnt"]
    _emit_d4("d4_fh_yoy_lchg", fh_yoy_l)
    _emit_d4("d4_fh_hp_yoy_chg", np.clip(ds["fh_hp_yoy"], -30.0, 30.0))
    _emit_d4("d4_fh_lowbase_yoy_jump", np.maximum(fh_yoy_l, 0.0) * np.where((fh_prev_yoy <= 20.0) & (fh_cnt >= 10.0), np.clip((fh_cnt - fh_prev_yoy) / 15.0, 0.0, 2.0), 0.3).astype(np.float32))
    del fh_cnt, fh_yoy_l, fh_prev_yoy
    ds._lru.clear()

    sa_hp = ds["sa_hp"]
    sa_light = ((sa_hp > 0.0) & (sa_hp < 8.0)).astype(np.float32)
    sa_sweet_5 = np.where(sa_hp > 0, np.exp(-0.5 * ((sa_hp - 5.0) / 4.5) ** 2), 0.0).astype(np.float32)
    _emit_d4("d4_sa_cnt_log", np.log1p(np.maximum(ds["sa_cnt"], 0.0)))
    _emit_d4("d4_sa_hp_flt", sa_hp)
    _emit_d4("d4_sa_light_lt8", sa_light, "binary")
    _emit_d4("d4_sa_bell_5pct", sa_sweet_5)
    _emit_d4("d4_sa_anti_crowd_ge18", -np.maximum(sa_hp - 18.0, 0.0).astype(np.float32))
    _emit_d4("d4_sa_trimmed_peak2y", ds["sa_trimmed"])
    _emit_d4("d4_sa_bell_x_pe35", sa_sweet_5 * val_pe35)
    _emit_d4("d4_sa_bell_x_sweet_r60", sa_sweet_5 * sweet_r60)
    fmv_e = ds["fmv_e"]
    _emit_d4("d4_sa_bell_x_midcap", sa_sweet_5 * ((fmv_e >= 50.0) & (fmv_e < 200.0)).astype(np.float32))
    del fmv_e, val_pe35, sweet_r60, sa_hp
    _emit_d4("d4_sa_light_x_pm_early", sa_light * pm_bell_3)
    del sa_light, sa_sweet_5, pm_bell_3

    sa_hp_chg = ds["sa_hp_chg"]
    rk_sa_hc = cs_rank_pct(sa_hp_chg, trad_e)
    _emit_d4("d4_sa_hp_chg", np.clip(sa_hp_chg, -30.0, 30.0))
    _emit_d4("d4_sa_hp_accel", np.clip(ds["sa_hp_accel"], -30.0, 30.0))
    _emit_d4("d4_sa_add_x_rev_acc", rk_sa_hc * cs_rank_pct(rev_acc, trad_e))
    _emit_d4("d4_sa_add_x_gm_qoq", rk_sa_hc * cs_rank_pct(gm_qoq, trad_e))
    _emit_d4("d4_sa_add_x_cl_yoy", rk_sa_hc * cs_rank_pct(ds["ts_cl_yoy"], trad_e))
    _emit_d4("d4_sa_cnt_lchg", ds["sa_cnt_lchg"])
    del sa_hp_chg, rk_sa_hc
    ds._lru.clear(); gc.collect()

    # 3) 0.5-4y Sub-new light-chip 3-statement inflections (24 factors)
    dl_e = ds["dl_e"]
    subnew_05_4y = ((dl_e >= 120.0) & (dl_e <= 1000.0)).astype(np.float32)
    subnew_1_3y = ((dl_e >= 240.0) & (dl_e <= 750.0)).astype(np.float32)
    subnew_05_2y = ((dl_e >= 120.0) & (dl_e <= 500.0)).astype(np.float32)
    subnew_light = subnew_05_4y * (fh_hp < 8.0).astype(np.float32)
    subnew_pm_early = subnew_05_4y * ((pm_h >= 1.0) & (pm_h <= 4.0)).astype(np.float32)

    _emit_d4("d4_subnew_05_4y", subnew_05_4y, "binary")
    _emit_d4("d4_subnew_1_3y", subnew_1_3y, "binary")
    _emit_d4("d4_subnew_light_chip", subnew_light, "binary")
    _emit_d4("d4_subnew_light_non0", subnew_05_4y * ((fh_hp > 0.0) & (fh_hp < 8.0)).astype(np.float32), "binary")
    _emit_d4("d4_subnew_pm_early", subnew_pm_early, "binary")
    _emit_d4("d4_subnew_light_x_e2_ramp", subnew_05_4y * np.log1p(np.maximum(fh_qoq, 0.0)) * (fh_hp <= 10.0).astype(np.float32))
    del fh_qoq, pm_h

    rk_gm_q = cs_rank_pct(gm_qoq, trad_e)
    rk_cl_y = cs_rank_pct(ds["ts_cl_yoy"], trad_e)
    rk_dbl = cs_rank_pct(ds["ts_dbl_inflect_score"], trad_e)
    _emit_d4("d4_subnew_light_x_gm_qoq", subnew_light * rk_gm_q)
    _emit_d4("d4_subnew_light_x_gm_first_up", subnew_light * ds["ts_gm_first_up"])
    _emit_d4("d4_subnew_light_x_rev_acc", subnew_light * cs_rank_pct(rev_acc, trad_e))
    _emit_d4("d4_subnew_light_x_cl_yoy", subnew_light * rk_cl_y)
    _emit_d4("d4_subnew_light_x_rd", subnew_light * cs_rank_pct(ds["ts_rd_to_rev_ttm"], trad_e))
    _emit_d4("d4_subnew_light_x_capex", subnew_light * cs_rank_pct(ds["ts_capex_to_rev_ttm"], trad_e))
    _emit_d4("d4_subnew_light_x_dbl_inf", subnew_light * rk_dbl)
    _emit_d4("d4_subnew_light_x_sa_add", subnew_light * cs_rank_pct(ds["sa_cnt_lchg"], trad_e))
    _emit_d4("d4_subnew_light_x_spk60", subnew_light * ds["rk_spk5_60"])
    _emit_d4("d4_subnew_light_x_r20", subnew_light * ds["rk_r20"])
    _emit_d4("d4_subnew_pm_x_dbl_inf", subnew_pm_early * rk_dbl)
    _emit_d4("d4_subnew_pm_x_cl_yoy", subnew_pm_early * rk_cl_y)
    _emit_d4("d4_subnew_1_3y_x_light_inf", subnew_1_3y * (fh_hp < 8.0).astype(np.float32) * rk_dbl)
    _emit_d4("d4_subnew_05_2y_x_light_inf", subnew_05_2y * (fh_hp < 8.0).astype(np.float32) * rk_dbl)
    _emit_d4("d4_subnew_light_x_rev_ps", subnew_light * cs_rank_pct(ds["ts_rev_yoy_q"], trad_e))
    _emit_d4("d4_subnew_light_x_ocf_imp", subnew_light * cs_rank_pct(ds["ts_ocf_to_rev_chg_yoy"], trad_e))
    _emit_d4("d4_subnew_light_x_anti_lag", subnew_light * (0.5 * rk_gm_q + 0.5 * rk_cl_y) * ds["rk_spk5_60"])
    _emit_d4("d4_subnew_age_inv_light", np.where(subnew_05_4y > 0, (1.0 - np.clip(dl_e / 1000.0, 0.0, 1.0)) * (fh_hp < 8.0).astype(np.float32) * rk_dbl, 0.0).astype(np.float32))

    del dl_e, fh_hp, subnew_05_4y, subnew_1_3y, subnew_05_2y, subnew_light, subnew_pm_early, gm_qoq, rev_acc, rk_gm_q, rk_cl_y, rk_dbl
    ds._lru.clear(); gc.collect()
    check_mem("Part2_Domain4")


def _build_domain5(ctx: dict, collector: FactorCollector, ds: DiskArrayStore) -> None:
    """Domain 5: Forward 3-Stmt Acceleration, Margin Inflection, Rev-vs-PS Scissors & OCF Quality (74 factors)."""
    print("[S2-P2] Building Domain 5 (Forward_Statements_Val_Scissor, 74 factors)...", flush=True)
    trad_e = ds["trad_e"]
    ht_e = ds["ht_e"]
    sw2_e = ds["sw2_e"]
    unk2 = ds.get("vocab")["unk2"]
    M, N = ht_e.shape

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    def _emit_d5(nm: str, mat: np.ndarray, gran: str = "continuous") -> None:
        collector.add(nm, "D5_Forward_Statements_Val_Scissor", _m(mat), granularity=gran)

    def _sw2_med_diff(mat):
        out = np.full((M, N), np.nan, dtype=np.float32)
        for t in range(M):
            cols = np.flatnonzero(trad_e[t] & np.isfinite(mat[t]) & (sw2_e[t] != unk2))
            if len(cols) < 4:
                continue
            s = pd.Series(mat[t, cols]).groupby(sw2_e[t, cols])
            out[t, cols] = np.where(s.transform("count").to_numpy() >= 4, mat[t, cols] - s.transform("median").to_numpy(), np.nan).astype(np.float32)
        return out

    # 1) Forward Orders + CapEx/CIP + Marginal Inflections (39 factors)
    for col, nm, gran in [
        ("ts_cl_yoy", "d5_cl_yoy", "continuous"),
        ("ts_cl_qoq", "d5_cl_qoq", "continuous"),
        ("ts_cl_accel", "d5_cl_accel", "continuous"),
        ("ts_cl_to_rev_q", "d5_cl_to_rev_q", "continuous"),
        ("ts_cl_to_rev_chg_qoq", "d5_cl_to_rev_chg_qoq", "continuous"),
        ("ts_cl_to_rev_chg_yoy", "d5_cl_to_rev_chg_yoy", "continuous"),
        ("ts_prep_yoy", "d5_prep_yoy", "continuous"),
        ("ts_prep_inv_scissors", "d5_prep_inv_scissors", "continuous"),
        ("ts_cip_yoy", "d5_cip_yoy", "continuous"),
        ("ts_cip_qoq", "d5_cip_qoq", "continuous"),
        ("ts_cip_to_fa", "d5_cip_to_fa", "continuous"),
        ("ts_cip_fa_turning", "d5_cip_fa_turning", "continuous"),
        ("ts_fa_yoy", "d5_fa_yoy", "continuous"),
        ("ts_capex_to_rev_ttm", "d5_capex_to_rev_ttm", "continuous"),
        ("ts_capex_to_rev_q", "d5_capex_to_rev_q", "continuous"),
        ("ts_capex_slope_4q", "d5_capex_slope_4q", "continuous"),
        ("ts_capex_yoy", "d5_capex_yoy", "continuous"),
        ("ts_rd_to_rev_ttm", "d5_rd_to_rev_ttm", "continuous"),
        ("ts_rd_to_rev_chg_yoy", "d5_rd_to_rev_chg_yoy", "continuous"),
        ("ts_gm_q", "d5_gm_q", "continuous"),
        ("ts_gm_chg_qoq", "d5_gm_chg_qoq", "continuous"),
        ("ts_gm_chg_yoy", "d5_gm_chg_yoy", "continuous"),
        ("ts_gm_first_up", "d5_gm_first_up_inflect", "discrete"),
        ("ts_gm_8q_pos", "d5_gm_8q_pos", "continuous"),
        ("ts_opm_chg_qoq", "d5_opm_chg_qoq", "continuous"),
        ("ts_opm_chg_yoy", "d5_opm_chg_yoy", "continuous"),
        ("ts_gm_sga_diff_q", "d5_gm_sga_diff_q", "continuous"),
        ("ts_gm_sga_chg_yoy", "d5_gm_sga_chg_yoy", "continuous"),
        ("ts_rev_accel_qoq", "d5_rev_accel_qoq", "continuous"),
        ("ts_rev_q_vs_ttm", "d5_rev_q_vs_ttm_accel", "continuous"),
        ("ts_deduct_np_accel_qoq", "d5_deduct_np_accel_qoq", "continuous"),
        ("ts_np_to_rev_elast", "d5_np_to_rev_elast", "continuous"),
        ("ts_dbl_inflect_score", "d5_dbl_inflect_score", "continuous"),
    ]:
        _emit_d5(nm, ds[col], gran)
        ds._lru.clear()

    rk_cl_y = cs_rank_pct(ds["ts_cl_yoy"], trad_e)
    order_mom_combo = (0.4 * rk_cl_y + 0.3 * cs_rank_pct(ds["ts_cl_qoq"], trad_e) + 0.3 * cs_rank_pct(ds["ts_cl_to_rev_chg_yoy"], trad_e)).astype(np.float32)
    _emit_d5("d5_order_momentum_combo", order_mom_combo)

    rk_rd = cs_rank_pct(ds["ts_rd_to_rev_ttm"], trad_e)
    rk_cap_sl = cs_rank_pct(ds["ts_capex_slope_4q"], trad_e)
    _emit_d5("d5_rd_x_capex_expand", rk_rd * rk_cap_sl)
    _emit_d5("d5_capex_expand_combo", (0.35 * cs_rank_pct(ds["ts_cip_yoy"], trad_e) + 0.35 * rk_cap_sl + 0.30 * rk_rd).astype(np.float32))
    del rk_rd, rk_cap_sl

    rk_gm_q = cs_rank_pct(ds["ts_gm_chg_qoq"], trad_e)
    margin_inf_combo = (0.4 * rk_gm_q + 0.3 * cs_rank_pct(ds["ts_opm_chg_qoq"], trad_e) + 0.3 * cs_rank_pct(ds["ts_gm_sga_chg_yoy"], trad_e)).astype(np.float32)
    _emit_d5("d5_margin_inflect_combo", margin_inf_combo)

    rev_acc = ds["ts_rev_accel_qoq"]
    rev_yoy = ds["ts_rev_yoy_q"]
    anti_lag_rev = rev_acc - 0.5 * np.maximum(np.nan_to_num(rev_yoy, 0.0) - 0.40, 0.0) * (np.nan_to_num(rev_acc, 0.0) < 0.0).astype(np.float32)
    _emit_d5("d5_anti_lag_rev_accel", anti_lag_rev)
    dnp_acc = ds["ts_deduct_np_accel_qoq"]
    dnp_yoy = ds["ts_deduct_np_yoy_q"]
    _emit_d5("d5_anti_lag_np_accel", dnp_acc - 0.5 * np.maximum(np.nan_to_num(dnp_yoy, 0.0) - 0.40, 0.0) * (np.nan_to_num(dnp_acc, 0.0) < 0.0).astype(np.float32))
    ds._lru.clear(); gc.collect()

    # 2) Cash Flow Quality (9 factors)
    for col, nm in [
        ("ts_ocf_to_ni_ttm", "d5_ocf_to_ni_ttm"),
        ("ts_ocf_to_rev_ttm", "d5_ocf_to_rev_ttm"),
        ("ts_ocf_to_rev_chg_yoy", "d5_ocf_to_rev_chg_yoy"),
        ("ts_fcf_to_rev_ttm", "d5_fcf_to_rev_ttm"),
        ("ts_fcf_improve_yoy", "d5_fcf_improve_yoy"),
        ("ts_ar_health_diff", "d5_ar_health_diff"),
        ("ts_deduct_ratio", "d5_deduct_ratio"),
    ]:
        _emit_d5(nm, ds[col])
        ds._lru.clear()

    tmv_e = ds["tmv_e"]
    fcf_y = ds["ts_fcf_ttm_yuan"]
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit_d5("d5_fcf_yield_mv", np.where((tmv_e > 0) & np.isfinite(fcf_y), np.clip(fcf_y / (tmv_e * 1e8), -0.5, 0.5), np.nan).astype(np.float32))
    del fcf_y
    _emit_d5("d5_anti_passthrough_veto", np.where((np.nan_to_num(ds["ts_gm_q"], 0.0) < 0.12) & (np.nan_to_num(ds["ts_rd_to_rev_ttm"], 0.0) < 0.02) & (np.nan_to_num(ds["ts_ocf_to_ni_ttm"], 0.0) < 0.3), -1.0, 0.0).astype(np.float32), "binary")
    ds._lru.clear(); gc.collect()

    # 3) Valuation & Scissors (18 factors)
    def _inv(arr, lo, hi, pos=False):
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(np.isfinite(arr) & ((arr > 0) if pos else (arr != 0)), 1.0 / arr, np.nan)
        return np.clip(v, lo, hi).astype(np.float32)

    ep_e = _inv(ds["pe_pit"], -0.5, 0.5, False)
    _emit_d5("d5_ep_pit", ep_e)
    ps_e = ds["ps_e"]
    sp_e = _inv(ps_e, 0.0, 5.0, True)
    _emit_d5("d5_sp_ttm", sp_e)
    _emit_d5("d5_bp_mrq", _inv(ds["pb_e"], -0.5, 2.0, False))
    gp_y = ds["ts_gp_ttm_yuan"]
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit_d5("d5_gp_yield_ttm", np.where((tmv_e > 0) & np.isfinite(gp_y), np.clip(gp_y / (tmv_e * 1e8), -0.5, 1.0), np.nan).astype(np.float32))
    del gp_y, tmv_e
    _emit_d5("d5_ps_cheap_3y_pct", ds["ps_pct3"])
    _emit_d5("d5_ps_vs_sw2_med", _sw2_med_diff(-np.log1p(np.maximum(ps_e, 0.0))))

    rk_ps = cs_rank_pct(np.where(ps_e > 0, ps_e, np.nan), trad_e)
    del ps_e
    rk_rev_a = cs_rank_pct(rev_acc, trad_e)
    _emit_d5("d5_rev_vs_ps_scissor", (cs_rank_pct(rev_yoy, trad_e) - rk_ps).astype(np.float32))
    _emit_d5("d5_rev_accel_vs_ps_scissor", (rk_rev_a - rk_ps).astype(np.float32))
    _emit_d5("d5_cl_vs_ps_scissor", (rk_cl_y - rk_ps).astype(np.float32))
    _emit_d5("d5_fwd_combo_vs_ps_scissor", (0.4 * rk_cl_y + 0.3 * rk_rev_a + 0.3 * rk_gm_q - rk_ps).astype(np.float32))
    del rk_ps, rk_rev_a, rk_cl_y, rk_gm_q, rev_acc

    dnp_pct = dnp_yoy * 100.0
    g_acc_boost = np.clip(dnp_pct + 50.0 * np.nan_to_num(dnp_acc, 0.0), 1.0, 300.0)
    peg_g3 = np.where((ep_e > 0) & np.isfinite(dnp_pct), np.clip(np.clip(dnp_pct, 1.0, 300.0) * ep_e / 100.0, 0.0, 20.0), np.nan).astype(np.float32)
    _emit_d5("d5_peg_g3_inv", peg_g3)
    _emit_d5("d5_peg_accel_inv", np.where((ep_e > 0) & np.isfinite(dnp_pct), np.clip(g_acc_boost * ep_e / 100.0, 0.0, 20.0), np.nan).astype(np.float32))
    _emit_d5("d5_peg_rev_ps_inv", np.where((sp_e > 0) & np.isfinite(rev_yoy), np.clip(np.clip(rev_yoy * 100.0, 1.0, 300.0) * sp_e / 100.0, 0.0, 20.0), np.nan).astype(np.float32))
    _emit_d5("d5_peg_g3_vs_sw2", _sw2_med_diff(peg_g3))
    _emit_d5("d5_neg_goodwill_to_eq", ds["ts_neg_goodwill_to_eq"])
    _emit_d5("d5_fwd_order_x_margin_inf", order_mom_combo * margin_inf_combo)
    _emit_d5("d5_fwd_order_x_ocf", order_mom_combo * cs_rank_pct(ds["ts_ocf_to_rev_ttm"], trad_e))
    _emit_d5("d5_anti_lag_x_sp", cs_rank_pct(anti_lag_rev, trad_e) * cs_rank_pct(sp_e, trad_e))
    del peg_g3, g_acc_boost, dnp_acc, dnp_yoy, rev_yoy, sp_e, order_mom_combo, margin_inf_combo, anti_lag_rev
    ds._lru.clear(); gc.collect()

    # 4) Earnings Preannouncement PIT (8 factors -> total 74)
    amp90 = ds["pre_amp90"]
    imp_ep = ds["pre_imp_ep"]
    g1c = np.where(np.isfinite(amp90) & (amp90 >= 5.0), np.clip(amp90, 5.0, 300.0), np.clip(dnp_pct, 1.0, 300.0))
    peg_g1 = np.where((ep_e > 0) & np.isfinite(g1c), np.clip(g1c * ep_e / 100.0, 0.0, 20.0), np.nan).astype(np.float32)
    _emit_d5("d5_pre_net_score_60d", ds["pre_net_sc60"])
    _emit_d5("d5_pre_amp_mid_90d", amp90)
    _emit_d5("d5_pre_surprise_vs_ttm", np.clip(amp90 - dnp_pct, -300.0, 500.0))
    _emit_d5("d5_pre_tightness_90d", ds["pre_tight90"])
    _emit_d5("d5_pre_freshness_decay", ds["pre_fresh_e"])
    _emit_d5("d5_pre_implied_ep", imp_ep)
    _emit_d5("d5_pre_implied_ep_vs_act", imp_ep - ep_e)
    _emit_d5("d5_peg_g1_inv", peg_g1)
    del amp90, imp_ep, ep_e, dnp_pct, g1c, peg_g1
    ds._lru.clear(); gc.collect()
    check_mem("Part2_Domain5")


def _build_out_idx(args, ctx: dict) -> np.ndarray | None:
    if args.mode == "slice":
        base = np.load(W2A_DIR / "s2_w2a_eval_base.npz")
        u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
        if args.cutoff:
            u_dates = u_dates[u_dates <= args.cutoff]
        return np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
    if args.t_start >= 0:
        t0_i = max(0, args.t_start)
        t1_i = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
        return np.arange(t0_i, t1_i, dtype=np.int32)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--stage", choices=("all", "store_base", "store_3stmt", "store_pm", "d3", "d4", "d5"), default="all")
    ap.add_argument("--deps-dir", default="")
    ap.add_argument("--t-start", type=int, default=-1)
    ap.add_argument("--t-end", type=int, default=-1)
    args = ap.parse_args()

    t0 = time.time()
    cutoff = args.cutoff.strip() or None

    if args.stage == "all":
        deps_dir = Path(args.deps_dir) if args.deps_dir else Path(tempfile.mkdtemp(prefix="_tmp_p2_deps_", dir=str(W2A_DIR)))
        deps_dir.mkdir(parents=True, exist_ok=True)
        try:
            base_cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mode", args.mode, "--out-dir", args.out_dir, "--deps-dir", str(deps_dir),
                "--t-start", str(args.t_start), "--t-end", str(args.t_end),
            ]
            if cutoff:
                base_cmd.extend(["--cutoff", cutoff])
            if args.keep_json:
                base_cmd.extend(["--keep-json", args.keep_json])

            keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
            need_d3 = (keep_names is None) or any(f.startswith("d3_") for f in keep_names)
            need_d4 = (keep_names is None) or any(f.startswith("d4_") for f in keep_names)
            need_d5 = (keep_names is None) or any(f.startswith("d5_") for f in keep_names)

            subprocess.run([*base_cmd, "--stage", "store_base"], check=True)
            subprocess.run([*base_cmd, "--stage", "store_3stmt"], check=True)
            if need_d3 or need_d4:
                subprocess.run([*base_cmd, "--stage", "store_pm"], check=True)

            merged: list[dict] = []
            for st_nm, need_flag in [("d3", need_d3), ("d4", need_d4), ("d5", need_d5)]:
                if need_flag:
                    subprocess.run([*base_cmd, "--stage", st_nm], check=True)
                    rp = deps_dir / f"_reg_{st_nm}.json"
                    if rp.exists():
                        merged.extend(json.load(open(rp, encoding="utf-8")))

            if args.mode == "slice" and cutoff is None:
                with open(W2A_DIR / "_part2_manifest.json", "w", encoding="utf-8") as f:
                    json.dump(merged, f, ensure_ascii=False, indent=2)
            print(f"[S2-Part2 DONE] {len(merged)} factors ({args.mode}, cutoff={cutoff or 'full'}) in {time.time()-t0:.1f}s", flush=True)
        finally:
            if not args.deps_dir:
                shutil.rmtree(deps_dir, ignore_errors=True)
        return

    assert args.deps_dir, "--deps-dir required for sub-stage"
    ctx = load_grid_context(cutoff=cutoff)
    out_idx = _build_out_idx(args, ctx)
    keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
    collector = FactorCollector(
        mode=args.mode,
        out_dir=Path(args.out_dir),
        eval_ev_indices=out_idx if args.mode == "slice" else None,
        keep_names=keep_names,
        cutoff_tag=ctx["cutoff"],
    )

    with DiskArrayStore(dir_path=Path(args.deps_dir), max_ram_items=2) as ds:
        if args.stage == "store_base":
            _stage_store_base(ctx, ds, out_idx)
        elif args.stage == "store_3stmt":
            _stage_store_3stmt(ctx, ds, out_idx)
        elif args.stage == "store_pm":
            _stage_store_pm(ctx, ds, out_idx)
        elif args.stage in ("d3", "d4", "d5"):
            if args.stage == "d3":
                _build_domain3(ctx, collector, ds)
            elif args.stage == "d4":
                _build_domain4(ctx, collector, ds)
            else:
                _build_domain5(ctx, collector, ds)
            with open(Path(args.deps_dir) / f"_reg_{args.stage}.json", "w", encoding="utf-8") as f:
                json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
bank_a2_margin_fund_3stmt.py
Builds ~66 strictly PIT continuous Margin, Mutual Fund/Top50 PM, 3-Statement (_q/TTM),
and Earnings Preannounce raw features across 2016-2026 (`10y_full`).
Strict compliance:
  - `a_three_statements_pit_2015_2026.parquet`: YTD split to real single-quarter `_q` and `TTM`, `NOTICE_DATE <= T`
  - `a_earnings_preannounce_pit_2015_2026.parquet`: strictly `PREDICT_FINANCE == '归属于上市公司股东的净利润'`
  - `top50_pm_quarterly_consensus_2016_2026.parquet`: strictly `prev_year_top50_pit`, `pit_avail_date <= T`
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
    MINE_DIR,
    V3_PM_DIR,
    build_sw123_pit,
    check_mem,
    compute_trad_and_amt20_T,
    cs_rel_sw2_diff,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    rolling_mean,
    rolling_rank_pct,
    rolling_sum,
    sel_rows,
)


def _load_margin_cols(ctx: dict, cols: list[str]) -> dict[str, np.ndarray]:
    cutoff, dates_all, codes = ctx["cutoff"], ctx["dates_all"], ctx["codes"]
    T_all, N = ctx["T_all"], ctx["N"]
    c_ord = np.argsort(codes)
    c_sorted = codes[c_ord]
    mats = {c: np.full((T_all, N), np.nan, dtype=np.float32) for c in cols}
    pf = pq.ParquetFile(DATA_DIR / "a_margin_pit_2015_2026.parquet")
    for b in pf.iter_batches(batch_size=250_000, columns=["pit_avail_date", "code"] + cols):
        df = b.to_pandas()
        df["pa_d"] = df["pit_avail_date"].astype(str).str.slice(0, 10)
        df = df[df["pa_d"] <= cutoff]
        if df.empty:
            continue
        da = df["pa_d"].to_numpy("<U10")
        ca = df["code"].astype(str).str.zfill(6).to_numpy("<U6")
        ri = np.searchsorted(dates_all, da)
        cp = np.searchsorted(c_sorted, ca)
        ok = (ri < T_all) & (cp < N) & (dates_all[np.minimum(ri, T_all - 1)] == da) & (c_sorted[np.minimum(cp, N - 1)] == ca)
        if ok.any():
            r_i, c_i = ri[ok].astype(np.int32), c_ord[cp[ok]].astype(np.int32)
            for c in cols:
                mats[c][r_i, c_i] = df[c].to_numpy(np.float32)[ok]
        del df, da, ca
        pa.default_memory_pool().release_unused()
    gc.collect()
    return mats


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
    dates_all = ctx["dates_all"]
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    out_idx = np.load(MINE_DIR / "eval_base.npz")["eval_ev_indices"] if args.mode == "slice" else None

    manifest: dict[str, dict] = {}

    def _emit(name: str, mat_ev: np.ndarray, group: str, era_scope: str = "10y_full", already_sliced: bool = False) -> None:
        manifest[name] = {"group": group, "era_scope": era_scope, "source": "bank_a2_margin_fund_3stmt"}
        if keep_set is not None and name not in keep_set:
            return
        sl = (mat_ev if (already_sliced or out_idx is None) else mat_ev[out_idx]).astype(np.float32)
        np.save(out_dir / f"{name}.npy", sl)

    fl = compute_trad_and_amt20_T(ctx)
    ht_e = fl["ht_e"]
    trad_amt20_T = fl["trad_amt20_T"]
    del fl
    gc.collect()
    trad_sl = sel_rows(trad_amt20_T, out_idx)
    ht_sl = sel_rows(ht_e, out_idx)

    _, sw2_e, _, vocab = build_sw123_pit(ctx)
    sw2_sl = sel_rows(sw2_e, out_idx)
    unk2, n_sw2 = vocab["unk2"], len(vocab["sw2"])
    del sw2_e
    gc.collect()

    # 1. Margin Financing (~16 features)
    need_margin = (keep_set is None) or any(k.startswith(("raw_rz", "raw_rq")) for k in keep_set)
    if need_margin:
        m_rz = _load_margin_cols(ctx, ["rzye", "rqye", "rzyezb"])
        rzye_ff = pd.DataFrame(m_rz.pop("rzye")).ffill(limit=3).to_numpy(np.float32)
        rqye_e = pd.DataFrame(m_rz.pop("rqye")).ffill(limit=3).to_numpy(np.float32)[i16:]
        zb_e = pd.DataFrame(m_rz.pop("rzyezb")).ffill(limit=3).to_numpy(np.float32)[i16:]
        del m_rz
        gc.collect()

        rzye_e = rzye_ff[i16:]
        _emit("raw_rzye_fmv_pct", np.where(ht_e, zb_e, np.nan), "Margin")
        _emit("raw_rzye_log", np.where(ht_e & np.isfinite(rzye_e), np.log1p(np.maximum(rzye_e, 0.0) / 1e8), np.nan), "Margin")
        for w in (5, 20, 60):
            prv = lag_mat(rzye_ff, w)
            with np.errstate(divide="ignore", invalid="ignore"):
                chg = np.where(ht_e & (prv[i16:] > 1e6) & np.isfinite(rzye_e), np.clip(rzye_e / prv[i16:] - 1.0, -0.8, 3.0), np.nan).astype(np.float32)
            _emit(f"raw_rzye_chg_{w}d", chg, "Margin")
            del prv, chg
        _emit("raw_rzye_pct250", np.where(ht_e, rolling_rank_pct(rzye_ff, 250, min_p=60)[i16:], np.nan), "Margin")
        with np.errstate(divide="ignore", invalid="ignore"):
            _emit("raw_rq_to_rz_ratio", np.where(ht_e & (rzye_e > 1e6), np.clip(np.nan_to_num(rqye_e, nan=0.0) / rzye_e, 0.0, 0.5), np.nan), "Margin")
        del rzye_ff, rqye_e, zb_e

        amt_all = load_raw_slice(ctx, "amount")
        amt_lag1 = lag_mat(amt_all, 1)
        del amt_all
        amt5_s = rolling_sum(amt_lag1, 5, min_p=3)[i16:]
        amt20_s = rolling_sum(amt_lag1, 20, min_p=10)[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            _emit("raw_rzye_to_amt20", np.where(ht_e & (amt20_s > 1e5), np.clip(rzye_e / np.maximum(amt20_s, 1e6), 0.0, 25.0), np.nan), "Margin")
        del rzye_e
        gc.collect()

        m2 = _load_margin_cols(ctx, ["rzjme", "rzmre"])
        rzjme = m2.pop("rzjme")
        rzmre = m2.pop("rzmre")
        del m2
        fmv_lag1_e = lag_mat(load_raw_slice(ctx, "float_mv_yi"), 1)[i16:].astype(np.float32) * 1e8
        for w, clp in ((5, 0.10), (20, 0.25)):
            sj = rolling_sum(rzjme, w, min_p=max(2, w // 2))[i16:]
            with np.errstate(divide="ignore", invalid="ignore"):
                _emit(f"raw_rzjme_{w}d_fmv", np.where(ht_e & (fmv_lag1_e > 1e6), np.clip(sj / fmv_lag1_e, -clp, clp), np.nan), "Margin")
                amt_w = amt5_s if w == 5 else amt20_s
                _emit(f"raw_rzjme_{w}d_amt{w}", np.where(ht_e & (amt_w > 1e6), np.clip(sj / amt_w, -0.3, 0.3), np.nan), "Margin")
            del sj
        _emit("raw_rz_consec_buy_20d", np.where(ht_e, rolling_sum(np.where(np.isfinite(rzjme), (rzjme > 0).astype(np.float32), np.nan), 20, min_p=8)[i16:], np.nan), "Margin")
        del rzjme, fmv_lag1_e, amt5_s, amt20_s

        with np.errstate(divide="ignore", invalid="ignore"):
            rzm_sh1 = np.where((amt_lag1 > 1e5) & np.isfinite(rzmre), np.clip(rzmre / amt_lag1, 0.0, 0.8), np.nan).astype(np.float32)
        del rzmre, amt_lag1
        rzm_sh5 = rolling_mean(rzm_sh1, 5, min_p=3)[i16:]
        rzm_sh20 = rolling_mean(rzm_sh1, 20, min_p=10)[i16:]
        _emit("raw_rzmre_share_5d", np.where(ht_e, rzm_sh5, np.nan), "Margin")
        _emit("raw_rzmre_share_20d", np.where(ht_e, rzm_sh20, np.nan), "Margin")
        _emit("raw_rzmre_share_5v20", np.where(ht_e, rzm_sh5 - rzm_sh20, np.nan), "Margin")
        del rzm_sh1, rzm_sh5, rzm_sh20
        gc.collect()

    # 2. Mutual Funds & Top50 PM Consensus (~16 features)
    dl_e = load_raw_slice(ctx, "days_listed", eval_only=True)
    post_q = dl_e >= 60.0
    del dl_e

    need_fh = (keep_set is None) or any(k.startswith("raw_fh_") for k in keep_set)
    if need_fh:
        quarters = [f"{y}-{md}" for y in range(2014, 2027) for md in ("03-31", "06-30", "09-30", "12-31") if "2014-12-31" <= f"{y}-{md}" <= "2026-09-30"]
        qmap = {q: i for i, q in enumerate(quarters)}
        fh = pd.read_parquet(
            DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
            columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_pct_float", "hold_pct_total", "fund_cnt_qoq", "prev_yoy_fund_cnt", "fund_cnt_yoy", "hold_pct_float_qoq", "hold_pct_float_yoy"],
        )
        fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
        fh = fh[fh["pit_avail_date"] <= cutoff_eff].copy()
        fh["_qi"] = fh["report_date"].map(qmap).fillna(-1).astype(np.int32)
        fh = fh[fh["_qi"] >= 0].sort_values(["code", "_qi"]).reset_index(drop=True)
        fh["fc_yoy_lchg"] = np.log((fh["fund_cnt"].clip(lower=0) + 5.0) / (fh["prev_yoy_fund_cnt"].clip(lower=0) + 5.0))
        fh["fc_log"] = np.log1p(fh["fund_cnt"].clip(lower=0))
        fh["ai"] = np.searchsorted(dates_all, fh["pit_avail_date"].to_numpy("<U10"), side="right").astype(np.int32)
        fh["cj"] = fh["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        fh = fh[(fh["ai"] < T_all) & (fh["cj"] >= 0)].sort_values(["cj", "ai", "report_date"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)
        c_arr, a_arr = fh["cj"].to_numpy(np.int32), fh["ai"].to_numpy(np.int32)
        brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
        starts, ends = np.concatenate(([0], brk)), np.concatenate((brk, [len(c_arr)]))

        def _bcast_fh(col: str, default: float = 0.0) -> np.ndarray:
            vals = fh[col].to_numpy(np.float32)
            m = np.full((T_all, N), default, dtype=np.float32)
            for s, e in zip(starts, ends):
                j, ais, vs = int(c_arr[s]), a_arr[s:e], vals[s:e]
                for k in range(len(ais)):
                    hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, int(ais[k]) + 220)
                    if np.isfinite(vs[k]):
                        m[int(ais[k]) : hi, j] = vs[k]
            return np.where(post_q & ht_e, m[i16:], np.nan).astype(np.float32)

        for col, nm in [
            ("fund_cnt", "raw_fh_cnt"),
            ("fc_log", "raw_fh_log_cnt"),
            ("hold_pct_float", "raw_fh_hp"),
            ("hold_pct_total", "raw_fh_hp_total"),
            ("fund_cnt_qoq", "raw_fh_cnt_qoq"),
            ("fund_cnt_yoy", "raw_fh_cnt_yoy"),
            ("hold_pct_float_qoq", "raw_fh_hp_qoq"),
            ("hold_pct_float_yoy", "raw_fh_hp_yoy"),
            ("fc_yoy_lchg", "raw_fh_yoy_lchg"),
        ]:
            arr_e = _bcast_fh(col)
            _emit(nm, arr_e, "Fund_Hold")
            if col == "hold_pct_float":
                _emit("raw_fh_hp_rel_sw2", cs_rel_sw2_diff(sel_rows(arr_e, out_idx), sw2_sl, trad_sl, unk2, n_sw2), "Fund_Hold", already_sliced=True)
            del arr_e
        del fh
        gc.collect()

    need_pm = (keep_set is None) or any(k.startswith("raw_pm_") for k in keep_set)
    if need_pm:
        pm = pd.read_parquet(V3_PM_DIR / "top50_pm_quarterly_consensus_2016_2026.parquet")
        pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
        pm["avail"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
        pm = pm[pm["avail"] <= cutoff_eff].copy()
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
        q_wchg = np.zeros((Q, N), dtype=np.float32)
        q_ai = np.full(Q, T_all, dtype=np.int32)
        for r in pm.itertuples(index=False):
            qi, j = int(r.qi), int(r.cj)
            q_hold[qi, j] = float(r.n_top_pm_hold)
            q_wsum[qi, j] = float(r.sum_nav_weight)
            q_nh[qi, j] = float(r.n_top_pm_new_or_heavy_add)
            q_wchg[qi, j] = float(r.sum_weight_chg_pp)
            q_ai[qi] = min(q_ai[qi], int(r.ai))
        q_hold_p1 = np.vstack([np.zeros((1, N), dtype=np.float32), q_hold[:-1]]) if Q > 0 else q_hold
        q_wsum_p1 = np.vstack([np.zeros((1, N), dtype=np.float32), q_wsum[:-1]]) if Q > 0 else q_wsum
        valid_q = np.flatnonzero(q_ai < T_all)

        def _bcast_pm(qm: np.ndarray) -> np.ndarray:
            mat = np.full((T_ev, N), np.nan, dtype=np.float32)
            for idx_pos, qi in enumerate(valid_q):
                lo = int(q_ai[qi])
                nxt = int(q_ai[valid_q[idx_pos + 1]]) if idx_pos + 1 < len(valid_q) else T_all
                hi = min(nxt, lo + 140)
                if hi <= i16:
                    continue
                mat[max(0, lo - i16) : hi - i16] = qm[qi][None, :]
            return np.where(post_q & ht_e, mat, np.nan).astype(np.float32)

        _emit("raw_pm_hold_cnt", _bcast_pm(q_hold), "PM_Top50")
        _emit("raw_pm_nav_wsum", _bcast_pm(q_wsum), "PM_Top50")
        _emit("raw_pm_wchg_pp", _bcast_pm(q_wchg), "PM_Top50")
        _emit("raw_pm_nh_cnt", _bcast_pm(q_nh), "PM_Top50")
        _emit("raw_pm_cnt_chg1q", _bcast_pm(q_hold - q_hold_p1), "PM_Top50")
        _emit("raw_pm_w_chg1q", _bcast_pm(q_wsum - q_wsum_p1), "PM_Top50")
        del pm, q_hold, q_wsum, q_nh, q_wchg, q_hold_p1, q_wsum_p1
        gc.collect()
    del post_q

    # 3. 3-Statements Real Single-Quarter _q & TTM (~35 features) + Preannounce (~3 features)
    need_ts = (keep_set is None) or any(k.startswith(("raw_gm", "raw_opm", "raw_rev", "raw_dnp", "raw_np_", "raw_roe", "raw_ocf", "raw_fcf", "raw_capex", "raw_rd_", "raw_cip", "raw_cl_", "raw_inv_", "raw_prep_", "raw_ar_", "raw_deduct", "raw_asset_", "raw_gp_", "raw_peg_")) for k in keep_set)
    ts_cols_needed = [
        "code", "report_date", "NOTICE_DATE", "ORG_TYPE", "TOTAL_ASSETS", "TOTAL_PARENT_EQUITY",
        "ACCOUNTS_RECE", "PREPAYMENT", "INVENTORY", "contract_liab_eff", "FIXED_ASSET",
        "CIP", "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST", "RESEARCH_EXPENSE",
        "SALE_EXPENSE", "MANAGE_EXPENSE", "OPERATE_PROFIT", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT",
        "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET", "rev_yoy", "np_yoy", "contract_liab_yoy", "contract_liab_qoq",
    ]
    dnp_yoy_q_e = rev_yoy_q_e = None
    if need_ts:
        df = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=ts_cols_needed)
        df["ntc"] = df["NOTICE_DATE"].astype(str).str.slice(0, 10)
        df = df[df["ntc"] <= cutoff_eff].copy()
        df["avail_idx"] = np.searchsorted(dates_all, df["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
        df["cj"] = df["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        df = df[(df["avail_idx"] < T_all) & (df["cj"] >= 0)].copy()
        df["yr"] = df["report_date"].astype(str).str.slice(0, 4).astype(np.int32)
        df["qm"] = df["report_date"].astype(str).str.slice(5, 7).astype(np.int32) // 3
        df = df.sort_values(["cj", "avail_idx", "report_date"]).drop_duplicates(["cj", "avail_idx"], keep="last").reset_index(drop=True)

        metrics = [
            "gm_q", "gm_chg_qoq", "gm_chg_yoy", "opm_q", "opm_chg_yoy", "gm_sga_diff_q",
            "rev_yoy_q", "rev_accel_qoq", "rev_q_vs_ttm", "dnp_yoy_q", "dnp_accel_qoq", "np_to_rev_elast",
            "roe_ttm", "roe_chg_yoy", "ocf_to_ni_ttm", "ocf_to_rev_ttm", "fcf_to_rev_ttm", "fcf_ttm_yuan",
            "capex_to_rev_ttm", "capex_to_rev_q", "capex_yoy", "rd_to_rev_ttm", "cip_to_fa", "cip_yoy",
            "cl_to_rev_q", "cl_yoy", "cl_qoq", "inv_to_rev", "prep_inv_scissors", "ar_health_diff",
            "deduct_ratio", "asset_turn_ttm", "gp_to_assets",
        ]
        n = len(df)
        res = {k: np.full(n, np.nan, dtype=np.float32) for k in metrics}

        def _pct(cur, prv, floor=1e5, lo=-0.95, hi=5.0):
            return float(np.clip((cur - prv) / prv, lo, hi)) if (np.isfinite(cur) and np.isfinite(prv) and prv > floor) else np.nan
        def _sgn(cur, prv, floor=1e6, lo=-3.0, hi=6.0):
            return float(np.clip((cur - prv) / abs(prv), lo, hi)) if (np.isfinite(cur) and np.isfinite(prv) and abs(prv) > floor) else np.nan

        rev_ytd = df["OPERATE_INCOME"].where(df["OPERATE_INCOME"] > 0, df["TOTAL_OPERATE_INCOME"]).to_numpy(np.float64)
        cogs_ytd = df["OPERATE_COST"].to_numpy(np.float64); rd_ytd = df["RESEARCH_EXPENSE"].to_numpy(np.float64)
        sale_ytd = df["SALE_EXPENSE"].to_numpy(np.float64); mgmt_ytd = df["MANAGE_EXPENSE"].to_numpy(np.float64)
        op_ytd = df["OPERATE_PROFIT"].to_numpy(np.float64); np_ytd = df["PARENT_NETPROFIT"].to_numpy(np.float64)
        dnp_ytd = df["DEDUCT_PARENT_NETPROFIT"].to_numpy(np.float64); ocf_ytd = df["NETCASH_OPERATE"].to_numpy(np.float64)
        cap_ytd = df["CONSTRUCT_LONG_ASSET"].to_numpy(np.float64)
        cl_bs = df["contract_liab_eff"].to_numpy(np.float64); prep_bs = df["PREPAYMENT"].to_numpy(np.float64)
        inv_bs = df["INVENTORY"].to_numpy(np.float64); fa_bs = df["FIXED_ASSET"].to_numpy(np.float64)
        cip_bs = df["CIP"].to_numpy(np.float64); ar_bs = df["ACCOUNTS_RECE"].to_numpy(np.float64)
        eq_bs = df["TOTAL_PARENT_EQUITY"].to_numpy(np.float64); ta_bs = df["TOTAL_ASSETS"].to_numpy(np.float64)
        pre_ry, pre_ny = df["rev_yoy"].to_numpy(np.float64), df["np_yoy"].to_numpy(np.float64)
        pre_cly, pre_clq = df["contract_liab_yoy"].to_numpy(np.float64), df["contract_liab_qoq"].to_numpy(np.float64)
        c_arr, yrs, qms, orgs = df["cj"].to_numpy(np.int32), df["yr"].to_numpy(), df["qm"].to_numpy(), df["ORG_TYPE"].to_numpy()
        a_arr = df["avail_idx"].to_numpy(np.int32)
        del df
        gc.collect()

        prev_c = -1
        h_ytd, h_q, h_m = {}, {}, {}
        for i in range(n):
            c = int(c_arr[i])
            if c != prev_c:
                prev_c = c; h_ytd.clear(); h_q.clear(); h_m.clear()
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
            p1, p4 = h_m.get(pq, {}), h_m.get((yr - 1, qm), {})
            hq1, hq4 = h_q.get(pq), h_q.get((yr - 1, qm))

            gm_q = float(np.clip((rq - cgq) / rq, -0.5, 0.99)) if (is_gen and np.isfinite(rq) and rq > 1e5 and np.isfinite(cgq)) else np.nan
            opm_q = float(np.clip(opq / rq, -1.5, 1.0)) if (np.isfinite(rq) and rq > 1e5 and np.isfinite(opq)) else np.nan
            ryq = _pct(rq, hq4[0]) if hq4 is not None else np.nan
            if np.isnan(ryq) and np.isfinite(pre_ry[i]):
                ryq = float(np.clip(pre_ry[i], -0.95, 5.0))
            dnyq = _sgn(dnpq, hq4[2]) if hq4 is not None else np.nan
            if np.isnan(dnyq) and np.isfinite(pre_ny[i]):
                dnyq = float(np.clip(pre_ny[i], -3.0, 6.0))
            ryt = _pct(rt, p4.get("rt", np.nan))
            h_q[(yr, qm)] = (rq, cgq, dnpq, cl_bs[i], prep_bs[i], inv_bs[i], fa_bs[i], cip_bs[i], ar_bs[i], eq_bs[i], rt, capt)

            if is_gen:
                cly = _pct(cl_bs[i], hq4[3], 1e4, -0.95, 8.0) if hq4 else (float(np.clip(pre_cly[i], -0.95, 8.0)) if np.isfinite(pre_cly[i]) else np.nan)
                clq = _pct(cl_bs[i], hq1[3], 1e4, -0.95, 8.0) if hq1 else (float(np.clip(pre_clq[i], -0.95, 8.0)) if np.isfinite(pre_clq[i]) else np.nan)
                cl_r = float(np.clip(cl_bs[i] / rq, 0.0, 5.0)) if (np.isfinite(cl_bs[i]) and np.isfinite(rq) and rq > 1e5) else np.nan
                prpy = _pct(prep_bs[i], hq4[4], 1e4, -0.95, 8.0) if hq4 else np.nan
                invy = _pct(inv_bs[i], hq4[5], 1e4, -0.95, 8.0) if hq4 else np.nan
                inv_rv = float(np.clip(inv_bs[i] / rt, 0.0, 5.0)) if (np.isfinite(inv_bs[i]) and np.isfinite(rt) and rt > 1e5) else np.nan
                cipy = _pct(cip_bs[i], hq4[7], 1e4, -0.95, 8.0) if hq4 else np.nan
                cip_fa = float(np.clip(cip_bs[i] / fa_bs[i], 0.0, 5.0)) if (np.isfinite(cip_bs[i]) and np.isfinite(fa_bs[i]) and fa_bs[i] > 1e5) else np.nan
                cap_rt = float(np.clip(capt / rt, 0.0, 2.0)) if (np.isfinite(capt) and np.isfinite(rt) and rt > 1e5) else np.nan
                cap_rq = float(np.clip(capq / rq, 0.0, 2.0)) if (np.isfinite(capq) and np.isfinite(rq) and rq > 1e5) else np.nan
                capy = _pct(capt, hq4[11], 1e4, -0.95, 5.0) if hq4 else np.nan
                rd_rt = float(np.clip(rdt / rt, 0.0, 0.8)) if (np.isfinite(rdt) and np.isfinite(rt) and rt > 1e5) else np.nan
                tot_exp_r = float(np.clip(((slq if np.isfinite(slq) else 0.0) + (mgq if np.isfinite(mgq) else 0.0) + (rdq if np.isfinite(rdq) else 0.0)) / rq, 0.0, 1.5)) if (np.isfinite(rq) and rq > 1e5) else np.nan
                gs_d = (gm_q - tot_exp_r) if (np.isfinite(gm_q) and np.isfinite(tot_exp_r)) else np.nan
                ary = _pct(ar_bs[i], hq4[8], 1e4, -0.95, 6.0) if hq4 else np.nan
                gp_ttm = (rt - cogst) if (np.isfinite(rt) and np.isfinite(cogst)) else np.nan
                gp_ta = float(np.clip(gp_ttm / ta_bs[i], -0.5, 2.0)) if (np.isfinite(gp_ttm) and np.isfinite(ta_bs[i]) and ta_bs[i] > 1e6) else np.nan
            else:
                cly = clq = cl_r = prpy = invy = inv_rv = cipy = cip_fa = cap_rt = cap_rq = capy = rd_rt = gs_d = ary = gp_ta = np.nan

            ocf_ni = float(np.clip(ocft / npt, -5.0, 10.0)) if (np.isfinite(ocft) and np.isfinite(npt) and npt > 1e5) else np.nan
            ocf_rv = float(np.clip(ocft / rt, -1.5, 2.0)) if (np.isfinite(ocft) and np.isfinite(rt) and rt > 1e5) else np.nan
            fcf_y = (ocft - capt) if (np.isfinite(ocft) and np.isfinite(capt)) else np.nan
            fcf_rv = float(np.clip(fcf_y / rt, -2.0, 2.0)) if (np.isfinite(fcf_y) and np.isfinite(rt) and rt > 1e5) else np.nan
            ded_r = float(np.clip(dnpt / npt, -1.0, 2.0)) if (np.isfinite(dnpt) and np.isfinite(npt) and abs(npt) > 1e5) else np.nan
            avg_eq = (0.5 * (eq_bs[i] + hq4[9])) if (hq4 and np.isfinite(eq_bs[i]) and np.isfinite(hq4[9])) else eq_bs[i]
            roe_t = float(np.clip(npt / avg_eq, -1.0, 1.5)) if (np.isfinite(npt) and np.isfinite(avg_eq) and avg_eq > 1e5) else np.nan
            ast_t = float(np.clip(rt / ta_bs[i], 0.0, 5.0)) if (np.isfinite(rt) and np.isfinite(ta_bs[i]) and ta_bs[i] > 1e6) else np.nan

            res["gm_q"][i] = gm_q
            res["gm_chg_qoq"][i] = (gm_q - p1["gm"]) if (np.isfinite(gm_q) and np.isfinite(p1.get("gm", np.nan))) else np.nan
            res["gm_chg_yoy"][i] = (gm_q - p4["gm"]) if (np.isfinite(gm_q) and np.isfinite(p4.get("gm", np.nan))) else np.nan
            res["opm_q"][i] = opm_q
            res["opm_chg_yoy"][i] = (opm_q - p4["opm"]) if (np.isfinite(opm_q) and np.isfinite(p4.get("opm", np.nan))) else np.nan
            res["gm_sga_diff_q"][i] = gs_d
            res["rev_yoy_q"][i] = ryq
            res["rev_accel_qoq"][i] = (ryq - p1["ryq"]) if (np.isfinite(ryq) and np.isfinite(p1.get("ryq", np.nan))) else np.nan
            res["rev_q_vs_ttm"][i] = (ryq - ryt) if (np.isfinite(ryq) and np.isfinite(ryt)) else np.nan
            res["dnp_yoy_q"][i] = dnyq
            res["dnp_accel_qoq"][i] = (dnyq - p1["dnyq"]) if (np.isfinite(dnyq) and np.isfinite(p1.get("dnyq", np.nan))) else np.nan
            res["np_to_rev_elast"][i] = (dnyq - ryq) if (np.isfinite(dnyq) and np.isfinite(ryq)) else np.nan
            res["roe_ttm"][i] = roe_t
            res["roe_chg_yoy"][i] = (roe_t - p4["roe_t"]) if (np.isfinite(roe_t) and np.isfinite(p4.get("roe_t", np.nan))) else np.nan
            res["ocf_to_ni_ttm"][i] = ocf_ni; res["ocf_to_rev_ttm"][i] = ocf_rv
            res["fcf_to_rev_ttm"][i] = fcf_rv; res["fcf_ttm_yuan"][i] = fcf_y
            res["capex_to_rev_ttm"][i] = cap_rt; res["capex_to_rev_q"][i] = cap_rq; res["capex_yoy"][i] = capy
            res["rd_to_rev_ttm"][i] = rd_rt; res["cip_to_fa"][i] = cip_fa; res["cip_yoy"][i] = cipy
            res["cl_to_rev_q"][i] = cl_r; res["cl_yoy"][i] = cly; res["cl_qoq"][i] = clq
            res["inv_to_rev"][i] = inv_rv
            res["prep_inv_scissors"][i] = (prpy - invy) if (np.isfinite(prpy) and np.isfinite(invy)) else np.nan
            res["ar_health_diff"][i] = (ryq - ary) if (np.isfinite(ryq) and np.isfinite(ary)) else np.nan
            res["deduct_ratio"][i] = ded_r; res["asset_turn_ttm"][i] = ast_t; res["gp_to_assets"][i] = gp_ta
            h_m[(yr, qm)] = {"rt": rt, "gm": gm_q, "opm": opm_q, "ryq": ryq, "dnyq": dnyq, "roe_t": roe_t}

        del rev_ytd, cogs_ytd, rd_ytd, sale_ytd, mgmt_ytd, op_ytd, np_ytd, dnp_ytd, ocf_ytd, cap_ytd
        del cl_bs, prep_bs, inv_bs, fa_bs, cip_bs, ar_bs, eq_bs, ta_bs, pre_ry, pre_ny, pre_cly, pre_clq, yrs, qms, orgs
        gc.collect()

        brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
        starts, ends = np.concatenate(([0], brk)), np.concatenate((brk, [len(c_arr)]))
        tmv_e = load_raw_slice(ctx, "total_mv_yi", eval_only=True)
        pe_e = load_raw_slice(ctx, "peTTM_pit", eval_only=True)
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
            mat_ev = np.where(ht_e, mat[i16:], np.nan).astype(np.float32)
            del mat, vals
            if col == "fcf_ttm_yuan":
                with np.errstate(divide="ignore", invalid="ignore"):
                    fy = np.where(ht_e & (tmv_e > 0) & np.isfinite(mat_ev), np.clip(mat_ev / (tmv_e * 1e8), -0.5, 0.5), np.nan)
                _emit("raw_fcf_yield_mv", fy, "3Stmt")
                del fy
            else:
                _emit(f"raw_{col}", mat_ev, "3Stmt")
            if col == "dnp_yoy_q":
                dnp_yoy_q_e = mat_ev
            elif col == "rev_yoy_q":
                rev_yoy_q_e = mat_ev
            else:
                del mat_ev
        with np.errstate(divide="ignore", invalid="ignore"):
            if dnp_yoy_q_e is not None:
                g_dnp = np.clip(dnp_yoy_q_e * 100.0, 5.0, 200.0)
                peg_d = np.where(ht_e & (pe_e > 0) & (pe_e < 500.0) & np.isfinite(dnp_yoy_q_e) & (dnp_yoy_q_e > 0.05), np.clip(pe_e / g_dnp, 0.0, 20.0), np.nan)
                _emit("raw_peg_dnp_g3", peg_d, "Valuation")
                del g_dnp, peg_d, dnp_yoy_q_e
            if rev_yoy_q_e is not None:
                g_rev = np.clip(rev_yoy_q_e * 100.0, 5.0, 200.0)
                peg_r = np.where(ht_e & (pe_e > 0) & (pe_e < 500.0) & np.isfinite(rev_yoy_q_e) & (rev_yoy_q_e > 0.05), np.clip(pe_e / g_rev, 0.0, 20.0), np.nan)
                _emit("raw_peg_rev_g3", peg_r, "Valuation")
                del g_rev, peg_r, rev_yoy_q_e
        del res, c_arr, a_arr, tmv_e, pe_e
        gc.collect()

    # 4. Earnings Preannounce (strictly PREDICT_FINANCE == '归属于上市公司股东的净利润')
    need_pre = (keep_set is None) or any(k.startswith(("raw_pre_", "raw_peg_pre_")) for k in keep_set)
    if need_pre:
        pred = pd.read_parquet(DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet")
        pred = pred[pred["PREDICT_FINANCE"] == "归属于上市公司股东的净利润"].copy()
        pred["ntc"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
        pred["rpt"] = pd.to_datetime(pred["REPORT_DATE"]).dt.strftime("%Y-%m-%d")
        pred = pred[pred["ntc"] <= cutoff_eff].copy()
        pred["ai"] = np.searchsorted(dates_all, pred["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
        pred["cj"] = pred["SECURITY_CODE"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        pred = pred[(pred["ai"] < T_all) & (pred["cj"] >= 0)].copy()
        pred["amp_mid"] = ((pred["ADD_AMP_LOWER"] + pred["ADD_AMP_UPPER"]) / 2.0).fillna(pred["ADD_AMP_LOWER"]).fillna(pred["ADD_AMP_UPPER"])
        pred["amt_mid"] = ((pred["PREDICT_AMT_LOWER"] + pred["PREDICT_AMT_UPPER"]) / 2.0).fillna(pred["PREDICT_AMT_LOWER"]).fillna(pred["PREDICT_AMT_UPPER"])
        pred = pred.sort_values(["cj", "ai", "rpt"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)

        ts_fy = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=["code", "report_date", "NOTICE_DATE", "PARENT_NETPROFIT"])
        ts_fy["ntc"] = ts_fy["NOTICE_DATE"].astype(str).str.slice(0, 10)
        ts_fy = ts_fy[(ts_fy["ntc"] <= cutoff_eff) & ts_fy["report_date"].astype(str).str.endswith("12-31")].copy()
        ts_fy["ai"] = np.searchsorted(dates_all, ts_fy["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
        ts_fy["cj"] = ts_fy["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        ts_fy = ts_fy[(ts_fy["ai"] < T_all) & (ts_fy["cj"] >= 0)].sort_values(["ai", "cj", "report_date"]).drop_duplicates(["cj", "ai"], keep="last")
        pred = pd.merge_asof(pred.sort_values(["ai", "cj"]), ts_fy[["cj", "ai", "PARENT_NETPROFIT"]].rename(columns={"PARENT_NETPROFIT": "last_fy_np"}).sort_values(["ai", "cj"]), on="ai", by="cj", direction="backward")
        qm = pred["rpt"].str.slice(5, 7).astype(np.int32) // 3
        rest = np.where(qm == 4, 0.0, pred["last_fy_np"].fillna(0.0) - pred["PREYEAR_SAME_PERIOD"].fillna(0.0))
        pred["imp_np"] = np.where(qm == 4, pred["amt_mid"], np.where(pred["last_fy_np"].notna() & pred["PREYEAR_SAME_PERIOD"].notna(), pred["amt_mid"] + rest, pred["amt_mid"] * (4.0 / np.maximum(qm, 1))))
        pred = pred.sort_values(["cj", "ai", "rpt"]).reset_index(drop=True)

        def _fill_pre(col: str, clp=None) -> np.ndarray:
            m = np.full((T_all, N), np.nan, dtype=np.float32)
            for cj, g in pred.groupby("cj", sort=False):
                ais = g["ai"].to_numpy(np.int32)
                vs = g[col].to_numpy(np.float32)
                if clp is not None:
                    vs = np.clip(vs, clp[0], clp[1])
                for k in range(len(ais)):
                    hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, int(ais[k]) + 90)
                    if np.isfinite(vs[k]):
                        m[int(ais[k]) : hi, int(cj)] = vs[k]
            return np.where(ht_e, m[i16:], np.nan).astype(np.float32)

        amp_e = _fill_pre("amp_mid", (-150.0, 500.0))
        imp_e = _fill_pre("imp_np")
        tmv_e = load_raw_slice(ctx, "total_mv_yi", eval_only=True)
        pe_e = load_raw_slice(ctx, "peTTM_pit", eval_only=True)
        _emit("raw_pre_amp_mid90", amp_e, "Preannounce")
        with np.errstate(divide="ignore", invalid="ignore"):
            _emit("raw_pre_implied_ep90", np.where(ht_e & (tmv_e > 0) & np.isfinite(imp_e), np.clip(imp_e / (tmv_e * 1e8), -0.5, 0.5), np.nan), "Preannounce")
            _emit("raw_peg_pre_g1", np.where(ht_e & (pe_e > 0) & (pe_e < 500.0) & np.isfinite(amp_e) & (amp_e > 5.0), np.clip(pe_e / np.clip(amp_e, 5.0, 300.0), 0.0, 20.0), np.nan), "Valuation")
        del pred, ts_fy, amp_e, imp_e, tmv_e, pe_e
        gc.collect()

    (out_dir / "_manifest_bank_a2.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    check_mem("bank_a2_margin_fund_3stmt")
    print(f"[Bank A2 DONE] {len(manifest)} features in {time.time()-t0:.1f}s (mode={args.mode}, cutoff={cutoff or 'full'})", flush=True)


if __name__ == "__main__":
    main()

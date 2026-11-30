#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_store_fund_pm.py
Ultra-low-RSS strictly PIT stores for:
  1) Three statements (`a_three_statements_pit_2015_2026.parquet`, single-Q `_q` + `TTM`, `NOTICE_DATE <= T`, `is_restated` kept)
     + SW2/SW3 causal industry supply-contraction & growth aggregates
  2) `a_fundamentals_pit_2015_2026.parquet` (`SJLTZ`, `SJLHZ`, `XSMLL`, `WEIGHTAVG_ROE`, `YSTZ`, `YSHZ`, `BPS`)
  3) Earnings preannouncements (`归属于上市公司股东的净利润` strictly) + `MAINOP_PRODUCT_PIT` (`2021+` strict filters)
  4) Top-50 PM (`prev_year_top50_pit` + `aux_2015`, 12Q peak & Top30 crowding pool) + Broad Fund Holdings (`a_fund_holdings_pit`)
     + CNINFO buyback/insider/dividend actions (`cninfo_notices_5y_pit.db?mode=ro`, active windows only).
"""
from __future__ import annotations

import gc
import re
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from s3_w2a_common import (
    DATA_DIR,
    V3_PM_DIR,
    DiskArrayStore,
    check_mem,
    date_str_to_int,
    load_raw_slice,
    rolling_rank_pct,
    sel_rows,
    sqlite_ro,
)


def _norm_code6(s: pd.Series) -> pd.Series:
    return s.astype(str).str.split(".").str[0].str.strip().str.zfill(6)


def _build_pointer_index(
    dates_all: np.ndarray,
    c6_j: dict[str, int],
    n_u: int,
    s_codes: pd.Series,
    avail_dates_str: np.ndarray,
    out_dates_pos_all: np.ndarray,
) -> np.ndarray:
    """Build strictly causal pointer matrix `(len(out_dates_pos_all), N)` into `0..n_u-1` (`n_u` = NaN sentinel)."""
    T_all = len(dates_all)
    N = len(c6_j)
    # Use side='right' on NOTICE_DATE / pit_avail_date so filing on date D is strictly visible from D+1 (or D if <= cutoff via searchsorted side='right')
    # WAIT: NOTICE_DATE in A-shares is overnight/post-close announcement or morning filing date; side='right' matches s2_w2a / run_task13a strictly: filing on day D visible on next trading day D+1!
    t_idx = np.searchsorted(dates_all, avail_dates_str, side="right").astype(np.int32)
    s_idx = s_codes.map(c6_j).fillna(-1).astype(np.int32).to_numpy()
    M_out = len(out_dates_pos_all)
    ptr = np.full((M_out, N), n_u, dtype=np.int32)

    valid = (s_idx >= 0) & (t_idx < T_all)
    rows = np.flatnonzero(valid)
    if not len(rows):
        return ptr
    ord_i = rows[np.lexsort((avail_dates_str[rows], t_idx[rows], s_idx[rows]))]
    s_ord = s_idx[ord_i]
    t_ord = t_idx[ord_i]

    out_pos_map = {int(t): k for k, t in enumerate(out_dates_pos_all)}
    # Fast per-stock step assignment over out_dates_pos_all
    brk = np.flatnonzero(s_ord[1:] != s_ord[:-1]) + 1
    starts = np.concatenate(([0], brk))
    ends = np.concatenate((brk, [len(s_ord)]))
    for b0, b1 in zip(starts, ends):
        cj = int(s_ord[b0])
        ts_a = t_ord[b0:b1]
        # Map each interval [ts_a[j], ts_a[j+1]) onto out_dates_pos_all via searchsorted
        p0 = np.searchsorted(out_dates_pos_all, ts_a, side="left")
        for j in range(len(ts_a)):
            i0 = int(p0[j])
            if i0 >= M_out:
                continue
            i1 = int(p0[j + 1]) if (j + 1 < len(ts_a)) else M_out
            if i1 > i0:
                ptr[i0:i1, cj] = int(ord_i[b0 + j])
    return ptr


def _read_parquet_low_rss(path, columns: list[str]) -> pd.DataFrame:
    tbl = pq.read_table(path, columns=columns, use_threads=False)
    df = tbl.to_pandas(self_destruct=True)
    del tbl
    pa.default_memory_pool().release_unused()
    return df


def _extract_stmt_valmat(cutoff: str, c6_j: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Build 3-statement single-quarter `_q` and `TTM` metrics in an isolated scope so temporaries free early."""
    cols_st = [
        "code", "report_date", "NOTICE_DATE", "is_restated",
        "TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_PARENT_EQUITY", "MONETARYFUNDS",
        "ACCOUNTS_RECE", "PREPAYMENT", "INVENTORY", "CONTRACT_LIAB", "ADVANCE_RECEIVABLES",
        "contract_liab_eff", "FIXED_ASSET", "CIP", "GOODWILL", "SHARE_CAPITAL",
        "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST", "RESEARCH_EXPENSE",
        "SALE_EXPENSE", "MANAGE_EXPENSE", "OPERATE_PROFIT", "PARENT_NETPROFIT",
        "DEDUCT_PARENT_NETPROFIT", "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET",
    ]
    st = _read_parquet_low_rss(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", cols_st)
    assert int((st["is_restated"] == 1).sum()) > 0, "is_restated must be present!"
    nd_s = pd.to_datetime(st["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    c6_s = _norm_code6(st["code"])
    m_keep = (nd_s <= cutoff) & c6_s.isin(c6_j)
    st = st.loc[m_keep].copy()
    st["nd"] = nd_s.loc[m_keep].to_numpy()
    st["code6"] = c6_s.loc[m_keep].to_numpy()
    del nd_s, c6_s, m_keep
    st["rd"] = pd.to_datetime(st["report_date"]).dt.strftime("%Y-%m-%d")
    st["fy"] = st["rd"].str.slice(0, 4).astype(np.int32)
    st["qm"] = st["rd"].str.slice(5, 10).map({"03-31": 1, "06-30": 2, "09-30": 3, "12-31": 4}).fillna(0).astype(np.int8)
    st = st[st["qm"] > 0].copy()
    st["q_idx"] = st["fy"] * 4 + st["qm"].astype(np.int32)

    rev_ytd = st["OPERATE_INCOME"].fillna(st["TOTAL_OPERATE_INCOME"]).to_numpy(np.float64)
    cost_ytd = st["OPERATE_COST"].to_numpy(np.float64)
    sale_ytd = st["SALE_EXPENSE"].to_numpy(np.float64)
    mgmt_ytd = st["MANAGE_EXPENSE"].to_numpy(np.float64)
    rd_ytd = st["RESEARCH_EXPENSE"].to_numpy(np.float64)
    has_sm = st["SALE_EXPENSE"].notna().to_numpy() | st["MANAGE_EXPENSE"].notna().to_numpy()
    opex_ytd = np.where(
        has_sm,
        np.nan_to_num(sale_ytd, nan=0.0) + np.nan_to_num(mgmt_ytd, nan=0.0) + np.nan_to_num(rd_ytd, nan=0.0),
        np.nan,
    )
    op_ytd = st["OPERATE_PROFIT"].to_numpy(np.float64)
    np_ytd = st["PARENT_NETPROFIT"].to_numpy(np.float64)
    dnp_ytd = st["DEDUCT_PARENT_NETPROFIT"].to_numpy(np.float64)
    ocf_ytd = st["NETCASH_OPERATE"].to_numpy(np.float64)
    capex_ytd = np.nan_to_num(st["CONSTRUCT_LONG_ASSET"].to_numpy(np.float64), nan=0.0)
    cl_raw = st["CONTRACT_LIAB"].to_numpy(np.float64)
    adv_raw = st["ADVANCE_RECEIVABLES"].to_numpy(np.float64)
    cl_fb = np.where(np.isnan(cl_raw) & np.isnan(adv_raw), np.nan, np.nan_to_num(cl_raw, nan=0.0) + np.nan_to_num(adv_raw, nan=0.0))
    cle_raw = st["contract_liab_eff"].to_numpy(np.float64)
    cl_all = np.where(np.isfinite(cle_raw), cle_raw, cl_fb)

    st_min = pd.DataFrame({
        "code6": st["code6"].to_numpy(),
        "nd": st["nd"].to_numpy(),
        "rd": st["rd"].to_numpy(),
        "fy": st["fy"].to_numpy(np.int32),
        "qm": st["qm"].to_numpy(np.int8),
        "q_idx": st["q_idx"].to_numpy(np.int32),
        "_orig": np.arange(len(st), dtype=np.int32),
    }).sort_values(["code6", "q_idx", "nd", "rd"], kind="mergesort").drop_duplicates(["code6", "q_idx"], keep="last").reset_index(drop=True)
    ix = st_min["_orig"].to_numpy()
    n_r = len(st_min)

    fa = st["FIXED_ASSET"].to_numpy(np.float64)[ix]
    cip = np.nan_to_num(st["CIP"].to_numpy(np.float64)[ix], nan=0.0)
    inv = st["INVENTORY"].to_numpy(np.float64)[ix]
    ar = st["ACCOUNTS_RECE"].to_numpy(np.float64)[ix]
    prep = st["PREPAYMENT"].to_numpy(np.float64)[ix]
    cl = cl_all[ix]
    ta_bs = st["TOTAL_ASSETS"].to_numpy(np.float64)[ix]
    liab = np.nan_to_num(st["TOTAL_LIABILITIES"].to_numpy(np.float64)[ix], nan=0.0)
    eq = st["TOTAL_PARENT_EQUITY"].to_numpy(np.float64)[ix]
    cash = np.nan_to_num(st["MONETARYFUNDS"].to_numpy(np.float64)[ix], nan=0.0)
    gw = np.nan_to_num(st["GOODWILL"].to_numpy(np.float64)[ix], nan=0.0)
    shc = st["SHARE_CAPITAL"].to_numpy(np.float64)[ix]

    ytd_map = {
        "rev": rev_ytd[ix], "cost": cost_ytd[ix], "sale": sale_ytd[ix], "mgmt": mgmt_ytd[ix],
        "rd": rd_ytd[ix], "opex": opex_ytd[ix], "op": op_ytd[ix], "np": np_ytd[ix],
        "dnp": dnp_ytd[ix], "ocf": ocf_ytd[ix], "capex": capex_ytd[ix],
    }
    del st, rev_ytd, cost_ytd, sale_ytd, mgmt_ytd, rd_ytd, has_sm, opex_ytd, op_ytd, np_ytd, dnp_ytd, ocf_ytd, capex_ytd, cl_raw, adv_raw, cl_fb, cle_raw, cl_all
    gc.collect()

    c6s = st_min["code6"].to_numpy()
    fys = st_min["fy"].to_numpy()
    qms = st_min["qm"].to_numpy()
    nds = st_min["nd"].to_numpy()
    key_idx = {(c6s[i], int(fys[i]), int(qms[i])): i for i in range(n_r)}

    q_map: dict[str, np.ndarray] = {}
    t_map: dict[str, np.ndarray] = {}
    for fc, arr in ytd_map.items():
        qa = np.full(n_r, np.nan, dtype=np.float64)
        ta = np.full(n_r, np.nan, dtype=np.float64)
        for i in range(n_r):
            v = arr[i]
            if not np.isfinite(v):
                continue
            c, fy, q, nd = c6s[i], int(fys[i]), int(qms[i]), nds[i]
            if q == 1:
                qa[i] = v
            else:
                pi = key_idx.get((c, fy, q - 1))
                if pi is not None and np.isfinite(arr[pi]) and nds[pi] <= nd:
                    qa[i] = v - arr[pi]
            if q == 4:
                ta[i] = v
            else:
                a1 = key_idx.get((c, fy - 1, 4))
                p1 = key_idx.get((c, fy - 1, q))
                if a1 is not None and p1 is not None and np.isfinite(arr[a1]) and np.isfinite(arr[p1]) and nds[a1] <= nd and nds[p1] <= nd:
                    ta[i] = v + arr[a1] - arr[p1]
        q_map[fc] = qa
        t_map[fc] = ta
    del ytd_map
    gc.collect()

    rq, cq = q_map["rev"], q_map["cost"]
    npq, dnpq = q_map["np"], q_map["dnp"]
    ocfq, capq = q_map["ocf"], q_map["capex"]
    opxq, salq, mgtq, rdq, opq = q_map["opex"], q_map["sale"], q_map["mgmt"], q_map["rd"], q_map["op"]
    r_t, c_t = t_map["rev"], t_map["cost"]
    np_t, dnp_t = t_map["np"], t_map["dnp"]
    ocf_t, cap_t, op_t = t_map["ocf"], t_map["capex"], t_map["op"]

    rq_ok = np.isfinite(rq) & (rq > 1e5)
    rt_ok = np.isfinite(r_t) & (r_t > 1e5)
    with np.errstate(divide="ignore", invalid="ignore"):
        gm_q = np.where(rq_ok, np.clip((rq - cq) / np.maximum(rq, 1.0), -1.0, 1.0), np.nan)
        gp_q = rq - cq
        gp_t = r_t - c_t
        opex_rq = np.where(rq_ok, np.clip(opxq / np.maximum(rq, 1.0), -0.5, 2.0), np.nan)
        sale_rq = np.where(rq_ok, np.clip(salq / np.maximum(rq, 1.0), -0.2, 1.5), np.nan)
        mgmt_rq = np.where(rq_ok, np.clip(mgtq / np.maximum(rq, 1.0), -0.2, 1.5), np.nan)
        rd_rq = np.where(rq_ok, np.clip(rdq / np.maximum(rq, 1.0), -0.1, 1.5), np.nan)
        opm_q = np.where(rq_ok, np.clip(opq / np.maximum(rq, 1.0), -2.0, 2.0), np.nan)
        cap_rq = np.where(rq_ok, np.clip(capq / np.maximum(rq, 1.0), -0.2, 5.0), np.nan)
        cap_rt = np.where(rt_ok, np.clip(cap_t / np.maximum(r_t, 1.0), -0.2, 5.0), np.nan)
        cap_fa = np.where(np.isfinite(fa) & (fa > 1e6), np.clip(cap_t / np.maximum(fa, 1.0), 0.0, 3.0), np.nan)
        cip_fa = np.where(np.isfinite(fa) & (fa > 1e6), np.clip(cip / np.maximum(fa, 1.0), 0.0, 5.0), np.nan)
        cl_rq = np.where(rq_ok, np.clip(cl / np.maximum(rq, 1.0), 0.0, 5.0), np.nan)
        prep_cq = np.where(np.isfinite(cq) & (cq > 1e5), np.clip(prep / np.maximum(cq, 1.0), 0.0, 5.0), np.nan)
        prep_rq = np.where(rq_ok, np.clip(prep / np.maximum(rq, 1.0), 0.0, 5.0), np.nan)
        inv_rq = np.where(rq_ok, np.clip(inv / np.maximum(rq, 1.0), 0.0, 10.0), np.nan)
        inv_cq = np.where(np.isfinite(cq) & (cq > 1e5), np.clip(inv / np.maximum(cq, 1.0), 0.0, 15.0), np.nan)
        ar_rq = np.where(rq_ok, np.clip(ar / np.maximum(rq, 1.0), 0.0, 10.0), np.nan)
        ded_rq = np.where(np.isfinite(npq) & (np.abs(npq) > 1e5), np.clip(dnpq / np.maximum(np.abs(npq), 1.0), -5.0, 5.0), np.nan)
        ded_rt = np.where(np.isfinite(np_t) & (np.abs(np_t) > 1e5), np.clip(dnp_t / np.maximum(np.abs(np_t), 1.0), -5.0, 5.0), np.nan)
        ocf_ni_q = np.where(npq > 1e5, np.clip(ocfq / np.maximum(npq, 1.0), -10.0, 10.0), np.nan)
        ocf_ni_t = np.where(np_t > 1e5, np.clip(ocf_t / np.maximum(np_t, 1.0), -10.0, 10.0), np.nan)
        fcf_q = ocfq - capq
        fcf_t = ocf_t - cap_t
        fcf_rt = np.where(rt_ok, np.clip(fcf_t / np.maximum(r_t, 1.0), -3.0, 3.0), np.nan)
        fcf_nt = np.where(np_t > 1e5, np.clip(fcf_t / np.maximum(np_t, 1.0), -3.0, 4.0), np.nan)
        ocf_rt = np.where(rt_ok, np.clip(ocf_t / np.maximum(r_t, 1.0), -3.0, 3.0), np.nan)
        dnet = np.maximum(0.0, liab - cash)
        ic_b = eq + dnet - gw
        roic_t = np.where(np.isfinite(op_t) & np.isfinite(ic_b) & (ic_b > 1e7), np.clip(op_t * 0.75 / np.maximum(ic_b, 1.0), -0.5, 1.5), np.nan)
        roe_t = np.where(np.isfinite(np_t) & np.isfinite(eq) & (eq > 1e6), np.clip(np_t / np.maximum(eq, 1.0), -1.0, 2.0), np.nan)
        roa_t = np.where(np.isfinite(np_t) & np.isfinite(ta_bs) & (ta_bs > 1e6), np.clip(np_t / np.maximum(ta_bs, 1.0), -0.5, 1.0), np.nan)
        aturn_t = np.where(rt_ok & np.isfinite(ta_bs) & (ta_bs > 1e6), np.clip(r_t / np.maximum(ta_bs, 1.0), 0.0, 5.0), np.nan)

    def _arr_yoy_qoq(v_arr, lag_q, clip_lo=-5.0, clip_hi=20.0, floor=1e5):
        out = np.full(n_r, np.nan, dtype=np.float32)
        for i in range(n_r):
            c, fy, q, nd = c6s[i], int(fys[i]), int(qms[i]), nds[i]
            if lag_q == 4:
                pi = key_idx.get((c, fy - 1, q))
            else:
                pq_v = q - 1 if q > 1 else 4
                pfy = fy if q > 1 else fy - 1
                pi = key_idx.get((c, pfy, pq_v))
            if pi is not None and nds[pi] <= nd and np.isfinite(v_arr[i]) and np.isfinite(v_arr[pi]) and abs(v_arr[pi]) > floor:
                out[i] = np.float32(np.clip((v_arr[i] - v_arr[pi]) / abs(v_arr[pi]), clip_lo, clip_hi))
        return out

    def _arr_diff(v_arr, lag_q):
        out = np.full(n_r, np.nan, dtype=np.float32)
        for i in range(n_r):
            c, fy, q, nd = c6s[i], int(fys[i]), int(qms[i]), nds[i]
            if lag_q == 4:
                pi = key_idx.get((c, fy - 1, q))
            else:
                pq_v = q - 1 if q > 1 else 4
                pfy = fy if q > 1 else fy - 1
                pi = key_idx.get((c, pfy, pq_v))
            if pi is not None and nds[pi] <= nd and np.isfinite(v_arr[i]) and np.isfinite(v_arr[pi]):
                out[i] = np.float32(v_arr[i] - v_arr[pi])
        return out

    rev_q_yoy = _arr_yoy_qoq(rq, 4)
    rev_q_qoq = _arr_yoy_qoq(rq, 1, -0.9, 5.0)
    rev_q_accel = _arr_diff(rev_q_yoy, 1)
    gp_q_yoy = _arr_yoy_qoq(gp_q, 4)
    gp_t_yoy = _arr_yoy_qoq(gp_t, 4)
    np_q_yoy = _arr_yoy_qoq(npq, 4)
    dnp_q_yoy = _arr_yoy_qoq(dnpq, 4)
    dnp_q_qoq = _arr_yoy_qoq(dnpq, 1, -0.9, 10.0)
    dnp_q_accel = _arr_diff(dnp_q_yoy, 1)
    dnp_t_yoy = _arr_yoy_qoq(dnp_t, 4)
    rev_t_yoy = _arr_yoy_qoq(r_t, 4)
    inv_yoy = _arr_yoy_qoq(inv, 4)
    ar_yoy = _arr_yoy_qoq(ar, 4)
    cl_yoy = _arr_yoy_qoq(cl, 4)
    cl_qoq = _arr_yoy_qoq(cl, 1, -0.9, 10.0)
    cl_accel = _arr_diff(cl_qoq, 1)

    gm_q_qoq = _arr_diff(gm_q, 1)
    gm_q_yoy = _arr_diff(gm_q, 4)
    opex_qoq = _arr_diff(opex_rq, 1)
    opex_yoy = _arr_diff(opex_rq, 4)
    sale_yoy = _arr_diff(sale_rq, 4)
    mgmt_yoy = _arr_diff(mgmt_rq, 4)
    rd_yoy = _arr_diff(rd_rq, 4)
    opm_qoq = _arr_diff(opm_q, 1)
    opm_yoy = _arr_diff(opm_q, 4)
    fcf_rt_yoy = _arr_diff(fcf_rt, 4)
    roe_t_yoy = _arr_diff(roe_t, 4)
    roa_t_yoy = _arr_diff(roa_t, 4)
    aturn_yoy = _arr_diff(aturn_t, 4)
    cap_rt_yoy = _arr_diff(cap_rt, 4)
    cap_fa_yoy = _arr_diff(cap_fa, 4)
    cip_fa_yoy = _arr_diff(cip_fa, 4)
    cl_rq_yoy = _arr_diff(cl_rq, 4)
    cl_rq_qoq = _arr_diff(cl_rq, 1)
    prep_cq_qoq = _arr_diff(prep_cq, 1)
    prep_rq_yoy = _arr_diff(prep_rq, 4)
    inv_cq_yoy = _arr_diff(inv_cq, 4)
    inv_rq_yoy = _arr_diff(inv_rq, 4)
    ar_rq_yoy = _arr_diff(ar_rq, 4)
    ocf_ni_qoq = _arr_diff(ocf_ni_t, 1)

    rev_4q_hi = np.full(n_r, np.nan, dtype=np.float32)
    gm_above_4q = np.full(n_r, np.nan, dtype=np.float32)
    gm_prev_qoq = np.full(n_r, np.nan, dtype=np.float32)
    capex_3y_pk = np.full(n_r, np.nan, dtype=np.float32)
    bs_imp_div = np.full(n_r, np.nan, dtype=np.float32)
    fcf_pos_streak = np.zeros(n_r, dtype=np.float32)
    cap_t_l4 = np.full(n_r, np.nan, dtype=np.float32)
    cip_l1 = np.full(n_r, np.nan, dtype=np.float32)
    cip_l4 = np.full(n_r, np.nan, dtype=np.float32)
    fcip_l4 = np.full(n_r, np.nan, dtype=np.float32)
    rev_t_l4 = np.full(n_r, np.nan, dtype=np.float32)

    for i in range(n_r):
        c, fy, q, nd = c6s[i], int(fys[i]), int(qms[i]), nds[i]
        prev_r, prev_gm, prev_cap = [], [], []
        cur_c_fy, cur_c_q = fy, q
        for step_k in range(1, 13):
            cur_c_q -= 1
            if cur_c_q == 0:
                cur_c_q = 4
                cur_c_fy -= 1
            pi = key_idx.get((c, cur_c_fy, cur_c_q))
            if pi is not None and nds[pi] <= nd:
                if step_k == 1:
                    cip_l1[i] = np.float32(cip[pi])
                    gm_prev_qoq[i] = gm_q_qoq[pi]
                    fcf_pos_streak[i] = (fcf_pos_streak[pi] + 1.0) if (np.isfinite(fcf_q[i]) and fcf_q[i] > 0) else 0.0
                if step_k <= 4:
                    if np.isfinite(rq[pi]): prev_r.append(rq[pi])
                    if np.isfinite(gm_q[pi]): prev_gm.append(gm_q[pi])
                if np.isfinite(cap_rt[pi]): prev_cap.append(cap_rt[pi])
        if np.isfinite(rq[i]) and len(prev_r) >= 2:
            rev_4q_hi[i] = 1.0 if rq[i] > max(prev_r) else 0.0
        if np.isfinite(gm_q[i]) and len(prev_gm) >= 2:
            gm_above_4q[i] = np.float32(gm_q[i] - np.mean(prev_gm))
        if np.isfinite(cap_rt[i]) and len(prev_cap) >= 4:
            capex_3y_pk[i] = 1.0 if cap_rt[i] >= 0.90 * max([cap_rt[i]] + prev_cap) else 0.0
        if (key_idx.get((c, fy if q > 1 else fy - 1, q - 1 if q > 1 else 4)) is None) and np.isfinite(fcf_q[i]) and fcf_q[i] > 0:
            fcf_pos_streak[i] = 1.0

        i4 = key_idx.get((c, fy - 1, q))
        if i4 is not None and nds[i4] <= nd:
            cap_t_l4[i] = np.float32(cap_t[i4])
            cip_l4[i] = np.float32(cip[i4])
            if np.isfinite(fa[i4]):
                fcip_l4[i] = np.float32(fa[i4] + cip[i4])
            rev_t_l4[i] = np.float32(r_t[i4])
            if np.isfinite(np_t[i]) and np.isfinite(eq[i]) and np.isfinite(eq[i4]) and np.isfinite(shc[i]) and np.isfinite(shc[i4]) and shc[i4] > 0:
                if abs(shc[i] / shc[i4] - 1.0) < 0.01:
                    bs_imp_div[i] = np.float32(max(0.0, np_t[i] - (eq[i] - eq[i4])))

    # Deduplicate (code6, nd) keeping latest report_date without duplicating a wide Pandas table
    st_ded = st_min[["code6", "nd", "rd"]].copy()
    st_ded["_pos"] = np.arange(n_r, dtype=np.int32)
    st_ded = st_ded.sort_values(["code6", "nd", "rd"], kind="mergesort").drop_duplicates(["code6", "nd"], keep="last").reset_index(drop=True)
    keep_u = st_ded["_pos"].to_numpy(np.int32)
    u_code6 = st_ded["code6"].copy()
    u_nd = st_ded["nd"].to_numpy("<U10")
    del st_min, st_ded

    f_arrays = {
        "rev_q_yoy": rev_q_yoy, "rev_q_qoq": rev_q_qoq, "rev_q_accel": rev_q_accel, "rev_4q_hi": rev_4q_hi,
        "rev_t_yoy": rev_t_yoy, "gp_q_yoy": gp_q_yoy, "gp_t_yoy": gp_t_yoy,
        "gm_q": gm_q, "gm_q_qoq": gm_q_qoq, "gm_q_yoy": gm_q_yoy, "gm_prev_qoq": gm_prev_qoq, "gm_above_4q": gm_above_4q,
        "opm_q": opm_q, "opm_qoq": opm_qoq, "opm_yoy": opm_yoy,
        "np_q_yoy": np_q_yoy, "dnp_q_yoy": dnp_q_yoy, "dnp_q_qoq": dnp_q_qoq, "dnp_q_accel": dnp_q_accel, "dnp_t_yoy": dnp_t_yoy,
        "ded_rq": ded_rq, "ded_rt": ded_rt,
        "inv_yoy": inv_yoy, "neg_inv_sc": (rev_q_yoy - inv_yoy), "inv_rq": inv_rq, "inv_to_rev": inv_rq, "inv_cq_yoy": inv_cq_yoy, "inv_rq_yoy": inv_rq_yoy,
        "ar_yoy": ar_yoy, "ar_rq": ar_rq, "ar_rq_yoy": ar_rq_yoy, "cl_yoy": cl_yoy, "cl_qoq": cl_qoq, "cl_accel": cl_accel,
        "cl_rq": cl_rq, "cl_rq_yoy": cl_rq_yoy, "cl_rq_qoq": cl_rq_qoq,
        "prep_cq_qoq": prep_cq_qoq, "prep_rq_yoy": prep_rq_yoy,
        "opex_rq": opex_rq, "opex_qoq": opex_qoq, "opex_yoy": opex_yoy, "sale_yoy": sale_yoy, "mgmt_yoy": mgmt_yoy,
        "rd_rq": rd_rq, "rd_yoy": rd_yoy,
        "ocf_ni_q": ocf_ni_q, "ocf_ni_t": ocf_ni_t, "ocf_ni_qoq": ocf_ni_qoq, "ocf_rt": ocf_rt,
        "fcf_rt": fcf_rt, "fcf_rt_yoy": fcf_rt_yoy, "fcf_nt": fcf_nt, "fcf_pos_streak": fcf_pos_streak,
        "cap_rq": cap_rq, "cap_rt": cap_rt, "cap_rt_yoy": cap_rt_yoy, "cap_fa_yoy": cap_fa_yoy, "capex_3y_pk": capex_3y_pk,
        "cip_fa": cip_fa, "cip_fa_yoy": cip_fa_yoy,
        "roic_t": roic_t, "roe_t": roe_t, "roe_t_yoy": roe_t_yoy, "roa_t": roa_t, "roa_t_yoy": roa_t_yoy, "aturn_yoy": aturn_yoy,
        "net_cash_to_liab": np.where(liab > 1e6, np.clip(cash / np.maximum(liab, 1.0), 0.0, 5.0), np.nan),
        "gw_to_eq": np.where(np.isfinite(eq) & (eq > 1e6), np.clip(gw / np.maximum(eq, 1.0), 0.0, 2.0), np.nan),
        "fcf_t_yi": fcf_t / 1e8, "ocf_t_yi": ocf_t / 1e8, "cap_t_yi": cap_t / 1e8, "cap_t_l4_yi": cap_t_l4 / 1e8,
        "gp_t_yi": gp_t / 1e8, "rev_t_yi": r_t / 1e8, "rev_t_l4_yi": rev_t_l4 / 1e8, "dnp_t_yi": dnp_t / 1e8,
        "fa_yi": fa / 1e8, "cip_yi": cip / 1e8, "cip_l1_yi": cip_l1 / 1e8, "cip_l4_yi": cip_l4 / 1e8,
        "fcip_yi": (fa + cip) / 1e8, "fcip_l4_yi": fcip_l4 / 1e8,
        "dnet_yi": dnet / 1e8, "ncash_yi": (cash - liab) / 1e8, "bs_imp_div_yi": bs_imp_div / 1e8,
        "capex_ocf_ret": np.where(ocf_t > 1e6, 1.0 - np.clip(cap_t / np.maximum(ocf_t, 1.0), 0.0, 2.0), np.nan),
        "np_t_yi": np_t / 1e8,
    }
    f_cols = list(f_arrays.keys())
    n_u = len(keep_u)
    val_mat = np.full((n_u + 1, len(f_cols)), np.nan, dtype=np.float32)
    for col_i, c in enumerate(f_cols):
        val_mat[:n_u, col_i] = f_arrays.pop(c)[keep_u].astype(np.float32)
    f_idx = {c: i for i, c in enumerate(f_cols)}
    return u_code6, u_nd, val_mat, f_idx


def _build_fp_pre_mainop_store(ctx: dict, ds: DiskArrayStore, out_all_pos: np.ndarray) -> None:
    """Build quick-report `fp`, earnings preannouncement `pre`, and `MAINOP_PRODUCT_PIT` stores."""
    cutoff, dates_all, c6_j = ctx["cutoff"], ctx["dates_all"], ctx["c6_to_j"]
    N = ctx["N"]
    M_out = len(out_all_pos)

    fp = _read_parquet_low_rss(
        DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
        ["SECURITY_CODE", "REPORTDATE", "NOTICE_DATE", "YSTZ", "YSHZ", "SJLTZ", "SJLHZ", "XSMLL", "WEIGHTAVG_ROE"],
    )
    fp["nd"] = pd.to_datetime(fp["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fp = fp[fp["nd"] <= cutoff].copy()
    fp["code6"] = _norm_code6(fp["SECURITY_CODE"])
    fp = fp[fp["code6"].isin(c6_j)].copy()
    fp["rd"] = pd.to_datetime(fp["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    fp = fp.sort_values(["code6", "nd", "rd"], kind="mergesort").drop_duplicates(["code6", "nd"], keep="last").reset_index(drop=True)
    fp_cols = ["YSTZ", "YSHZ", "SJLTZ", "SJLHZ", "XSMLL", "WEIGHTAVG_ROE"]
    n_fp = len(fp)
    fp_val = np.full((n_fp + 1, len(fp_cols)), np.nan, dtype=np.float32)
    fp_val[:n_fp] = fp[fp_cols].to_numpy(np.float32)
    fp_ptr = _build_pointer_index(dates_all, c6_j, n_fp, fp["code6"], fp["nd"].to_numpy("<U10"), out_all_pos)
    ds.put("fp_val_mat", fp_val)
    ds.put("fp_rep_idx", fp_ptr)
    ds.put_meta("fp_f_idx", {c: i for i, c in enumerate(fp_cols)})
    del fp, fp_val, fp_ptr
    gc.collect()

    pre = _read_parquet_low_rss(
        DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        ["SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "PREDICT_FINANCE", "PREDICT_TYPE", "PREDICT_AMT_LOWER", "PREDICT_AMT_UPPER", "ADD_AMP_LOWER", "ADD_AMP_UPPER", "IS_LATEST"],
    )
    pre = pre[pre["PREDICT_FINANCE"] == "归属于上市公司股东的净利润"].copy()
    pre["nd"] = pd.to_datetime(pre["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pre = pre[pre["nd"] <= cutoff].copy()
    pre["code6"] = _norm_code6(pre["SECURITY_CODE"])
    pre = pre[pre["code6"].isin(c6_j)].copy()
    pre["rd"] = pd.to_datetime(pre["REPORT_DATE"]).dt.strftime("%Y-%m-%d")
    pre["ai"] = np.searchsorted(dates_all, pre["nd"].to_numpy("<U10"), side="right").astype(np.int32)
    pre["cj"] = pre["code6"].map(c6_j).fillna(-1).astype(np.int32)
    pre = pre[(pre["ai"] < ctx["T_all"]) & (pre["cj"] >= 0)].copy()
    lo_a = pd.to_numeric(pre["ADD_AMP_LOWER"], errors="coerce")
    hi_a = pd.to_numeric(pre["ADD_AMP_UPPER"], errors="coerce")
    pre["amp_mid"] = np.where(lo_a.notna() & hi_a.notna(), 0.5 * (lo_a + hi_a), lo_a.fillna(hi_a))
    pre["tight"] = 1.0 / (1.0 + (hi_a - lo_a).abs().fillna(50.0) / np.maximum(pre["amp_mid"].abs().fillna(20.0), 20.0))
    pre["amt_mid"] = 0.5 * (pd.to_numeric(pre["PREDICT_AMT_LOWER"], errors="coerce").fillna(pd.to_numeric(pre["PREDICT_AMT_UPPER"], errors="coerce")) + pd.to_numeric(pre["PREDICT_AMT_UPPER"], errors="coerce").fillna(pd.to_numeric(pre["PREDICT_AMT_LOWER"], errors="coerce")))
    pre["narrow_beat"] = ((lo_a >= 30.0) & ((hi_a - lo_a).abs() <= 30.0)).astype(np.float32)
    pre["is_lvezeng"] = (pre["PREDICT_TYPE"] == "略增").astype(np.float32)
    pre["is_niukui"] = (pre["PREDICT_TYPE"] == "扭亏").astype(np.float32)
    pre["is_pos"] = pre["PREDICT_TYPE"].isin({"预增", "略增", "扭亏", "续盈"}).astype(np.float32)
    pre["is_neg"] = pre["PREDICT_TYPE"].isin({"预减", "首亏", "增亏", "略减", "续亏"}).astype(np.float32)
    pre = pre.sort_values(["cj", "ai", "rd", "IS_LATEST"], kind="mergesort").drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)
    pre["qm"] = pre["rd"].str.slice(5, 10).map({"03-31": 1, "06-30": 2, "09-30": 3, "12-31": 4}).fillna(4).astype(np.float64)

    pre_amp = np.full((M_out, N), np.nan, dtype=np.float32)
    pre_tight = np.full((M_out, N), np.nan, dtype=np.float32)
    pre_imp_np = np.full((M_out, N), np.nan, dtype=np.float32)
    pre_lve = np.zeros((M_out, N), dtype=np.float32)
    pre_niu = np.zeros((M_out, N), dtype=np.float32)
    pre_pos = np.zeros((M_out, N), dtype=np.float32)
    pre_neg = np.zeros((M_out, N), dtype=np.float32)
    pre_narrow = np.zeros((M_out, N), dtype=np.float32)
    pre_fresh = np.zeros((M_out, N), dtype=np.float32)
    pre_decel = np.full((M_out, N), np.nan, dtype=np.float32)

    for cj, g in pre.groupby("cj", sort=False):
        ais = g["ai"].to_numpy(np.int32)
        p0 = np.searchsorted(out_all_pos, ais, side="left")
        amps = g["amp_mid"].to_numpy(np.float32)
        tgs = g["tight"].to_numpy(np.float32)
        imn = (g["amt_mid"] * (4.0 / g["qm"])).to_numpy(np.float32)
        lvs, nks, pss, ngs, nrw = [g[x].to_numpy(np.float32) for x in ("is_lvezeng", "is_niukui", "is_pos", "is_neg", "narrow_beat")]
        for k in range(len(ais)):
            i0 = int(p0[k])
            if i0 >= M_out:
                continue
            hi_ai = min(int(ais[k + 1]) if k + 1 < len(ais) else (int(ais[k]) + 90), int(ais[k]) + 90)
            i1 = int(np.searchsorted(out_all_pos, hi_ai, side="left"))
            if i1 <= i0:
                continue
            sl = slice(i0, i1)
            if np.isfinite(amps[k]):
                pre_amp[sl, int(cj)] = np.clip(amps[k], -150.0, 500.0)
            if np.isfinite(tgs[k]):
                pre_tight[sl, int(cj)] = tgs[k]
            if np.isfinite(imn[k]):
                pre_imp_np[sl, int(cj)] = imn[k]
            pre_lve[sl, int(cj)] = lvs[k]
            pre_niu[sl, int(cj)] = nks[k]
            pre_pos[sl, int(cj)] = pss[k]
            pre_neg[sl, int(cj)] = ngs[k]
            pre_narrow[sl, int(cj)] = nrw[k]
            sgn = 1.0 if pss[k] > 0.5 else (-1.0 if ngs[k] > 0.5 else 0.0)
            pre_fresh[sl, int(cj)] = np.exp(-(out_all_pos[sl] - ais[k]).astype(np.float32) / 20.0) * sgn
            if k > 0 and np.isfinite(amps[k]) and np.isfinite(amps[k - 1]):
                pre_decel[sl, int(cj)] = amps[k] - amps[k - 1]
    for k_p, a_p in [
        ("pre_amp", pre_amp), ("pre_tight", pre_tight), ("pre_imp_np", pre_imp_np),
        ("pre_lve", pre_lve), ("pre_niu", pre_niu), ("pre_pos", pre_pos),
        ("pre_neg", pre_neg), ("pre_narrow", pre_narrow), ("pre_fresh", pre_fresh), ("pre_decel", pre_decel),
    ]:
        ds.put(k_p, a_p)
    del pre, pre_amp, pre_tight, pre_imp_np, pre_lve, pre_niu, pre_pos, pre_neg, pre_narrow, pre_fresh, pre_decel
    gc.collect()

    # Stream MAINOP_PRODUCT_PIT safely batch-by-batch
    pf_cb = pq.ParquetFile(DATA_DIR / "a_concept_business_pit.parquet")
    cb_parts = []
    junk_kw = ("其他", "抵销", "合计", "小计", "未分配", "补充")
    for b in pf_cb.iter_batches(batch_size=80_000, columns=["record_type", "pit_avail_date", "report_date", "notice_date_imputed", "code", "item_name", "revenue_pct", "gross_margin", "mainop_type"], use_threads=False):
        sub_df = b.to_pandas()
        sub_df = sub_df[(sub_df["record_type"] == "MAINOP_PRODUCT_PIT") & (sub_df["mainop_type"].astype(str) == "2") & (sub_df["notice_date_imputed"] == 0) & (sub_df["pit_avail_date"].astype(str) <= cutoff)]
        if not sub_df.empty:
            sub_df = sub_df.copy()
            sub_df["code6"] = _norm_code6(sub_df["code"])
            sub_df = sub_df[sub_df["code6"].isin(c6_j)]
            if not sub_df.empty:
                is_junk = sub_df["item_name"].fillna("").apply(lambda x: any(k in str(x) for k in junk_kw) or str(x).strip() == "")
                sub_df = sub_df[~is_junk]
                if not sub_df.empty:
                    cb_parts.append(sub_df[["code6", "pit_avail_date", "report_date", "item_name", "revenue_pct", "gross_margin"]])
        del sub_df
    del pf_cb
    pa.default_memory_pool().release_unused()
    cb = pd.concat(cb_parts, ignore_index=True) if cb_parts else pd.DataFrame(columns=["code6", "pit_avail_date", "report_date", "item_name", "revenue_pct", "gross_margin"])
    del cb_parts
    cb = cb.sort_values(["code6", "pit_avail_date", "report_date", "revenue_pct", "item_name"], ascending=[True, True, True, False, True], kind="mergesort")

    mo_rows = []
    for c6, grp in cb.groupby("code6", sort=False):
        seen_items: set[str] = set()
        n_prior = 0
        prev_hi, prev_2nd = np.nan, np.nan
        for (pav, rdt), sub in grp.groupby(["pit_avail_date", "report_date"], sort=False):
            items = sub["item_name"].astype(str).tolist()
            revs = pd.to_numeric(sub["revenue_pct"], errors="coerce").fillna(0.0).to_numpy(np.float64)
            gms = pd.to_numeric(sub["gross_margin"], errors="coerce").to_numpy(np.float64)
            tot = float(np.sum(revs))
            if tot <= 0:
                continue
            rn = revs / tot
            hi_sh = float(np.sum(rn[np.isfinite(gms) & (gms >= 0.30)]))
            w_gm = float(np.sum(rn[np.isfinite(gms)] * gms[np.isfinite(gms)])) if np.isfinite(gms).any() else np.nan
            hhi = float(np.sum(rn * rn))
            sr = np.sort(rn)[::-1]
            sec_sh = float(sr[1]) if len(sr) >= 2 else 0.0
            if n_prior >= 2:
                new_sh = float(sum(rv for it, rv in zip(items, rn) if it not in seen_items))
                hi_chg = (hi_sh - prev_hi) if np.isfinite(prev_hi) else np.nan
                sec_chg = (sec_sh - prev_2nd) if np.isfinite(prev_2nd) else np.nan
                mo_rows.append((c6, str(pav)[:10], str(rdt)[:10], hhi, hi_sh, hi_chg, sec_chg, new_sh, w_gm))
            seen_items.update(items)
            n_prior += 1
            prev_hi, prev_2nd = hi_sh, sec_sh
    del cb
    mo_df = pd.DataFrame(mo_rows, columns=["code6", "pav", "rdt", "mo_hhi", "mo_higm_sh", "mo_higm_chg", "mo_sec_chg", "mo_new_sh", "mo_wgm"])
    mo_df = mo_df.sort_values(["code6", "pav", "rdt"], kind="mergesort").drop_duplicates(["code6", "pav"], keep="last").reset_index(drop=True)
    mo_cols = ["mo_hhi", "mo_higm_sh", "mo_higm_chg", "mo_sec_chg", "mo_new_sh", "mo_wgm"]
    n_mo = len(mo_df)
    mo_val = np.full((n_mo + 1, len(mo_cols)), np.nan, dtype=np.float32)
    if n_mo > 0:
        mo_val[:n_mo] = mo_df[mo_cols].to_numpy(np.float32)
    mo_ptr = _build_pointer_index(dates_all, c6_j, n_mo, mo_df["code6"], mo_df["pav"].to_numpy("<U10"), out_all_pos)
    ds.put("mo_val_mat", mo_val)
    ds.put("mo_rep_idx", mo_ptr)
    ds.put_meta("mo_f_idx", {c: i for i, c in enumerate(mo_cols)})
    del mo_df, mo_val, mo_ptr
    gc.collect()


def build_3stmt_and_ind_store(
    ctx: dict,
    ds: DiskArrayStore,
    trad_base_daily: np.ndarray,
    sw2_daily: np.ndarray,
    sw3_daily: np.ndarray,
    vocab: dict,
    out_idx: np.ndarray | None,
) -> None:
    """Build 3-statement PIT pointer store + SW2/SW3 supply contraction & peer growth medians."""
    cutoff, dates_all, c6_j = ctx["cutoff"], ctx["dates_all"], ctx["c6_to_j"]
    i16, T_ev = ctx["i16"], ctx["T_ev"]
    eval_ev_rows = np.arange(T_ev, dtype=np.int32) if out_idx is None else out_idx
    out_all_pos = i16 + eval_ev_rows

    u_code6, u_nd, val_mat, f_idx = _extract_stmt_valmat(cutoff, c6_j)
    n_u = len(u_code6)
    all_ev_pos = i16 + np.arange(T_ev, dtype=np.int32)
    rep_daily = _build_pointer_index(dates_all, c6_j, n_u, u_code6, u_nd, all_ev_pos)
    del u_code6, u_nd
    gc.collect()

    n_sw2, n_sw3 = len(vocab["sw2"]), len(vocab["sw3"])
    unk2, unk3 = vocab["unk2"], vocab["unk3"]

    sw2_cx_fa = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_cx_yoy = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_cip_yoy = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_cip_qoq = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_fcip_yoy = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_rev_t = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)
    sw2_gp_med = np.full((T_ev, n_sw2), np.nan, dtype=np.float32)

    sw3_cx_yoy = np.full((T_ev, n_sw3), np.nan, dtype=np.float32)
    sw3_cip_yoy = np.full((T_ev, n_sw3), np.nan, dtype=np.float32)
    sw3_rev_t = np.full((T_ev, n_sw3), np.nan, dtype=np.float32)
    sw3_cnt = np.full((T_ev, n_sw3), np.nan, dtype=np.float32)

    c_fa, c_cx, c_cx4 = f_idx["fa_yi"], f_idx["cap_t_yi"], f_idx["cap_t_l4_yi"]
    c_cp, c_cp1, c_cp4 = f_idx["cip_yi"], f_idx["cip_l1_yi"], f_idx["cip_l4_yi"]
    c_fc, c_fc4, c_rv, c_gpy = f_idx["fcip_yi"], f_idx["fcip_l4_yi"], f_idx["rev_t_yi"], f_idx["gp_t_yoy"]

    for t in range(T_ev):
        m = trad_base_daily[t]
        if not m.any():
            continue
        rm = val_mat[rep_daily[t, m]]
        fa_t, cx_t, cx4_t = rm[:, c_fa], rm[:, c_cx], rm[:, c_cx4]
        cp_t, cp1_t, cp4_t = rm[:, c_cp], rm[:, c_cp1], rm[:, c_cp4]
        fc_t, fc4_t, rv_t, gpy_t = rm[:, c_fc], rm[:, c_fc4], rm[:, c_rv], rm[:, c_gpy]

        def _agg_g(g_vec, n_g):
            ok_g = (g_vec != (unk2 if n_g == n_sw2 else unk3)) & (g_vec >= 0)
            if not ok_g.any():
                return None
            gv = g_vec[ok_g].astype(np.int32)
            cnts = np.bincount(gv, minlength=n_g)
            def bs(val, cond):
                ok = cond[ok_g] & np.isfinite(val[ok_g])
                if not ok.any():
                    return np.zeros(n_g, dtype=np.float64), np.zeros(n_g, dtype=np.int32)
                return np.bincount(gv[ok], weights=val[ok_g][ok].astype(np.float64), minlength=n_g), np.bincount(gv[ok], minlength=n_g)
            return gv, cnts, bs

        res2 = _agg_g(sw2_daily[t, m], n_sw2)
        if res2 is not None:
            _, cnt2, bs2 = res2
            s1, n1 = bs2(cx_t, (fa_t > 0) & np.isfinite(cx_t))
            s0, _ = bs2(fa_t, (fa_t > 0) & np.isfinite(cx_t))
            ok = (cnt2 >= 5) & (n1 >= 5) & (s0 > 1.0)
            sw2_cx_fa[t, ok] = (s1[ok] / s0[ok]).astype(np.float32)

            for mat_out, v1, v0, flr in [
                (sw2_cx_yoy, cx_t, cx4_t, 0.5), (sw2_cip_yoy, cp_t, cp4_t, 0.5),
                (sw2_cip_qoq, cp_t, cp1_t, 0.5), (sw2_fcip_yoy, fc_t, fc4_t, 1.0),
            ]:
                mc = np.isfinite(v1) & np.isfinite(v0) & (v0 > 0)
                sa, nc = bs2(v1, mc)
                sb, _ = bs2(v0, mc)
                okc = (cnt2 >= 5) & (nc >= 5) & (sb > flr)
                mat_out[t, okc] = np.clip(sa[okc] / sb[okc] - 1.0, -0.8, 3.0).astype(np.float32)

            srv, nrv = bs2(rv_t, np.isfinite(rv_t) & (rv_t > 0))
            ok_rv = (cnt2 >= 5) & (nrv >= 5) & (srv > 1.0)
            sw2_rev_t[t, ok_rv] = srv[ok_rv].astype(np.float32)

            mgp = (sw2_daily[t, m] != unk2) & (sw2_daily[t, m] >= 0) & np.isfinite(gpy_t)
            if mgp.any():
                g_m = sw2_daily[t, m][mgp].astype(np.int32)
                ord_g = np.argsort(g_m, kind="mergesort")
                gs, vs = g_m[ord_g], gpy_t[mgp][ord_g]
                brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
                for s_i, e_i in zip(np.concatenate(([0], brk)), np.concatenate((brk, [len(gs)]))):
                    if e_i - s_i >= 4:
                        sw2_gp_med[t, int(gs[s_i])] = np.float32(np.median(vs[s_i:e_i]))

        res3 = _agg_g(sw3_daily[t, m], n_sw3)
        if res3 is not None:
            _, cnt3, bs3 = res3
            sw3_cnt[t, cnt3 >= 1] = cnt3[cnt3 >= 1].astype(np.float32)
            for mat_out, v1, v0 in [(sw3_cx_yoy, cx_t, cx4_t), (sw3_cip_yoy, cp_t, cp4_t)]:
                mc = np.isfinite(v1) & np.isfinite(v0) & (v0 > 0)
                sa, nc = bs3(v1, mc)
                sb, _ = bs3(v0, mc)
                okc = (cnt3 >= 3) & (nc >= 3) & (sb > 0.3)
                mat_out[t, okc] = np.clip(sa[okc] / sb[okc] - 1.0, -0.8, 3.0).astype(np.float32)
            srv3, nrv3 = bs3(rv_t, np.isfinite(rv_t) & (rv_t > 0))
            ok_rv3 = (cnt3 >= 3) & (nrv3 >= 3) & (srv3 > 0.5)
            sw3_rev_t[t, ok_rv3] = srv3[ok_rv3].astype(np.float32)

    sw2_cx_pct3y = rolling_rank_pct(sw2_cx_fa, 756, min_p=126)
    sw2_cip_down_q = np.zeros((T_ev, n_sw2), dtype=np.float32)
    for t in range(T_ev):
        for j in range(n_sw2):
            if not np.isfinite(sw2_cip_qoq[t, j]):
                continue
            st_k = 0
            for qk in range(10):
                tk = t - qk * 63
                if tk < 0 or not np.isfinite(sw2_cip_qoq[tk, j]) or sw2_cip_qoq[tk, j] >= 0:
                    break
                st_k += 1
            sw2_cip_down_q[t, j] = float(st_k)

    ds.put("stmt_val_mat", val_mat)
    ds.put("stmt_rep_idx", sel_rows(rep_daily, out_idx).copy())
    ds.put_meta("stmt_f_idx", f_idx)
    del rep_daily, val_mat
    for k_arr, v_arr in [
        ("sw2_cx_fa", sw2_cx_fa), ("sw2_cx_pct3y", sw2_cx_pct3y), ("sw2_cx_yoy", sw2_cx_yoy),
        ("sw2_cip_yoy", sw2_cip_yoy), ("sw2_cip_down_q", sw2_cip_down_q), ("sw2_fcip_yoy", sw2_fcip_yoy),
        ("sw2_rev_t", sw2_rev_t), ("sw2_gp_med", sw2_gp_med),
        ("sw3_cx_yoy", sw3_cx_yoy), ("sw3_cip_yoy", sw3_cip_yoy), ("sw3_rev_t", sw3_rev_t), ("sw3_cnt", sw3_cnt),
    ]:
        ds.put(k_arr, sel_rows(v_arr, out_idx).copy())
    del sw2_cx_fa, sw2_cx_pct3y, sw2_cx_yoy, sw2_cip_yoy, sw2_cip_qoq, sw2_cip_down_q, sw2_fcip_yoy, sw2_rev_t, sw2_gp_med
    del sw3_cx_yoy, sw3_cip_yoy, sw3_rev_t, sw3_cnt
    gc.collect()

    _build_fp_pre_mainop_store(ctx, ds, out_all_pos)
    check_mem("Store_3Stmt_Pre_Mainop")


def build_pm_fh_cninfo_store(
    ctx: dict,
    ds: DiskArrayStore,
    sw2_out: np.ndarray,
    vocab: dict,
    out_idx: np.ndarray | None,
) -> None:
    """Build Top50 PM (`prev_year_top50_pit` + `aux_2015` 12Q lookback + rank density + SW2 PM exodus),
    Broad Fund Holdings (global calendar zero-exit), and CNINFO Corporate Actions (active windows only)."""
    cutoff, dates_all, dates_ev, c6_j = ctx["cutoff"], ctx["dates_all"], ctx["dates_ev"], ctx["c6_to_j"]
    i16, T_ev, N = ctx["i16"], ctx["T_ev"], ctx["N"]
    eval_ev_rows = np.arange(T_ev, dtype=np.int32) if out_idx is None else out_idx
    out_all_pos = i16 + eval_ev_rows
    M_out = len(out_all_pos)

    # 1. Top50 PM strictly `prev_year_top50_pit` (with 2015 aux for 12Q/4Q warm-start)
    pm_cols = ["fund_code", "year", "quarter", "pit_avail_date", "rank_in_fund", "stock_code", "is_ashare", "nav_weight_pct", "shares_wan", "is_new_entry", "shares_qoq_pct", "weight_chg_pp", "is_heavy_add"]
    pm_m = pd.read_parquet(DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet", columns=pm_cols)
    pm_a = pd.read_parquet(V3_PM_DIR / "aux_2015_pm_holdings_pit.parquet", columns=pm_cols)
    pm = pd.concat([pm_a, pm_m], ignore_index=True)
    del pm_m, pm_a
    pm["pav"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
    pm = pm[(pm["pav"] <= cutoff) & pm["is_ashare"].astype(bool)].copy()
    pm["code6"] = _norm_code6(pm["stock_code"])
    pm["fund_code"] = pm["fund_code"].astype(str).str.strip().str.zfill(6)
    pm["q_num"] = pm["quarter"].astype(str).str.slice(-1).astype(np.int32)
    pm["q_idx"] = pm["year"].astype(np.int32) * 4 + pm["q_num"]
    pm = pm.sort_values(["q_idx", "fund_code", "code6", "rank_in_fund"], kind="mergesort").drop_duplicates(["q_idx", "fund_code", "code6"], keep="first")

    r_m = pd.read_parquet(DATA_DIR / "top50_pm_roster_by_year_2016_2026.parquet", columns=["year", "fund_code"])
    r_a = pd.read_parquet(V3_PM_DIR / "aux_2015_top50_pm_roster.parquet", columns=["year", "fund_code"])
    ros = pd.concat([r_a, r_m], ignore_index=True)
    roster_yr = {int(y): set(g["fund_code"].astype(str).str.strip().str.zfill(6)) for y, g in ros.groupby("year")}
    del r_m, r_a, ros

    q_cal = pm[["q_idx", "year", "pav"]].drop_duplicates("q_idx").sort_values(["pav", "q_idx"]).reset_index(drop=True)
    q_list = q_cal["q_idx"].to_numpy(np.int32)
    q_pav = q_cal["pav"].to_numpy("<U10")

    # Build (q_idx, fund_code) -> stock stats dict
    hqf: dict[tuple[int, str], dict[str, tuple]] = {}
    for (qi, fc), g in pm.groupby(["q_idx", "fund_code"], sort=False):
        hqf[(int(qi), fc)] = {
            c6: (float(wt) if np.isfinite(wt) else 0.0, float(sh) if np.isfinite(sh) else 0.0,
                 float(wc) if np.isfinite(wc) else np.nan, float(sq) if np.isfinite(sq) else np.nan,
                 int(bool(ne)), int(bool(ha)), int(rk))
            for c6, wt, sh, wc, sq, ne, ha, rk in zip(
                g["code6"], g["nav_weight_pct"], g["shares_wan"], g["weight_chg_pp"],
                g["shares_qoq_pct"], g["is_new_entry"], g["is_heavy_add"], g["rank_in_fund"]
            )
        }
    del pm
    gc.collect()

    q_stats: dict[int, dict[str, tuple[float, ...]]] = {}
    top30_q: dict[int, set[str]] = {}
    for qi in q_list:
        yr = int((qi - 1) // 4)
        rp = roster_yr.get(2015 if yr == 2015 else yr - 1, set())
        stocks = set()
        for f in rp:
            if (int(qi), f) in hqf: stocks.update(hqf[(int(qi), f)].keys())
            if (int(qi - 1), f) in hqf: stocks.update(hqf[(int(qi - 1), f)].keys())
        sq_map: dict[str, tuple[float, ...]] = {}
        rank_list = []
        for c6 in stocks:
            cnt, wts, wmx, wchg_f, red, add, n_new, n_hvy, r_conv_sum, r_conv_n = 0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0.0, 0
            for f in rp:
                cur = hqf.get((int(qi), f), {}).get(c6)
                prv = hqf.get((int(qi - 1), f), {}).get(c6)
                if cur is not None:
                    cnt += 1
                    wt, sh, _, sq, ine, iha, rk = cur
                    wts += wt
                    if wt > wmx: wmx = wt
                    if prv is not None:
                        wchg_f += (wt - prv[0])
                        if (prv[1] > 0 and sh < prv[1] - 1e-6) or (np.isfinite(sq) and sq < -0.5):
                            red += 1
                        elif (prv[1] > 0 and sh > prv[1] + 1e-6) or (np.isfinite(sq) and sq > 0.5):
                            add += 1
                    else:
                        wchg_f += wt
                        n_new += 1
                        add += 1
                    if iha: n_hvy += 1
                    if ine or iha or prv is None:
                        r_conv_sum += float(max(0, 11 - rk))
                        r_conv_n += 1
                elif prv is not None:
                    wchg_f -= prv[0]
                    red += 1
            avg_wt = (wts / cnt) if cnt > 0 else 0.0
            nh = sum(1 for f in rp if (c6 in hqf.get((int(qi), f), {}) and ((hqf[(int(qi), f)][c6][5] == 1) or (hqf.get((int(qi - 1), f), {}).get(c6) is None))))
            rc_dens = (r_conv_sum / r_conv_n) if r_conv_n > 0 else 0.0
            sq_map[c6] = (float(cnt), float(wts), float(avg_wt), float(wmx), float(wchg_f), float(red), float(add), float(n_new), float(n_hvy), float(nh), float(rc_dens), float(len(rp)))
            if cnt > 0:
                rank_list.append((-cnt, -wts, c6))
        q_stats[int(qi)] = sq_map
        rank_list.sort()
        top30_q[int(qi)] = {x[2] for x in rank_list[:30]}
    del hqf
    gc.collect()

    # Map quarterly stats onto out_all_pos (eval grid >= 2016)
    pm_q_ev = [(int(q), str(av)) for q, av in zip(q_list, q_pav) if int((q - 1) // 4) >= 2016]
    pm_avail_arr = np.array([x[1] for x in pm_q_ev], dtype="<U10")
    pm_q_ids = [x[0] for x in pm_q_ev]
    pm_ai_all = np.searchsorted(dates_all, pm_avail_arr, side="right").astype(np.int32)

    pm_fields = [
        "cur_pm", "prev1_pm", "prev4_max_pm", "pk12_pm", "pk_2_12_pm",
        "in_t30_now", "t30_cnt_4q", "was_t30_2_12q", "q_since_t30",
        "pm_drop_pk", "cur_wt_sum", "cur_avg_wt", "cur_max_wt", "pk12_wt", "wt_drop_pk",
        "nh_ratio", "cur_wchg", "prev1_wchg", "prev2_wchg", "avg_wt_qoq",
        "pm_readd_clr", "rank_conv", "n_filed", "pm_nh_cnt", "pm_new_cnt", "pm_red_cnt", "pm_net_red",
    ]
    pm_arrs = {f: np.zeros((M_out, N), dtype=np.float32) for f in pm_fields}
    for f in ("q_since_t30",):
        pm_arrs[f].fill(99.0)

    # Also track SW2 total PM holdings and QoQ ratio per quarter on eval rows
    n_sw2, unk2 = len(vocab["sw2"]), vocab["unk2"]
    sw2_pm_tot = np.zeros((M_out, n_sw2), dtype=np.float32)
    sw2_pm_prev = np.zeros((M_out, n_sw2), dtype=np.float32)
    sw2_pm_wchg = np.zeros((M_out, n_sw2), dtype=np.float32)

    p_q_pos = np.searchsorted(out_all_pos, pm_ai_all, side="left")
    for idx_q, qi in enumerate(pm_q_ids):
        i0 = int(p_q_pos[idx_q])
        if i0 >= M_out:
            continue
        i1 = int(p_q_pos[idx_q + 1]) if (idx_q + 1 < len(pm_q_ids)) else M_out
        if i1 <= i0:
            continue
        sl = slice(i0, i1)
        smap = q_stats[qi]
        smap_p1 = q_stats.get(qi - 1, {})
        smap_p2 = q_stats.get(qi - 2, {})
        for c6, cj in c6_j.items():
            cur = smap.get(c6, (0.0,)*12)
            cnt, wts, awt, mwt, wch, red, add, nnew, nhvy, nh, rcd, nfl = cur
            p1 = smap_p1.get(c6, (0.0,)*12)
            p2 = smap_p2.get(c6, (0.0,)*12)
            hist = [q_stats.get(qi - k, {}).get(c6, (0.0,)*12) for k in range(12)]
            h_cnt = [h[0] for h in hist]
            h_wt = [h[1] for h in hist]
            h_t30 = [c6 in top30_q.get(qi - k, set()) for k in range(12)]
            pk12 = max(h_cnt)
            pk2_12 = max(h_cnt[1:])
            pkwt12 = max(h_wt)
            t30_ix = [kk for kk, flg in enumerate(h_t30) if flg]

            pm_arrs["cur_pm"][sl, cj] = cnt
            pm_arrs["prev1_pm"][sl, cj] = p1[0]
            pm_arrs["prev4_max_pm"][sl, cj] = max(h_cnt[1:5])
            pm_arrs["pk12_pm"][sl, cj] = pk12
            pm_arrs["pk_2_12_pm"][sl, cj] = pk2_12
            pm_arrs["in_t30_now"][sl, cj] = 1.0 if h_t30[0] else 0.0
            pm_arrs["t30_cnt_4q"][sl, cj] = float(sum(h_t30[:4]))
            pm_arrs["was_t30_2_12q"][sl, cj] = 1.0 if any(h_t30[1:]) else 0.0
            pm_arrs["q_since_t30"][sl, cj] = float(t30_ix[0]) if t30_ix else 99.0
            pm_arrs["pm_drop_pk"][sl, cj] = ((pk12 - cnt) / pk12) if pk12 > 0 else 0.0
            pm_arrs["cur_wt_sum"][sl, cj] = wts
            pm_arrs["cur_avg_wt"][sl, cj] = awt
            pm_arrs["cur_max_wt"][sl, cj] = mwt
            pm_arrs["pk12_wt"][sl, cj] = pkwt12
            pm_arrs["wt_drop_pk"][sl, cj] = ((pkwt12 - wts) / pkwt12) if pkwt12 > 0.01 else 0.0
            pm_arrs["nh_ratio"][sl, cj] = (nh / cnt) if cnt > 0 else 0.0
            pm_arrs["cur_wchg"][sl, cj] = wch
            pm_arrs["prev1_wchg"][sl, cj] = p1[4]
            pm_arrs["prev2_wchg"][sl, cj] = p2[4]
            pm_arrs["avg_wt_qoq"][sl, cj] = awt - p1[2]
            pm_arrs["pm_readd_clr"][sl, cj] = (cnt - p1[0]) if (pk12 >= 6 and p1[0] <= 3) else 0.0
            pm_arrs["rank_conv"][sl, cj] = rcd
            pm_arrs["n_filed"][sl, cj] = nfl
            pm_arrs["pm_nh_cnt"][sl, cj] = nh
            pm_arrs["pm_new_cnt"][sl, cj] = nnew
            pm_arrs["pm_red_cnt"][sl, cj] = red
            pm_arrs["pm_net_red"][sl, cj] = red - add

    ht_cum_out = np.maximum.accumulate(
        load_raw_slice(ctx, "has_trade", eval_only=False).astype(np.uint8), axis=0
    )[out_all_pos].astype(bool)

    for t in range(M_out):
        s2 = sw2_out[t]
        ok = ht_cum_out[t] & (s2 != unk2) & (s2 >= 0)
        if ok.any():
            g = s2[ok].astype(np.int32)
            sw2_pm_tot[t] = np.bincount(g, weights=pm_arrs["cur_pm"][t, ok], minlength=n_sw2).astype(np.float32)
            sw2_pm_prev[t] = np.bincount(g, weights=pm_arrs["prev1_pm"][t, ok], minlength=n_sw2).astype(np.float32)
            sw2_pm_wchg[t] = np.bincount(g, weights=pm_arrs["cur_wchg"][t, ok], minlength=n_sw2).astype(np.float32)

    for k, arr in pm_arrs.items():
        ds.put(f"pm_{k}", arr)
    ds.put("sw2_pm_tot", sw2_pm_tot)
    ds.put("sw2_pm_prev", sw2_pm_prev)
    ds.put("sw2_pm_wchg", sw2_pm_wchg)
    del pm_arrs, q_stats, top30_q, sw2_pm_tot, sw2_pm_prev, sw2_pm_wchg, ht_cum_out
    gc.collect()

    # 2. Broad Fund Holdings (`a_fund_holdings_pit_2015_2026.parquet`, global calendar zero-exit reindex)
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_pct_float", "fund_cnt_yoy", "hold_pct_float_yoy"],
    )
    fh["pav"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
    fh["rd"] = fh["report_date"].astype(str).str.slice(0, 10)
    fh = fh[fh["pav"] <= cutoff].copy()
    fh["code6"] = _norm_code6(fh["code"])
    fh = fh[fh["code6"].isin(c6_j)].copy()
    fh["avail_int"] = date_str_to_int(fh["pav"].to_numpy())
    fh["rep_int"] = date_str_to_int(fh["rd"].to_numpy())
    fh["is_fq"] = fh["rd"].str.slice(5, 10).isin(["06-30", "12-31"]).astype(np.float32)

    fh_cal = fh[["rep_int", "avail_int", "pav"]].drop_duplicates().sort_values(["avail_int", "rep_int"])
    g_reps_all = fh_cal["rep_int"].to_numpy(np.int32)
    g_pav_all = fh_cal["pav"].to_numpy("<U10")
    fh = fh.sort_values(["code6", "avail_int", "rep_int"], kind="mergesort").drop_duplicates(["code6", "rep_int"], keep="last")

    fh_fields = ["fc", "fcy", "hpf", "hpfy", "fc_semi", "hpf_semi", "hpf_semi_p2q", "fc_p2q", "hpf_p2q"]
    fh_mats = {k: np.zeros((M_out, N), dtype=np.float32) for k in fh_fields}
    for k in ("fc_semi", "hpf_semi", "hpf_semi_p2q"):
        fh_mats[k].fill(np.nan)

    for c6, g in fh.groupby("code6", sort=False):
        cj = c6_j.get(c6)
        if cj is None:
            continue
        ri_a = g["rep_int"].to_numpy(np.int32)
        pos0 = int(np.searchsorted(g_reps_all, ri_a[0]))
        gr = g_reps_all[pos0:]
        gp = g_pav_all[pos0:]
        ml = len(gr)
        fc_v = g["fund_cnt"].to_numpy(np.float32)
        fcy_v = g["fund_cnt_yoy"].to_numpy(np.float32)
        hpf_v = g["hold_pct_float"].to_numpy(np.float32)
        hpfy_v = g["hold_pct_float_yoy"].to_numpy(np.float32)
        fq_v = g["is_fq"].to_numpy(np.float32)

        o_fc, o_fcy, o_hpf, o_hpfy = np.zeros(ml, np.float32), np.zeros(ml, np.float32), np.zeros(ml, np.float32), np.zeros(ml, np.float32)
        o_fcs, o_hpfs = np.full(ml, np.nan, np.float32), np.full(ml, np.nan, np.float32)
        o_fq = np.isin(gr % 10000, [630, 1231]).astype(np.float32)
        rmap = {int(r): k for k, r in enumerate(ri_a)}
        lfs, lhs = np.nan, np.nan
        for j, rr in enumerate(gr):
            k = rmap.get(int(rr), -1)
            if k >= 0:
                o_fc[j], o_fcy[j], o_hpf[j], o_hpfy[j] = fc_v[k], fcy_v[k], hpf_v[k], hpfy_v[k]
                if fq_v[k] > 0.5:
                    lfs, lhs = fc_v[k], hpf_v[k]
            elif o_fq[j] > 0.5:
                lfs, lhs = np.float32(0.0), np.float32(0.0)
            o_fcs[j], o_hpfs[j] = lfs, lhs

        # Write onto out_all_pos using searchsorted(dates_all, gp, side='right')
        ai_q = np.searchsorted(dates_all, gp, side="right").astype(np.int32)
        p_out = np.searchsorted(out_all_pos, ai_q, side="left")
        for j in range(ml):
            i0 = int(p_out[j])
            if i0 >= M_out:
                continue
            i1 = int(p_out[j + 1]) if j + 1 < ml else M_out
            if i1 <= i0:
                continue
            sl = slice(i0, i1)
            fh_mats["fc"][sl, cj] = o_fc[j]
            fh_mats["fcy"][sl, cj] = o_fcy[j]
            fh_mats["hpf"][sl, cj] = o_hpf[j]
            fh_mats["hpfy"][sl, cj] = o_hpfy[j]
            fh_mats["fc_semi"][sl, cj] = o_fcs[j]
            fh_mats["hpf_semi"][sl, cj] = o_hpfs[j]
            if j >= 2:
                fh_mats["fc_p2q"][sl, cj] = o_fc[j - 2]
                fh_mats["hpf_p2q"][sl, cj] = o_hpf[j - 2]
                fh_mats["hpf_semi_p2q"][sl, cj] = o_hpfs[j - 2]
    for k, arr in fh_mats.items():
        ds.put(f"fh_{k}", arr)
    del fh, fh_mats
    gc.collect()

    # 3. CNINFO Corporate Actions (`?mode=ro`, active windows 2021-01-04..2021-06-30 & 2025-01-01..cutoff)
    t_tr0 = int(np.searchsorted(dates_ev, "2021-01-04", side="left"))
    t_tr1 = int(np.searchsorted(dates_ev, "2021-06-30", side="right")) - 1
    t_oos0 = int(np.searchsorted(dates_ev, "2025-01-01", side="left"))
    act_cn = np.zeros(T_ev, dtype=bool)
    if t_tr1 >= t_tr0 and t_tr0 < T_ev:
        act_cn[t_tr0 : min(t_tr1 + 1, T_ev)] = True
    if t_oos0 < T_ev:
        act_cn[t_oos0:] = True

    ev_names = ["bb_cancel", "bb_exec", "bb_plan", "inc_exec", "inc_plan", "reduce", "pledge", "div_impl"]
    ev_i = {k: i for i, k in enumerate(ev_names)}
    ev_day = np.zeros((len(ev_names), T_ev, N), dtype=np.uint8)
    con = sqlite_ro(DATA_DIR / "cninfo_notices_5y_pit.db")
    sql = """
        SELECT sec_code, title, pub_datetime_cst, trade_date_avail
        FROM notices
        WHERE trade_date_avail <= ?
          AND ((trade_date_avail >= '2021-01-04' AND trade_date_avail <= '2021-06-30')
            OR (trade_date_avail >= '2025-01-01'))
          AND (title LIKE '%回购%' OR title LIKE '%增持%' OR title LIKE '%减持%'
               OR title LIKE '%质押%' OR title LIKE '%权益分派实施%' OR title LIKE '%分红实施%' OR title LIKE '%利润分配实施%')
    """
    re_inc = re.compile(r"限制性股票|股票期权|股权激励|员工持股|业绩补偿|业绩承诺|对赌|行权|理财|可转债|债券|信托")
    for sec, title, pub_dt, tda in con.execute(sql, (cutoff,)):
        cj = c6_j.get(str(sec).zfill(6))
        if cj is None or not title:
            continue
        t_pos = int(np.searchsorted(dates_ev, str(tda)[:10], side="left"))
        if pub_dt and len(pub_dt) >= 19 and pub_dt[:10] == str(tda)[:10] and pub_dt[11:19] > "15:00:00":
            t_pos += 1
        if t_pos < 0 or t_pos >= T_ev or not act_cn[t_pos]:
            continue
        def _add(k: str):
            ei = ev_i[k]
            if ev_day[ei, t_pos, cj] < 250:
                ev_day[ei, t_pos, cj] += 1
        if "减持" in title: _add("reduce")
        if "质押" in title: _add("pledge")
        if ("权益分派实施" in title) or ("分红实施" in title) or ("利润分配实施" in title): _add("div_impl")
        if "回购" in title and not re_inc.search(title):
            if "注销" in title: _add("bb_cancel")
            elif ("完成" in title) or ("实施结果" in title) or ("进展" in title): _add("bb_exec")
            elif any(w in title for w in ("回购方案", "回购股份方案", "拟回购", "提议回购", "回购计划")): _add("bb_plan")
        if "增持" in title:
            if any(w in title for w in ("完成", "结果", "进展", "实施")): _add("inc_exec")
            elif any(w in title for w in ("增持计划", "拟增持", "倡议")): _add("inc_plan")
    con.close()

    act_sl = act_cn[eval_ev_rows]
    # Causal rolling sums (60d, 90d, 120d) per type, NaN strictly outside active DB windows!
    for win, cols_need in [(60, ("reduce", "pledge", "div_impl")), (90, ("bb_exec", "bb_plan", "inc_exec", "inc_plan", "reduce")), (120, ("bb_cancel",))]:
        for k in cols_need:
            cs = np.cumsum(ev_day[ev_i[k]].astype(np.float32), axis=0)
            rs = cs.copy()
            rs[win:] = cs[win:] - cs[:-win]
            rs_sl = rs[eval_ev_rows].copy()
            rs_sl[~act_sl] = np.nan
            ds.put(f"cn_{k}_{win}", rs_sl)
            del cs, rs, rs_sl
    del ev_day
    gc.collect()
    check_mem("Store_PM_FH_Cninfo")

"""PIT fundamental, holdings, PM, broker, heat, and social crowd builders for S3 Stage 1."""
from __future__ import annotations

import gc
import re
import sqlite3
from collections import deque
import numpy as np
import pandas as pd

from s3_pit_hygiene import (
    DATA_DIR,
    EM_IND_TO_SW2,
    PATCHES_DIR,
    PM_DIR,
    TECH_TMT_SW1,
    assert_broker_pit_hygiene,
    assert_fund_holdings_pit_hygiene,
    assert_preannounce_pit_hygiene,
    assert_rss_budget,
    assert_stmt_pit_hygiene,
)


def _date_to_int(s: pd.Series) -> np.ndarray:
    """Convert YYYY-MM-DD strings/timestamps to int32 YYYYMMDD cleanly."""
    dt = pd.to_datetime(s, errors="coerce")
    vals = (dt.dt.year.fillna(0).astype(np.int32) * 10000
            + dt.dt.month.fillna(0).astype(np.int32) * 100
            + dt.dt.day.fillna(0).astype(np.int32))
    return vals.to_numpy(dtype=np.int32)


def _norm_code6(s: pd.Series) -> pd.Series:
    return s.astype(str).str.split(".").str[0].str.strip().str.zfill(6)


def _causal_sliding_hist_p95(
    counts: np.ndarray,
    active_dates_mask: np.ndarray,
    win_days: int = 250,
    cap: int = 200,
    min_pos_obs: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal trailing-win_days cross-sectional positive-obs p95 rank & flag.

    counts: shape (T, N) int32
    active_dates_mask: shape (T,) bool (only dates inside DB coverage compute percentiles)
    Returns (pct_rank[T, N] float32 in [0,1] or NaN outside coverage, p95_flag[T, N] float32).
    """
    n_t, n_s = counts.shape
    pct_out = np.full((n_t, n_s), np.nan, dtype=np.float32)
    flag_out = np.full((n_t, n_s), np.nan, dtype=np.float32)
    hist_ring = np.zeros((win_days, cap + 1), dtype=np.int32)
    roll_hist = np.zeros(cap + 1, dtype=np.int32)
    ring_idx = 0

    for t in range(n_t):
        if not active_dates_mask[t]:
            continue
        row = counts[t]
        pos = row[row > 0]
        # Remove oldest day before adding today so window is [t-win_days+1 .. t]
        roll_hist -= hist_ring[ring_idx]
        day_hist = np.zeros(cap + 1, dtype=np.int32)
        if len(pos) > 0:
            clipped = np.clip(pos, 1, cap)
            bc = np.bincount(clipped, minlength=cap + 1)[: cap + 1]
            day_hist = bc.astype(np.int32)
        hist_ring[ring_idx] = day_hist
        roll_hist += day_hist
        ring_idx = (ring_idx + 1) % win_days

        tot_pos = int(roll_hist[1:].sum())
        pct_row = np.zeros(n_s, dtype=np.float32)
        flag_row = np.zeros(n_s, dtype=np.float32)
        if tot_pos >= min_pos_obs:
            cdf = np.cumsum(roll_hist).astype(np.float64) / float(tot_pos)
            # p95 threshold: smallest c>=1 with cdf[c] >= 0.95
            thresh_arr = np.flatnonzero(cdf[1:] >= 0.95)
            p95_val = int(thresh_arr[0] + 1) if len(thresh_arr) > 0 else cap
            pos_idx = np.flatnonzero(row > 0)
            if len(pos_idx) > 0:
                cvals = np.clip(row[pos_idx], 1, cap)
                pct_row[pos_idx] = cdf[cvals].astype(np.float32)
                flag_row[pos_idx] = (row[pos_idx] >= p95_val).astype(np.float32)
        else:
            pos_idx = np.flatnonzero(row >= 2)
            if len(pos_idx) > 0:
                pct_row[pos_idx] = 0.96
                flag_row[pos_idx] = 1.0
        pct_out[t] = pct_row
        flag_out[t] = flag_row
    return pct_out, flag_out


def load_sw2021_map(cutoff_date: str | None) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build per-code6 causal SW1/SW2 arrays (start_int, sw1_arr, sw2_arr) covering pre-2021 SW2014 + 2021+ SW2021."""
    import sys
    from s3_pit_hygiene import SHARED_AUDIT_DIR
    sa_str = str(SHARED_AUDIT_DIR)
    if sa_str not in sys.path:
        sys.path.insert(0, sa_str)
    from pit_kill_switch_v4 import SW2014_P4, SW_P2

    sw = pd.read_parquet(PATCHES_DIR / "sw_2021_pit_clean.parquet")
    sw["code6"] = _norm_code6(sw["code"])
    sw["start_str"] = sw["start_date"].fillna("1990-01-01").astype(str).str.slice(0, 10)
    if cutoff_date:
        sw = sw[sw["start_str"] <= cutoff_date].copy()
    sw["start_int"] = _date_to_int(sw["start_str"])
    ic_arr = sw["industry_code"].fillna("").astype(str).tolist()
    s1_raw = sw["sw1"].tolist()
    s2_raw = sw["sw2"].tolist()
    s1_clean, s2_clean = [], []
    for ic, s1, s2 in zip(ic_arr, s1_raw, s2_raw):
        if pd.notna(s1) and str(s1).strip():
            v1 = str(s1).strip()
        else:
            v1 = SW2014_P4.get(ic[:4], SW_P2.get(ic[:2], "未知"))
        v2 = str(s2).strip() if (pd.notna(s2) and str(s2).strip()) else v1
        s1_clean.append(v1)
        s2_clean.append(v2)
    sw["sw1_eff"] = s1_clean
    sw["sw2_eff"] = s2_clean
    sw = sw.sort_values(["code6", "start_int"]).drop_duplicates(["code6", "start_int"], keep="last")
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6, g in sw.groupby("code6", sort=False):
        out[c6] = (
            g["start_int"].to_numpy(dtype=np.int32),
            g["sw1_eff"].to_numpy(dtype=object),
            g["sw2_eff"].to_numpy(dtype=object),
        )
    del sw
    gc.collect()
    return out


def build_statements_and_preannounce_pit(
    cutoff_date: str | None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict]:
    """De-accumulate YTD 3-statements strictly by NOTICE_DATE<=T (keep is_restated==1) & attach preannounce."""
    cols_st = [
        "code", "secucode", "report_date", "NOTICE_DATE", "is_restated", "REPORT_TYPE",
        "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST",
        "RESEARCH_EXPENSE", "SALE_EXPENSE", "MANAGE_EXPENSE",
        "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT",
        "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET",
        "INVENTORY", "CONTRACT_LIAB", "ADVANCE_RECEIVABLES", "contract_liab_eff",
    ]
    st = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=cols_st)
    st["notice_str"] = pd.to_datetime(st["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    if cutoff_date:
        st = st[st["notice_str"] <= cutoff_date].copy()
    audit_st = assert_stmt_pit_hygiene(st, cutoff_date)

    st["code6"] = _norm_code6(st["code"])
    st["rep_str"] = pd.to_datetime(st["report_date"]).dt.strftime("%Y-%m-%d")
    st["rep_yr"] = st["rep_str"].str.slice(0, 4).astype(np.int32)
    q_map = {"03-31": 1, "06-30": 2, "09-30": 3, "12-31": 4}
    st["q_num"] = st["rep_str"].str.slice(5, 10).map(q_map).fillna(0).astype(np.int32)
    st = st[st["q_num"] > 0].copy()
    st["q_idx"] = st["rep_yr"] * 4 + st["q_num"]
    st["notice_int"] = _date_to_int(st["notice_str"])
    st["rep_int"] = _date_to_int(st["rep_str"])

    st["rev_ytd"] = st["TOTAL_OPERATE_INCOME"].fillna(st["OPERATE_INCOME"]).astype(np.float64)
    st["cost_ytd"] = st["OPERATE_COST"].astype(np.float64)
    st["np_ytd"] = st["PARENT_NETPROFIT"].astype(np.float64)
    st["dnp_ytd"] = st["DEDUCT_PARENT_NETPROFIT"].astype(np.float64)
    st["ocf_ytd"] = st["NETCASH_OPERATE"].astype(np.float64)
    st["capex_ytd"] = st["CONSTRUCT_LONG_ASSET"].astype(np.float64)
    # Keep NaN on pre-2018Q3 RESEARCH_EXPENSE; sum available opex components when all 3 or Sale+Manage exist
    has_sm = st["SALE_EXPENSE"].notna() | st["MANAGE_EXPENSE"].notna()
    st["opex_ytd"] = np.where(
        has_sm,
        st["SALE_EXPENSE"].fillna(0.0) + st["MANAGE_EXPENSE"].fillna(0.0) + st["RESEARCH_EXPENSE"].fillna(0.0),
        np.nan,
    )
    st["rd_ytd"] = st["RESEARCH_EXPENSE"].astype(np.float64)
    cl_fallback = st["CONTRACT_LIAB"].fillna(0.0) + st["ADVANCE_RECEIVABLES"].fillna(0.0)
    both_cl_nan = st["CONTRACT_LIAB"].isna() & st["ADVANCE_RECEIVABLES"].isna()
    cl_fb = np.where(both_cl_nan, np.nan, cl_fallback)
    st["cl_eff"] = st["contract_liab_eff"].fillna(pd.Series(cl_fb, index=st.index)).astype(np.float64)
    st["inv_bs"] = st["INVENTORY"].astype(np.float64)

    st = st.sort_values(["code6", "q_idx", "notice_int"]).drop_duplicates(["code6", "q_idx"], keep="first").reset_index(drop=True)

    # Pure causal per-stock lookup: quarter target_q is visible to (q_idx, notice_int) ONLY if notice[target_q] <= notice_int.
    # Never use groupby().shift(k) on q_idx order, because late-filed intermediate quarters (e.g. 2024Q1 filed in 2025)
    # would otherwise change shift(k) positions backwards in time!
    ytd_cols = ["rev_ytd", "cost_ytd", "np_ytd", "dnp_ytd", "ocf_ytd", "capex_ytd", "opex_ytd", "rd_ytd"]
    q_cols = ["rev_q", "cost_q", "np_q", "dnp_q", "ocf_q", "capex_q", "opex_q", "rd_q"]
    ttm_pairs = [("rev_q", "rev_ttm"), ("np_q", "np_ttm"), ("dnp_q", "dnp_ttm"), ("ocf_q", "ocf_ttm"), ("capex_q", "capex_ttm")]
    n_st = len(st)
    q_data: dict[str, np.ndarray] = {c: np.full(n_st, np.nan, dtype=np.float64) for c in q_cols}
    ttm_data: dict[str, np.ndarray] = {tc: np.full(n_st, np.nan, dtype=np.float64) for _, tc in ttm_pairs}
    derived_cols = [
        "rev_q_yoy", "rev_q_qoq", "np_q_yoy", "np_ytd_yoy", "dnp_q_yoy", "dnp_q_qoq",
        "deduct_np_ratio_q", "gm_q", "gm_q_qoq", "gm_q_yoy",
        "inv_yoy", "neg_inv_scissors", "inv_minus_rev_yoy", "inv_turn_q", "inv_turn_yoy_chg",
        "opex_ratio_q", "opex_ratio_q_yoy", "opex_ratio_q_qoq", "rd_ratio_q",
        "capex_to_rev_q", "capex_to_rev_ttm", "cl_yoy", "cl_qoq",
        "ocf_to_ni_q", "ocf_to_ni_ttm",
    ]
    drv_data: dict[str, np.ndarray] = {c: np.full(n_st, np.nan, dtype=np.float64) for c in derived_cols}

    c6_arr = st["code6"].to_numpy(dtype=object)
    qi_arr = st["q_idx"].to_numpy(dtype=np.int32)
    qn_arr = st["q_num"].to_numpy(dtype=np.int32)
    ni_arr = st["notice_int"].to_numpy(dtype=np.int32)
    ytd_arrs = {yc: st[yc].to_numpy(dtype=np.float64) for yc in ytd_cols}
    inv_arr = st["inv_bs"].to_numpy(dtype=np.float64)
    cl_arr = st["cl_eff"].to_numpy(dtype=np.float64)

    def _sg(curr_v: float, base_v: float) -> float:
        if not (np.isfinite(curr_v) and np.isfinite(base_v)):
            return np.nan
        den = abs(base_v)
        if den <= 1e5:
            return np.nan
        v = (curr_v - base_v) / den
        return 20.0 if v > 20.0 else (-5.0 if v < -5.0 else v)

    def _clip(v: float, lo: float, hi: float) -> float:
        if not np.isfinite(v):
            return np.nan
        return hi if v > hi else (lo if v < lo else v)

    # Partition contiguous sorted code6 slices in O(N)
    if n_st > 0:
        bounds = np.flatnonzero(c6_arr[1:] != c6_arr[:-1]) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [n_st]))
    else:
        starts = np.empty(0, dtype=np.int64)
        ends = np.empty(0, dtype=np.int64)

    for s0, s1 in zip(starts, ends):
        q_to_pos: dict[int, int] = {}
        for pos in range(int(s0), int(s1)):
            q_to_pos[int(qi_arr[pos])] = pos

        # Pass 1: de-accumulate YTD -> _q strictly using causal notice_int <= curr_notice_int
        for pos in range(int(s0), int(s1)):
            qi = int(qi_arr[pos])
            qn = int(qn_arr[pos])
            ni = int(ni_arr[pos])
            if qn == 1:
                for yc, qc in zip(ytd_cols, q_cols):
                    q_data[qc][pos] = ytd_arrs[yc][pos]
            else:
                p1 = q_to_pos.get(qi - 1, -1)
                if p1 >= 0 and int(ni_arr[p1]) <= ni:
                    for yc, qc in zip(ytd_cols, q_cols):
                        if qc == "rd_q":
                            v0 = ytd_arrs["rd_ytd"][pos]
                            v1 = ytd_arrs["rd_ytd"][p1]
                            if np.isfinite(v0) and np.isfinite(v1):
                                q_data["rd_q"][pos] = v0 - v1
                        else:
                            q_data[qc][pos] = ytd_arrs[yc][pos] - ytd_arrs[yc][p1]

        # Pass 2: causal TTM, single-quarter ratios, and avg_inv turnover
        for pos in range(int(s0), int(s1)):
            qi = int(qi_arr[pos])
            ni = int(ni_arr[pos])
            p1 = q_to_pos.get(qi - 1, -1)
            p2 = q_to_pos.get(qi - 2, -1)
            p3 = q_to_pos.get(qi - 3, -1)
            has_p1 = p1 >= 0 and int(ni_arr[p1]) <= ni
            has_4 = has_p1 and (p2 >= 0 and int(ni_arr[p2]) <= ni) and (p3 >= 0 and int(ni_arr[p3]) <= ni)
            if has_4:
                for qc, tc in ttm_pairs:
                    arr_q = q_data[qc]
                    ttm_data[tc][pos] = arr_q[pos] + arr_q[p1] + arr_q[p2] + arr_q[p3]

            rev_v = q_data["rev_q"][pos]
            cost_v = q_data["cost_q"][pos]
            np_v = q_data["np_q"][pos]
            dnp_v = q_data["dnp_q"][pos]
            ocf_v = q_data["ocf_q"][pos]
            cap_v = q_data["capex_q"][pos]
            opex_v = q_data["opex_q"][pos]
            rd_v = q_data["rd_q"][pos]
            rev_ttm_v = ttm_data["rev_ttm"][pos]
            np_ttm_v = ttm_data["np_ttm"][pos]

            if np.isfinite(rev_v) and rev_v > 1e5:
                if np.isfinite(cost_v):
                    drv_data["gm_q"][pos] = _clip((rev_v - cost_v) / rev_v, -1.0, 1.0)
                if np.isfinite(opex_v):
                    drv_data["opex_ratio_q"][pos] = _clip(opex_v / rev_v, -0.5, 2.0)
                if np.isfinite(rd_v):
                    drv_data["rd_ratio_q"][pos] = _clip(rd_v / rev_v, -0.1, 1.5)
                if np.isfinite(cap_v):
                    drv_data["capex_to_rev_q"][pos] = _clip(cap_v / rev_v, -0.2, 5.0)
            if np.isfinite(rev_ttm_v) and rev_ttm_v > 1e5 and np.isfinite(ttm_data["capex_ttm"][pos]):
                drv_data["capex_to_rev_ttm"][pos] = _clip(ttm_data["capex_ttm"][pos] / rev_ttm_v, -0.2, 5.0)
            if np.isfinite(np_v) and abs(np_v) > 1e5 and np.isfinite(dnp_v):
                drv_data["deduct_np_ratio_q"][pos] = _clip(dnp_v / abs(np_v), -5.0, 5.0)
            if np.isfinite(np_v) and np_v > 1e5 and np.isfinite(ocf_v):
                drv_data["ocf_to_ni_q"][pos] = _clip(ocf_v / np_v, -10.0, 10.0)
            if np.isfinite(np_ttm_v) and np_ttm_v > 1e5 and np.isfinite(ttm_data["ocf_ttm"][pos]):
                drv_data["ocf_to_ni_ttm"][pos] = _clip(ttm_data["ocf_ttm"][pos] / np_ttm_v, -10.0, 10.0)
            if has_p1 and np.isfinite(cost_v):
                avg_i = 0.5 * (inv_arr[pos] + inv_arr[p1])
                if np.isfinite(avg_i) and avg_i > 1e5:
                    drv_data["inv_turn_q"][pos] = cost_v / avg_i

        # Pass 3: causal YoY (q_idx-4 with notice <= ni) & QoQ (q_idx-1 with notice <= ni)
        for pos in range(int(s0), int(s1)):
            qi = int(qi_arr[pos])
            ni = int(ni_arr[pos])
            p1 = q_to_pos.get(qi - 1, -1)
            p4 = q_to_pos.get(qi - 4, -1)
            if p1 >= 0 and int(ni_arr[p1]) <= ni:
                drv_data["rev_q_qoq"][pos] = _sg(q_data["rev_q"][pos], q_data["rev_q"][p1])
                drv_data["dnp_q_qoq"][pos] = _sg(q_data["dnp_q"][pos], q_data["dnp_q"][p1])
                drv_data["cl_qoq"][pos] = _sg(cl_arr[pos], cl_arr[p1])
                drv_data["gm_q_qoq"][pos] = drv_data["gm_q"][pos] - drv_data["gm_q"][p1]
                drv_data["opex_ratio_q_qoq"][pos] = drv_data["opex_ratio_q"][pos] - drv_data["opex_ratio_q"][p1]
            if p4 >= 0 and int(ni_arr[p4]) <= ni:
                ry = _sg(q_data["rev_q"][pos], q_data["rev_q"][p4])
                iy = _sg(inv_arr[pos], inv_arr[p4])
                drv_data["rev_q_yoy"][pos] = ry
                drv_data["np_q_yoy"][pos] = _sg(q_data["np_q"][pos], q_data["np_q"][p4])
                drv_data["np_ytd_yoy"][pos] = _sg(ytd_arrs["np_ytd"][pos], ytd_arrs["np_ytd"][p4])
                drv_data["dnp_q_yoy"][pos] = _sg(q_data["dnp_q"][pos], q_data["dnp_q"][p4])
                drv_data["inv_yoy"][pos] = iy
                drv_data["cl_yoy"][pos] = _sg(cl_arr[pos], cl_arr[p4])
                drv_data["gm_q_yoy"][pos] = drv_data["gm_q"][pos] - drv_data["gm_q"][p4]
                drv_data["opex_ratio_q_yoy"][pos] = drv_data["opex_ratio_q"][pos] - drv_data["opex_ratio_q"][p4]
                drv_data["neg_inv_scissors"][pos] = ry - iy
                drv_data["inv_minus_rev_yoy"][pos] = iy - ry
                drv_data["inv_turn_yoy_chg"][pos] = drv_data["inv_turn_q"][pos] - drv_data["inv_turn_q"][p4]

    for c, arr in ttm_data.items():
        st[c] = arr
    for c, arr in drv_data.items():
        st[c] = arr

    # Sort by (notice_int, rep_int) so same-day Q1 & prior annual filing picks latest report_date!
    st = st.sort_values(["code6", "notice_int", "rep_int"]).drop_duplicates(["code6", "notice_int"], keep="last")
    # Enforce monotonic latest report_date if rare retroactive restatement had earlier rep_int on later notice_int
    stmt_cols = [
        "rev_q_yoy", "rev_q_qoq", "np_q_yoy", "np_ytd_yoy", "dnp_q_yoy", "dnp_q_qoq",
        "deduct_np_ratio_q", "gm_q", "gm_q_qoq", "gm_q_yoy",
        "inv_yoy", "neg_inv_scissors", "inv_minus_rev_yoy", "inv_turn_yoy_chg",
        "opex_ratio_q", "opex_ratio_q_yoy", "opex_ratio_q_qoq", "rd_ratio_q",
        "capex_to_rev_q", "capex_to_rev_ttm", "cl_yoy", "cl_qoq",
        "ocf_to_ni_q", "ocf_to_ni_ttm", "dnp_ttm", "rev_ttm",
    ]
    stmt_map: dict[str, dict[str, np.ndarray]] = {}
    for c6, g in st.groupby("code6", sort=False):
        d = {
            "notice_int": g["notice_int"].to_numpy(dtype=np.int32),
            "rep_int": g["rep_int"].to_numpy(dtype=np.int32),
        }
        for c in stmt_cols:
            d[c] = g[c].to_numpy(dtype=np.float32)
        stmt_map[c6] = d
    del st
    gc.collect()

    # Earnings preannouncements strictly filtered to 归属于上市公司股东的净利润
    pre = pd.read_parquet(
        DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "PREDICT_FINANCE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER"],
    )
    pre = pre[pre["PREDICT_FINANCE"] == "归属于上市公司股东的净利润"].copy()
    pre["notice_str"] = pd.to_datetime(pre["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    if cutoff_date:
        pre = pre[pre["notice_str"] <= cutoff_date].copy()
    audit_pre = assert_preannounce_pit_hygiene(pre, cutoff_date)

    pre["code6"] = _norm_code6(pre["SECURITY_CODE"])
    pre["notice_int"] = _date_to_int(pre["notice_str"])
    pre["rep_int"] = _date_to_int(pre["REPORT_DATE"])
    lo = pre["ADD_AMP_LOWER"].astype(np.float64)
    hi = pre["ADD_AMP_UPPER"].astype(np.float64)
    pre["preann_amp_mid"] = np.where(lo.notna() & hi.notna(), 0.5 * (lo + hi), np.where(lo.notna(), lo, hi))
    bad_types = {"预减", "首亏", "增亏", "续亏", "略减"}
    severe_types = {"预减", "首亏", "增亏", "续亏"}
    pre["preann_is_neg_type"] = pre["PREDICT_TYPE"].isin(bad_types).astype(np.float32)
    pre["preann_is_severe_type"] = pre["PREDICT_TYPE"].isin(severe_types).astype(np.float32)
    pre = pre.sort_values(["code6", "notice_int", "rep_int"]).drop_duplicates(["code6", "notice_int"], keep="last")

    pre_map: dict[str, dict[str, np.ndarray]] = {}
    for c6, g in pre.groupby("code6", sort=False):
        n_int = g["notice_int"].to_numpy(dtype=np.int32)
        amp = g["preann_amp_mid"].to_numpy(dtype=np.float32)
        neg = g["preann_is_neg_type"].to_numpy(dtype=np.float32)
        sev = g["preann_is_severe_type"].to_numpy(dtype=np.float32)
        r_int = g["rep_int"].to_numpy(dtype=np.int32)
        # Compare preann_amp_mid (pct) against latest statement np_ytd_yoy * 100 visible <= notice_int
        decel_gt15 = np.zeros(len(g), dtype=np.float32)
        decel_pp = np.full(len(g), np.nan, dtype=np.float32)
        sm = stmt_map.get(c6)
        if sm is not None:
            idx = np.searchsorted(sm["notice_int"], n_int, side="right") - 1
            for k in range(len(g)):
                if idx[k] >= 0:
                    prev_pct = float(sm["np_ytd_yoy"][idx[k]]) * 100.0
                    if np.isfinite(prev_pct) and np.isfinite(amp[k]):
                        dpp = float(amp[k]) - prev_pct
                        decel_pp[k] = np.float32(dpp)
                        if dpp < -15.0:
                            decel_gt15[k] = 1.0
        bad_flag = ((sev > 0.5) | (decel_gt15 > 0.5)).astype(np.float32)
        pre_map[c6] = {
            "notice_int": n_int,
            "rep_int": r_int,
            "preann_amp_mid": amp,
            "preann_decel_pp": decel_pp,
            "preann_is_neg_type": neg,
            "preann_bad_exit_flag": bad_flag,
        }
    del pre
    gc.collect()
    assert_rss_budget(tag="stmt_preann")
    return stmt_map, pre_map, {"stmt": audit_st, "preann": audit_pre}


def build_fund_and_top50_pm_pit(
    cutoff_date: str | None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict]:
    """Build PIT fund holdings (YoY/semi-annual safe) & prev-year Top50 PM consensus/net-reduce/fresh-face."""
    # 1. a_fund_holdings_pit_2015_2026 (Q1/Q3=top10 vs Q2/Q4=full; forbid blind QoQ across Q1/Q3 vs Q2/Q4)
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=[
            "code", "report_date", "pit_avail_date",
            "fund_cnt", "hold_pct_float", "fund_cnt_yoy", "hold_pct_float_yoy",
        ],
    )
    fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
    fh["report_date"] = fh["report_date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        fh = fh[fh["pit_avail_date"] <= cutoff_date].copy()
    fh["code6"] = _norm_code6(fh["code"])
    fh["avail_int"] = _date_to_int(fh["pit_avail_date"])
    fh["rep_int"] = _date_to_int(fh["report_date"])
    fh["q_num"] = fh["report_date"].str.slice(5, 10).map({"03-31": 1, "06-30": 2, "09-30": 3, "12-31": 4}).fillna(0).astype(np.int8)
    fh["is_full_q"] = fh["q_num"].isin([2, 4]).astype(np.float32)

    # Global quarterly calendar for zeroing out stocks exited completely on a newer global filing date
    fh_cal = (
        fh[["rep_int", "avail_int"]]
        .drop_duplicates()
        .sort_values(["avail_int", "rep_int"])
    )
    fh_cal_avail = fh_cal["avail_int"].to_numpy(dtype=np.int32)
    fh_cal_rep = fh_cal["rep_int"].to_numpy(dtype=np.int32)

    fh = fh.sort_values(["code6", "avail_int", "rep_int"]).drop_duplicates(["code6", "rep_int"], keep="last")
    fh_map: dict[str, dict[str, np.ndarray]] = {}
    for c6, g in fh.groupby("code6", sort=False):
        r_ints = g["rep_int"].to_numpy(dtype=np.int32)
        a_ints = g["avail_int"].to_numpy(dtype=np.int32)
        fc = g["fund_cnt"].to_numpy(dtype=np.float32)
        fcy = g["fund_cnt_yoy"].to_numpy(dtype=np.float32)
        hpf = g["hold_pct_float"].to_numpy(dtype=np.float32)
        hpfy = g["hold_pct_float_yoy"].to_numpy(dtype=np.float32)
        is_fq = g["is_full_q"].to_numpy(dtype=np.float32)
        # Reindex onto global filing calendar from stock's first seen quarter onward so exits drop to 0
        pos0 = int(np.searchsorted(fh_cal_rep, r_ints[0]))
        g_reps = fh_cal_rep[pos0:]
        g_avails = fh_cal_avail[pos0:]
        m_len = len(g_reps)
        out_fc = np.zeros(m_len, dtype=np.float32)
        out_fcy = np.zeros(m_len, dtype=np.float32)
        out_hpf = np.zeros(m_len, dtype=np.float32)
        out_hpfy = np.zeros(m_len, dtype=np.float32)
        out_fq = np.isin(g_reps % 10000, [630, 1231]).astype(np.float32)
        # Semi-annual full-holdings ONLY series (Q2/Q4 carried forward causally across Q1/Q3)
        out_fc_semi = np.full(m_len, np.nan, dtype=np.float32)
        out_hpf_semi = np.full(m_len, np.nan, dtype=np.float32)
        idx_map = {int(r): k for k, r in enumerate(r_ints)}
        last_fc_semi = np.nan
        last_hpf_semi = np.nan
        for j, rr in enumerate(g_reps):
            k = idx_map.get(int(rr), -1)
            if k >= 0:
                out_fc[j] = fc[k]
                out_fcy[j] = fcy[k]
                out_hpf[j] = hpf[k]
                out_hpfy[j] = hpfy[k]
                if is_fq[k] > 0.5:
                    last_fc_semi = fc[k]
                    last_hpf_semi = hpf[k]
            else:
                if out_fq[j] > 0.5:
                    last_fc_semi = np.float32(0.0)
                    last_hpf_semi = np.float32(0.0)
            out_fc_semi[j] = last_fc_semi
            out_hpf_semi[j] = last_hpf_semi
        # Guarantee monotonic avail_int (keep last on duplicate avail dates)
        _, uniq_idx = np.unique(g_avails[::-1], return_index=True)
        keep_idx = np.sort(m_len - 1 - uniq_idx)
        fh_map[c6] = {
            "avail_int": g_avails[keep_idx],
            "fund_cnt": out_fc[keep_idx],
            "fund_cnt_yoy": out_fcy[keep_idx],
            "hold_pct_float": out_hpf[keep_idx],
            "hold_pct_float_yoy": out_hpfy[keep_idx],
            "fund_cnt_semi": out_fc_semi[keep_idx],
            "hold_pct_float_semi": out_hpf_semi[keep_idx],
            "is_full_q": out_fq[keep_idx],
        }

    # 2. Top50 PM holdings strictly using prev_year_top50_pit (roster[Y-1] -> zero lookahead!)
    pm_cols = [
        "fund_code", "year", "quarter", "report_date", "pit_avail_date",
        "rank_in_fund", "stock_code", "is_ashare", "nav_weight_pct", "shares_wan",
        "is_new_entry", "shares_qoq_pct", "weight_chg_pp", "is_heavy_add",
    ]
    pm_main = pd.read_parquet(DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet", columns=pm_cols)
    pm_aux = pd.read_parquet(PM_DIR / "aux_2015_pm_holdings_pit.parquet", columns=pm_cols)
    pm = pd.concat([pm_main, pm_aux], ignore_index=True)
    del pm_main, pm_aux
    pm["pit_avail_date"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
    pm["report_date"] = pm["report_date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        pm = pm[pm["pit_avail_date"] <= cutoff_date].copy()
    audit_holdings = assert_fund_holdings_pit_hygiene(fh, pm, cutoff_date)
    del fh
    gc.collect()

    pm = pm[pm["is_ashare"].astype(bool)].copy()
    pm["code6"] = _norm_code6(pm["stock_code"])
    pm["fund_code"] = pm["fund_code"].astype(str).str.strip().str.zfill(6)
    pm["q_num"] = pm["quarter"].str.slice(-1).astype(np.int32)
    pm["q_idx"] = pm["year"].astype(np.int32) * 4 + pm["q_num"]
    pm["avail_int"] = _date_to_int(pm["pit_avail_date"])
    pm = pm.sort_values(["q_idx", "fund_code", "code6", "rank_in_fund"]).drop_duplicates(
        ["q_idx", "fund_code", "code6"], keep="first"
    )

    r_main = pd.read_parquet(DATA_DIR / "top50_pm_roster_by_year_2016_2026.parquet", columns=["year", "fund_code"])
    r_aux = pd.read_parquet(PM_DIR / "aux_2015_top50_pm_roster.parquet", columns=["year", "fund_code"])
    roster_df = pd.concat([r_aux, r_main], ignore_index=True)
    roster_by_yr = {
        int(y): set(g["fund_code"].astype(str).str.strip().str.zfill(6))
        for y, g in roster_df.groupby("year")
    }
    del r_main, r_aux, roster_df

    # Global PM quarter table
    pm_cal = (
        pm[["q_idx", "year", "avail_int"]]
        .drop_duplicates("q_idx")
        .sort_values(["avail_int", "q_idx"])
    )
    pm_q_list = pm_cal["q_idx"].to_numpy(dtype=np.int32)
    pm_avail_list = pm_cal["avail_int"].to_numpy(dtype=np.int32)

    # Index raw holdings by (q_idx, fund_code) -> dict[code6, (wt, shares, wt_chg, sh_qoq, is_new, is_heavy)]
    holdings_by_qf: dict[tuple[int, str], dict[str, tuple[float, float, float, float, int, int]]] = {}
    for (qi, fc_id), g in pm.groupby(["q_idx", "fund_code"], sort=False):
        d_stock = {}
        for c6, wt, sh, wchg, sqoq, ine, iha in zip(
            g["code6"], g["nav_weight_pct"], g["shares_wan"],
            g["weight_chg_pp"], g["shares_qoq_pct"], g["is_new_entry"], g["is_heavy_add"]
        ):
            d_stock[c6] = (
                float(wt) if np.isfinite(wt) else 0.0,
                float(sh) if np.isfinite(sh) else 0.0,
                float(wchg) if np.isfinite(wchg) else np.nan,
                float(sqoq) if np.isfinite(sqoq) else np.nan,
                int(bool(ine)),
                int(bool(iha)),
            )
        holdings_by_qf[(int(qi), fc_id)] = d_stock
    del pm
    gc.collect()

    # Build quarterly stats per (q_idx >= 2015*4+1, code6); 2015 Qs are retained strictly for 4Q fresh-face lookback
    q_stock_stats: dict[int, dict[str, tuple[float, ...]]] = {}
    for qi in pm_q_list:
        yr = int((qi - 1) // 4)
        if yr < 2015:
            continue
        roster_prev_yr = roster_by_yr.get(2015 if yr == 2015 else yr - 1, set())
        # Collect all stocks held by roster_prev_yr in qi OR qi-1 (so full exits count cleanly!)
        stocks_active: set[str] = set()
        for f in roster_prev_yr:
            if (int(qi), f) in holdings_by_qf:
                stocks_active.update(holdings_by_qf[(int(qi), f)].keys())
            if (int(qi - 1), f) in holdings_by_qf:
                stocks_active.update(holdings_by_qf[(int(qi - 1), f)].keys())
        stats_q: dict[str, tuple[float, ...]] = {}
        for c6 in stocks_active:
            cnt = 0
            wt_sum = 0.0
            wt_chg_curr = 0.0
            wt_chg_full = 0.0
            red_cnt = 0
            add_cnt = 0
            new_cnt = 0
            hvy_cnt = 0
            prev_cnt = 0
            for f in roster_prev_yr:
                cur = holdings_by_qf.get((int(qi), f), {}).get(c6)
                prv = holdings_by_qf.get((int(qi - 1), f), {}).get(c6)
                if prv is not None:
                    prev_cnt += 1
                if cur is not None:
                    cnt += 1
                    wt, sh, wchg, sqoq, ine, iha = cur
                    wt_sum += wt
                    if np.isfinite(wchg):
                        wt_chg_curr += wchg
                    if prv is not None:
                        p_wt, p_sh, _, _, _, _ = prv
                        wt_chg_full += (wt - p_wt)
                        if (p_sh > 0 and sh < p_sh - 1e-6) or (np.isfinite(sqoq) and sqoq < -0.5):
                            red_cnt += 1
                        elif (p_sh > 0 and sh > p_sh + 1e-6) or (np.isfinite(sqoq) and sqoq > 0.5):
                            add_cnt += 1
                    else:
                        wt_chg_full += wt
                        new_cnt += 1
                        add_cnt += 1
                    if iha:
                        hvy_cnt += 1
                elif prv is not None:
                    p_wt, _, _, _, _, _ = prv
                    wt_chg_full -= p_wt
                    red_cnt += 1
            stats_q[c6] = (
                float(cnt),
                float(wt_sum),
                float(wt_chg_curr if cnt > 0 else wt_chg_full),
                float(wt_chg_full),
                float(red_cnt),
                float(add_cnt),
                float(red_cnt - add_cnt),
                float(new_cnt),
                float(hvy_cnt),
                float(cnt - prev_cnt),
            )
        q_stock_stats[int(qi)] = stats_q
    del holdings_by_qf
    gc.collect()

    # Build 2015-Q1..Q4 baseline counts for fresh-face lookback on 2016-Q1
    # Note: for 2016-Q1..Q4, prior 4 quarters include 2015-Q1..Q4 from aux_2015 roster
    pm_q_ev = [int(q) for q, a in zip(pm_q_list, pm_avail_list) if int((q - 1) // 4) >= 2016]
    pm_avail_ev = [int(a) for q, a in zip(pm_q_list, pm_avail_list) if int((q - 1) // 4) >= 2016]
    # Include 2015-held stocks too so 2016 YoY / prev4q_max_cnt are identical whether re-bought in 2025/2026 or not
    all_pm_codes: set[str] = set()
    for d_q in q_stock_stats.values():
        all_pm_codes.update(d_q.keys())
    audit_holdings["pm_global_avail_ints"] = [int(x) for x in pm_avail_ev]

    pm_map: dict[str, dict[str, np.ndarray]] = {}
    avail_arr = np.array(pm_avail_ev, dtype=np.int32)
    q_arr = np.array(pm_q_ev, dtype=np.int32)
    nq = len(q_arr)
    for c6 in all_pm_codes:
        cnt_a = np.zeros(nq, dtype=np.float32)
        wt_a = np.zeros(nq, dtype=np.float32)
        wchg_a = np.zeros(nq, dtype=np.float32)
        wchg_f_a = np.zeros(nq, dtype=np.float32)
        red_a = np.zeros(nq, dtype=np.float32)
        add_a = np.zeros(nq, dtype=np.float32)
        nred_a = np.zeros(nq, dtype=np.float32)
        new_a = np.zeros(nq, dtype=np.float32)
        hvy_a = np.zeros(nq, dtype=np.float32)
        qoq_a = np.zeros(nq, dtype=np.float32)
        for j, qi in enumerate(pm_q_ev):
            tup = q_stock_stats[qi].get(c6)
            if tup is not None:
                cnt_a[j], wt_a[j], wchg_a[j], wchg_f_a[j], red_a[j], add_a[j], nred_a[j], new_a[j], hvy_a[j], qoq_a[j] = tup
        yoy_a = np.full(nq, np.nan, dtype=np.float32)
        prev4_max = np.zeros(nq, dtype=np.float32)
        for j, qi in enumerate(pm_q_ev):
            tup_yoy = q_stock_stats.get(int(qi) - 4, {}).get(c6)
            if tup_yoy is not None or int(qi) - 4 in q_stock_stats:
                prev_yoy_cnt = float(tup_yoy[0]) if tup_yoy is not None else 0.0
                yoy_a[j] = np.float32(cnt_a[j] - prev_yoy_cnt)
            p4_vals = [
                float(q_stock_stats.get(int(qi) - k, {}).get(c6, (0.0,))[0])
                for k in range(1, 5)
            ]
            prev4_max[j] = np.float32(max(p4_vals) if p4_vals else 0.0)
        fresh_a = ((cnt_a >= 1.0) & (prev4_max <= 0.0)).astype(np.float32)
        pm_map[c6] = {
            "avail_int": avail_arr,
            "top50_pm_cnt": cnt_a,
            "top50_pm_cnt_qoq": qoq_a,
            "top50_pm_cnt_yoy": yoy_a,
            "top50_pm_wt_sum": wt_a,
            "top50_pm_wt_chg_pp": wchg_a,
            "top50_pm_wt_chg_full_pp": wchg_f_a,
            "top50_pm_reduce_cnt": red_a,
            "top50_pm_add_cnt": add_a,
            "top50_pm_net_reduce_cnt": nred_a,
            "top50_pm_new_entry_cnt": new_a,
            "top50_pm_heavy_add_cnt": hvy_a,
            "top50_pm_prev4q_max_cnt": prev4_max,
            "is_fresh_face_pit": fresh_a,
        }
    del q_stock_stats
    gc.collect()
    assert_rss_budget(tag="fund_pm")
    return fh_map, pm_map, audit_holdings

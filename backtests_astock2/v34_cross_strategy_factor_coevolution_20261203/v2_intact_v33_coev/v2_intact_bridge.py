#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v2_intact_bridge.py — Wave 1B-V2 Intact V3.3 + Cross-Strategy Co-Evolution Bridge.
Strict Compliance (2026-11-28 Buwen Iron Law):
  - ZERO financials/valuations/preannouncements: PB/PE/PS/PCF/PEG/ROE/ROA/EPS/FCF/ebitda/preann/earn/profit/revenue/gross_margin
  - EXPLICITLY RETAINS & SHARES public fund & top50 PM holding counts (fund_cnt / top50_pm)
  - ZERO yfinance / akshare (D12); SQLite strictly ?mode=ro
  - Memory-lean (< 1800 MB Peak RSS) + exact 2024-12-31 physical truncation parity
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import ast
from collections import defaultdict
from datetime import datetime, timedelta
import gc
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import rankdata, spearmanr

V2_DIR = Path(__file__).resolve().parent
V34_DIR = V2_DIR.parent
if str(V34_DIR) not in sys.path:
    sys.path.insert(0, str(V34_DIR))

import v3_coev_factor_bridge as br  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
assert "akshare" not in sys.modules, "D12 VIOLATION"

SIM = br.SIM
DATA_DIR = br.DATA_DIR
PM_PARQ = DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet"
FH_PARQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"

# Strictly zero financials / valuations / preannouncements (fund_cnt & top50_pm ALLOWED per 2026-11-28 rule)
V2_BANNED_COL_RE = re.compile(
    r"(?:^|_)(?:pb|pe|ps|pcf|peg|roe|roa|eps|bps|ebitda|preann|earn|profit|revenue|"
    r"rev_pct|gross_margin|mainop_pct|div_yield|erp)(?:_|$)",
    re.IGNORECASE,
)
V2_BANNED_SRC_RE = re.compile(
    r"(?:yfinance|akshare|a_earnings_preannounce|a_fundamentals|a_three_statements|"
    r"MAINOP_PRODUCT_PIT|IR_REPORT_CONCEPT_MENTION_PIT|a_concept_live_snapshot)"
)

IS_START, IS_END = br.IS_START, br.IS_END
VAL_START, VAL_END = br.VAL_START, br.VAL_END
VAL_924_LO, VAL_924_HI = br.VAL_924_LO, br.VAL_924_HI
VAULT_START = br.VAULT_START


def assert_v2_compliant(df: pd.DataFrame, tag: str = "") -> None:
    bad = [c for c in df.columns if V2_BANNED_COL_RE.search(c)]
    assert not bad, f"V2 ZERO-FIN VIOLATION [{tag}]: banned columns {bad}"


def run_v2_static_audit(dir_path: Path) -> dict[str, Any]:
    hits = []
    for p in sorted(dir_path.glob("*.py")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in ("yfinance", "akshare"):
                        hits.append(f"{p.name}:import {a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module in ("yfinance", "akshare"):
                hits.append(f"{p.name}:from {node.module}")
        for ln_no, ln in enumerate(txt.splitlines(), 1):
            if "BANNED_" in ln or "assert" in ln or ln.strip().startswith("#"):
                continue
            m = V2_BANNED_SRC_RE.search(ln)
            if m:
                hits.append(f"{p.name}:{ln_no}:{m.group(0)}")
    return {"passed": len(hits) == 0, "hits": hits}


def load_inst_holdings_local(dates_win: np.ndarray, codes: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Exact PIT Top-50 PM and Fund Holdings loader matching v3_data_feed.load_inst_holdings."""
    t_len, n_stk = len(dates_win), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}

    pm_hold = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_na = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_wc = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_p4 = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_max4q_s1 = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_qc_h = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_qc_na = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_qc_wc = np.zeros((t_len, n_stk), dtype=np.float32)
    pm_qc_p4 = np.zeros((t_len, n_stk), dtype=np.float32)

    if PM_PARQ.exists():
        pm = pd.read_parquet(
            PM_PARQ,
            columns=["pool_type", "pit_avail_date", "quarter", "stock_code",
                     "n_top_pm_hold", "n_top_pm_new_or_heavy_add", "sum_weight_chg_pp"],
        )
        pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
        pm["avail"] = pd.to_datetime(pm["pit_avail_date"]).dt.strftime("%Y-%m-%d")
        pm = pm[pm["avail"] <= cutoff].copy()
        pm["j"] = pm["stock_code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
        pm = pm[pm["j"] >= 0].sort_values(["avail", "quarter", "j"]).reset_index(drop=True)
        if not pm.empty:
            q_list = [(av, qtr, grp) for (av, qtr), grp in pm.groupby(["avail", "quarter"], sort=True)]
            q_cnt = len(q_list)
            qh = np.zeros((q_cnt, n_stk), dtype=np.float32)
            qna = np.zeros((q_cnt, n_stk), dtype=np.float32)
            qwc = np.zeros((q_cnt, n_stk), dtype=np.float32)
            q_avs = []
            for qi, (av, _, grp) in enumerate(q_list):
                q_avs.append(av)
                js = grp["j"].to_numpy(np.int32)
                qh[qi, js] = grp["n_top_pm_hold"].fillna(0).to_numpy(np.float32)
                qna[qi, js] = grp["n_top_pm_new_or_heavy_add"].fillna(0).to_numpy(np.float32)
                qwc[qi, js] = grp["sum_weight_chg_pp"].fillna(0).to_numpy(np.float32)
            qh_prev4 = np.zeros_like(qh)
            for qi in range(q_cnt):
                qh_prev4[qi] = np.max(qh[max(0, qi - 4) : qi], axis=0) if qi > 0 else 0.0
            av_idx = np.searchsorted(dates_win, np.array(q_avs, dtype="<U10"), side="left")
            for qi in range(q_cnt):
                s_i, e_i = int(av_idx[qi]), int(av_idx[qi + 1]) if qi + 1 < q_cnt else t_len
                if s_i < t_len and e_i > s_i:
                    pm_hold[s_i:e_i] = qh[qi][None, :]
                    pm_na[s_i:e_i] = qna[qi][None, :]
                    pm_wc[s_i:e_i] = qwc[qi][None, :]
                    pm_p4[s_i:e_i] = qh_prev4[qi][None, :]
            first_ai = int(av_idx[0]) if q_cnt > 0 else t_len
            for qi in range(q_cnt - 1, -1, -1):
                if q_avs[qi] <= str(dates_win[0]):
                    pm_hold[:first_ai] = qh[qi][None, :]
                    pm_na[:first_ai] = qna[qi][None, :]
                    pm_wc[:first_ai] = qwc[qi][None, :]
                    pm_p4[:first_ai] = qh_prev4[qi][None, :]
                    break
            pm_max4q_s1 = br.roll_max(pm_hold, 250, 1)

            # Global-quarter nofin_data_env style (side="right", expiry 140 trading days)
            ql_u = sorted(pm["quarter"].astype(str).unique())
            q_idx_u = {q: i for i, q in enumerate(ql_u)}
            qh_u = np.zeros((len(ql_u), n_stk), dtype=np.float32)
            qna_u = np.zeros_like(qh_u); qwc_u = np.zeros_like(qh_u)
            qai_u = np.full(len(ql_u), t_len, dtype=np.int32)
            ai_pm = np.searchsorted(dates_win, pm["avail"].to_numpy("<U10"), side="right")
            for r_i, r in enumerate(pm.itertuples(index=False)):
                if ai_pm[r_i] < t_len:
                    qi_u = q_idx_u[str(r.quarter)]; j_u = int(r.j)
                    qh_u[qi_u, j_u] = float(r.n_top_pm_hold) if pd.notna(r.n_top_pm_hold) else 0.0
                    qna_u[qi_u, j_u] = float(r.n_top_pm_new_or_heavy_add) if pd.notna(r.n_top_pm_new_or_heavy_add) else 0.0
                    qwc_u[qi_u, j_u] = float(r.sum_weight_chg_pp) if pd.notna(r.sum_weight_chg_pp) else 0.0
                    qai_u[qi_u] = min(qai_u[qi_u], int(ai_pm[r_i]))
            qh_u_p4 = np.zeros_like(qh_u)
            for qi_u in range(1, len(ql_u)):
                qh_u_p4[qi_u] = np.max(qh_u[max(0, qi_u - 4) : qi_u], axis=0)
            vq = np.flatnonzero(qai_u < t_len)
            for pq_i, qi_u in enumerate(vq):
                lo_i = int(qai_u[qi_u]); nxt_i = int(qai_u[vq[pq_i + 1]]) if pq_i + 1 < len(vq) else t_len
                hi_i = min(nxt_i, lo_i + 140)
                pm_qc_h[lo_i:hi_i] = qh_u[qi_u][None, :]
                pm_qc_na[lo_i:hi_i] = qna_u[qi_u][None, :]
                pm_qc_wc[lo_i:hi_i] = qwc_u[qi_u][None, :]
                pm_qc_p4[lo_i:hi_i] = qh_u_p4[qi_u][None, :]
            del qh_u, qna_u, qwc_u, qh_u_p4
        del pm

    fh_cnt = np.zeros((t_len, n_stk), dtype=np.float32)
    fh_cq = np.zeros((t_len, n_stk), dtype=np.float32)
    fh_qc_cnt = np.zeros((t_len, n_stk), dtype=np.float32)
    fh_qc_cq = np.zeros((t_len, n_stk), dtype=np.float32)
    if FH_PARQ.exists():
        pf_f = pq.ParquetFile(FH_PARQ)
        f_chunks = []
        for b in pf_f.iter_batches(batch_size=300_000, columns=["code", "report_date", "pit_avail_date", "fund_cnt", "fund_cnt_qoq"]):
            df_f = b.to_pandas()
            df_f["avail"] = df_f["pit_avail_date"].astype(str).str[:10]
            df_f = df_f[df_f["avail"] <= cutoff]
            if not df_f.empty:
                f_chunks.append(df_f)
        pa.default_memory_pool().release_unused()
        fh = pd.concat(f_chunks, ignore_index=True) if f_chunks else pd.DataFrame()
        del f_chunks
        if not fh.empty:
            fh["j"] = fh["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
            fh = fh[fh["j"] >= 0].sort_values(["j", "avail", "report_date"]).reset_index(drop=True)
            for j_v, grp in fh.groupby("j", sort=False):
                j_i = int(j_v)
                idxs = np.searchsorted(dates_win, grp["avail"].to_numpy("<U10"), side="left")
                fc_v = grp["fund_cnt"].fillna(0).to_numpy(np.float32)
                fq_v = grp["fund_cnt_qoq"].fillna(0).to_numpy(np.float32)
                for k_i in range(len(idxs)):
                    s_i = int(idxs[k_i])
                    e_i = int(idxs[k_i + 1]) if k_i + 1 < len(idxs) else t_len
                    if s_i < t_len and e_i > s_i:
                        fh_cnt[s_i:e_i, j_i] = fc_v[k_i]
                        fh_cq[s_i:e_i, j_i] = fq_v[k_i]
                pre_m = grp["avail"].to_numpy("<U10") <= str(dates_win[0])
                if pre_m.any() and not (len(idxs) > 0 and idxs[0] == 0):
                    last_pre = int(np.flatnonzero(pre_m)[-1])
                    end_0 = int(idxs[0]) if len(idxs) else t_len
                    fh_cnt[:end_0, j_i] = fc_v[last_pre]
                    fh_cq[:end_0, j_i] = fq_v[last_pre]

            # Global report_date Q1/Q3 core-Top10 logic (matches nofin_data_env.py / S2_ORIG 13.65x)
            fh["ai"] = np.searchsorted(dates_win, fh["avail"].to_numpy("<U10"), side="right")
            fh_s = fh[fh["ai"] < t_len]
            if not fh_s.empty:
                r_list = sorted(fh_s["report_date"].astype(str).unique())
                r_idx = {rd: i for i, rd in enumerate(r_list)}
                rh = np.zeros((len(r_list), n_stk), dtype=np.float32)
                rq = np.zeros((len(r_list), n_stk), dtype=np.float32)
                rai = np.full(len(r_list), t_len, dtype=np.int32)
                for r in fh_s.itertuples(index=False):
                    ri, j_u = r_idx[str(r.report_date)], int(r.j)
                    rh[ri, j_u] = float(r.fund_cnt) if pd.notna(r.fund_cnt) else 0.0
                    rq[ri, j_u] = float(r.fund_cnt_qoq) if pd.notna(r.fund_cnt_qoq) else 0.0
                    rai[ri] = min(rai[ri], int(r.ai))
                vr = np.flatnonzero(rai < t_len)
                for pr_i, ri in enumerate(vr):
                    lo_i = int(rai[ri]); nxt_i = int(rai[vr[pr_i + 1]]) if pr_i + 1 < len(vr) else t_len
                    hi_i = min(nxt_i, lo_i + 200)
                    fh_qc_cnt[lo_i:hi_i] = rh[ri][None, :]
                    fh_qc_cq[lo_i:hi_i] = rq[ri][None, :]
                del rh, rq
        del fh

    f_pm_nf = np.where((pm_hold >= 1.0) & (pm_hold <= 6.0) & ((pm_na >= 1.0) | (pm_wc > 0.0)) & (pm_p4 <= 7.0), 1.0, 0.0).astype(np.float32)
    f_fh_sq = (np.where(fh_cnt > 0, np.exp(-0.5 * ((np.log1p(fh_cnt) - 2.3) / 1.0) ** 2), 0.0) * (1.0 + np.clip(fh_cq, 0.0, 20.0) / 20.0)).astype(np.float32)
    f_pm_qc_nf = np.where((pm_qc_h >= 1.0) & (pm_qc_h <= 6.0) & ((pm_qc_na >= 1.0) | (pm_qc_wc > 0.0)) & (pm_qc_p4 <= 7.0), 1.0, 0.0).astype(np.float32)
    f_fh_qc_sq = (np.where(fh_qc_cnt > 0, np.exp(-0.5 * ((np.log1p(fh_qc_cnt) - 2.3) / 1.0) ** 2), 0.0) * (1.0 + np.clip(fh_qc_cq, 0.0, 20.0) / 20.0)).astype(np.float32)
    del pm_na, pm_wc, pm_qc_h, pm_qc_na, pm_qc_wc, fh_qc_cq
    gc.collect()
    return {
        "pm_n_hold": pm_hold, "pm_max4q": pm_max4q_s1, "pm_prev4q_max": pm_p4,
        "f_pm_newface_anti_old": f_pm_nf, "fund_cnt": fh_cnt, "f_fh_sweet_qoq": f_fh_sq, "fund_cnt_qoq": fh_cq,
        "fh_qcore_cnt": fh_qc_cnt, "f_fh_qcore_sq": f_fh_qc_sq, "pm_qcore_p4": pm_qc_p4, "f_pm_qcore_nf": f_pm_qc_nf,
    }


def load_exact_us_and_reports_v33(dates_ev: np.ndarray, cutoff: str, codes: np.ndarray, sw2: np.ndarray, sw2_names: list[str], unk2: int) -> dict[str, np.ndarray]:
    """Exact S1/S4 US baskets, US chains, and S4 broker/indrep matching v3_data_feed.py."""
    all_b = sorted({t for lst in br.US_BASKETS.values() for t in lst})
    all_c = sorted({t for lst in br.US_CHAINS_S4.values() for t in lst})
    all_tks = sorted(set(all_b) | set(all_c))
    min_d = (datetime.strptime(str(dates_ev[0]), "%Y-%m-%d") - timedelta(days=140)).strftime("%Y-%m-%d")
    pf = pq.ParquetFile(br.US_ALL_PARQ)
    tk_pa = pa.array(all_tks)
    ts_lo = pa.scalar(pd.Timestamp(min_d), type=pa.timestamp("ns"))
    ts_hi = pa.scalar(pd.Timestamp(cutoff), type=pa.timestamp("ns"))
    chunks = []
    for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "adj_close"]):
        sub = batch.filter(pc.and_(pc.is_in(batch["ticker"], value_set=tk_pa), pc.and_(pc.greater_equal(batch["date"], ts_lo), pc.less_equal(batch["date"], ts_hi))))
        if sub.num_rows > 0:
            b = sub.to_pandas(); b["ds"] = b["date"].dt.strftime("%Y-%m-%d"); chunks.append(b[["ds", "ticker", "adj_close"]])
    df_us = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["ds", "ticker", "adj_close"])
    del chunks, pf; pa.default_memory_pool().release_unused()
    if br.US_SPY_PARQ.exists():
        sp = pd.read_parquet(br.US_SPY_PARQ).reset_index()
        dc = "date" if "date" in sp.columns else ("Date" if "Date" in sp.columns else sp.columns[0])
        sdt = pd.to_datetime(sp[dc])
        if isinstance(sdt.dtype, pd.DatetimeTZDtype):
            sdt = sdt.dt.tz_localize(None)
        sp["ds"] = sdt.dt.strftime("%Y-%m-%d")
        sp = sp[(sp["ds"] >= min_d) & (sp["ds"] <= cutoff)].copy()
        pxc = "adj_close" if "adj_close" in sp.columns else "close"
        sp["ticker"] = "SPY"
        df_us = pd.concat([df_us, sp[["ds", "ticker", pxc]].rename(columns={pxc: "adj_close"})], ignore_index=True)

    df_us = df_us.sort_values(["ticker", "ds"]).drop_duplicates(["ticker", "ds"], keep="last").reset_index(drop=True)
    t_ev = len(dates_ev)

    # Exact load_us_baskets_r20 (ffill limit 5 + age_days <= 7)
    df_b = df_us[df_us["ticker"].isin(all_b)].copy()
    ext_dates = np.sort(df_b["ds"].unique()).astype("<U10")
    k_ext, m_t = len(ext_dates), len(all_b)
    d2i_u = {str(d): i for i, d in enumerate(ext_dates)}
    t2j_u = {t: j for j, t in enumerate(all_b)}
    px = np.full((k_ext, m_t), np.nan, dtype=np.float64)
    if k_ext > 0:
        px[df_b["ds"].map(d2i_u).to_numpy(np.int32), df_b["ticker"].map(t2j_u).to_numpy(np.int32)] = pd.to_numeric(df_b["adj_close"], errors="coerce").to_numpy(np.float64)
    px_ff = pd.DataFrame(px).ffill(limit=5).to_numpy(np.float64)
    lg20 = np.vstack([np.full((20, m_t), np.nan), px_ff[:-20]]) if k_ext > 20 else np.full_like(px_ff, np.nan)
    r20_ext = np.where((lg20 > 0) & np.isfinite(px), px_ff / lg20 - 1.0, np.nan)
    ext_idx_lt = np.searchsorted(ext_dates, dates_ev, side="left") - 1
    ev_ts = pd.to_datetime(dates_ev).to_numpy("datetime64[D]").astype(np.int64)
    ext_ts = pd.to_datetime(ext_dates).to_numpy("datetime64[D]").astype(np.int64) if k_ext > 0 else np.array([], dtype=np.int64)
    valid_lt = np.zeros(t_ev, dtype=bool)
    if k_ext > 0:
        valid_lt = (ext_idx_lt >= 0) & ((ev_ts - ext_ts[np.clip(ext_idx_lt, 0, k_ext - 1)]) <= 7)
    safe_i = np.clip(ext_idx_lt, 0, max(k_ext - 1, 0))
    b_names = list(br.US_BASKETS.keys())
    us_tbl = np.full((t_ev, len(b_names)), np.nan, dtype=np.float32)
    for bi, bn in enumerate(b_names):
        cols_j = np.array([t2j_u[t] for t in br.US_BASKETS[bn] if t in t2j_u], dtype=np.int32)
        if k_ext > 0 and len(cols_j) > 0:
            sub = r20_ext[:, cols_j]
            cnt_r = np.sum(np.isfinite(sub), axis=1)
            b_s = np.where(cnt_r > 0, np.nansum(sub, axis=1) / np.maximum(cnt_r, 1), np.nan)
            us_tbl[:, bi] = np.where(valid_lt, b_s[safe_i], np.nan).astype(np.float32)

    # Exact load_us_chains_s4
    aligned = {}
    for tk, sub in df_us.groupby("ticker", sort=False):
        ac_s = pd.to_numeric(sub["adj_close"], errors="coerce")
        r20_s = (ac_s / ac_s.shift(20) - 1.0).to_numpy(np.float32)
        r60_s = (ac_s / ac_s.shift(60) - 1.0).to_numpy(np.float32)
        u_ds = sub["ds"].to_numpy("<U10")
        idx_lt = np.searchsorted(u_ds, dates_ev, side="left") - 1
        ok_i = idx_lt >= 0
        s_i = np.clip(idx_lt, 0, max(len(u_ds) - 1, 0))
        aligned[str(tk)] = {"r20": np.where(ok_i, r20_s[s_i], np.nan).astype(np.float32), "r60": np.where(ok_i, r60_s[s_i], np.nan).astype(np.float32)}
    spy_r20 = aligned["SPY"]["r20"] if "SPY" in aligned else np.full(t_ev, np.nan, dtype=np.float32)
    us_s4_r20 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    us_s4_r60 = np.full((t_ev, 7), np.nan, dtype=np.float32)
    for cid, mbs in br.US_CHAINS_S4.items():
        m20 = [aligned[t]["r20"] for t in mbs if t in aligned]
        m60 = [aligned[t]["r60"] for t in mbs if t in aligned]
        with np.errstate(all="ignore"):
            if m20: us_s4_r20[:, cid] = np.nanmean(np.vstack(m20), axis=0).astype(np.float32)
            if m60: us_s4_r60[:, cid] = np.nanmean(np.vstack(m60), axis=0).astype(np.float32)
    us_s4_ex20 = (us_s4_r20 - spy_r20[:, None]).astype(np.float32)
    del df_us, df_b

    # Exact load_broker_and_indrep_s4
    n_stk, k2 = len(codes), len(sw2_names)
    d_lo, br_hi = str(dates_ev[0]), min(cutoff, "2026-11-27")
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    s2i = {str(nm): i for i, nm in enumerate(sw2_names)}
    br_fc_30d = np.zeros((t_ev, n_stk), dtype=np.float32)
    br_acc = np.full((t_ev, n_stk), np.nan, dtype=np.float32)
    if br.BROKER_PARQ.exists():
        pf_b = pq.ParquetFile(br.BROKER_PARQ)
        cols_b = ["publish_date", "publish_datetime", "code", "org_name", "org_full_name", "is_first_coverage"]
        b_chunks = []
        for batch in pf_b.iter_batches(batch_size=200_000, columns=cols_b):
            d_s10 = pc.utf8_slice_codeunits(pc.cast(batch["publish_date"], pa.string()), 0, 10)
            sub_b = batch.filter(pc.and_(pc.greater_equal(d_s10, pa.scalar(d_lo)), pc.less_equal(d_s10, pa.scalar(br_hi))))
            if sub_b.num_rows > 0:
                df_b2 = sub_b.to_pandas(); df_b2["d"] = df_b2["publish_date"].astype(str).str[:10]; b_chunks.append(df_b2)
        del pf_b; pa.default_memory_pool().release_unused()
        if b_chunks:
            br_df = pd.concat(b_chunks, ignore_index=True)
            is_tb = br_df["org_name"].astype(str).str.contains("头豹", na=False) | br_df.get("org_full_name", pd.Series("", index=br_df.index)).astype(str).str.contains("头豹", na=False)
            br_df = br_df[~is_tb].reset_index(drop=True)
            if not br_df.empty:
                pdt = br_df["publish_datetime"].fillna("").astype(str).str.slice(11, 19)
                is_post = (pdt == "00:00:00") | (pdt == "") | (pdt >= "15:00:00")
                d_arr = br_df["d"].to_numpy("<U10")
                ei_l = np.searchsorted(dates_ev, d_arr, side="left")
                ei_r = np.searchsorted(dates_ev, d_arr, side="right")
                on_cal = (ei_l < t_ev) & (dates_ev[np.minimum(ei_l, t_ev - 1)] == d_arr)
                ai = np.where(on_cal & (~is_post.to_numpy()), ei_l, ei_r)
                cj = br_df["code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
                fc = pd.to_numeric(br_df["is_first_coverage"], errors="coerce").fillna(0.0).to_numpy(np.float32)
                ok_b = (ai >= 0) & (ai < t_ev) & (cj >= 0)
                b_cnt = np.zeros((t_ev, n_stk), dtype=np.float32)
                b_fc = np.zeros((t_ev, n_stk), dtype=np.float32)
                b_fc_day = np.zeros((t_ev, n_stk), dtype=np.float32)
                np.add.at(b_cnt, (ai[ok_b], cj[ok_b]), 1.0)
                np.add.at(b_fc, (ai[ok_b], cj[ok_b]), fc[ok_b])
                ok_fc = ok_b & (fc > 0)
                np.add.at(b_fc_day, (ai[ok_fc], cj[ok_fc]), 1.0)
                cs_b = np.cumsum(b_fc_day, axis=0, dtype=np.float32)
                br_fc_30d = cs_b.copy()
                if t_ev > 30: br_fc_30d[30:] = cs_b[30:] - cs_b[:-30]
                c20 = br.roll_mean(b_cnt, 20, 1) * 20.0
                c120 = br.roll_mean(b_cnt, 120, 1) * 120.0
                fc60 = br.roll_mean(b_fc, 60, 1) * 60.0
                has_br = np.cumsum(b_cnt.sum(axis=1)) > 0
                br_acc = np.where(has_br[:, None], (c20 + 0.5 * fc60) / np.maximum(c120 / 6.0 + 0.5, 0.5), np.nan).astype(np.float32)
                del b_cnt, b_fc, b_fc_day, cs_b, c20, c120, fc60
            del br_df
        del b_chunks

    ind_rep_p95 = np.zeros((t_ev, n_stk), dtype=bool)
    if br.IND_REP_PARQ.exists():
        pf_i = pq.ParquetFile(br.IND_REP_PARQ)
        cols_i = ["publish_date", "org_name", "org_full_name", "industry_name"]
        i_chunks = []
        for batch in pf_i.iter_batches(batch_size=200_000, columns=cols_i):
            d_s10 = pc.utf8_slice_codeunits(pc.cast(batch["publish_date"], pa.string()), 0, 10)
            sub_i = batch.filter(pc.and_(pc.greater_equal(d_s10, pa.scalar(d_lo)), pc.less_equal(d_s10, pa.scalar(br_hi))))
            if sub_i.num_rows > 0:
                df_i2 = sub_i.to_pandas(); df_i2["d"] = df_i2["publish_date"].astype(str).str[:10]; i_chunks.append(df_i2)
        del pf_i; pa.default_memory_pool().release_unused()
        if i_chunks:
            rep = pd.concat(i_chunks, ignore_index=True)
            is_tb = rep["org_name"].astype(str).str.contains("头豹", na=False) | rep.get("org_full_name", pd.Series("", index=rep.index)).astype(str).str.contains("头豹", na=False)
            rep = rep[~is_tb].reset_index(drop=True)
            if not rep.empty:
                k_cnt = np.zeros((t_ev, k2), dtype=np.float32)
                ei = np.searchsorted(dates_ev, rep["d"].to_numpy("<U10"), side="left")
                ks = rep["industry_name"].astype(str).map(s2i).fillna(-1).to_numpy(np.int32)
                ok_r = (ei < t_ev) & (ks >= 0)
                np.add.at(k_cnt, (ei[ok_r], ks[ok_r]), 1.0)
                sh_r = (k_cnt / np.maximum(k_cnt.sum(axis=1, keepdims=True), 1.0)).astype(np.float32)
                sh30 = br.roll_mean(sh_r, 30, 5)
                k_p95 = (pd.DataFrame(sh30).rolling(250, min_periods=40).rank(pct=True).to_numpy(np.float32) >= 0.95) & (k_cnt.cumsum(axis=0) > 5)
                has_rw = np.cumsum(k_cnt.sum(axis=1)) > 0
                for ti in range(t_ev):
                    if not has_rw[ti]: continue
                    g = sw2[ti]
                    ok_g = (g >= 0) & (g != unk2) & (g < k2)
                    ind_rep_p95[ti, ok_g] = k_p95[ti, g[ok_g]]
                del k_cnt, sh_r, sh30, k_p95
            del rep
        del i_chunks

    return {
        "us_tbl": us_tbl, "us_s4_r20": us_s4_r20, "us_s4_r60": us_s4_r60, "us_s4_ex20": us_s4_ex20,
        "br_fc_30d": br_fc_30d, "br_cov_accel": br_acc, "ind_rep_p95": ind_rep_p95,
    }


def extract_intact_v33_pools(env: dict[str, Any], end_cutoff: str) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Extract intact V3.3 candidate pools WITH fund_cnt / top50_pm & exact parity scoring."""
    dates = env["dates"]; t_len, n_stk = env["ht"].shape
    i_21 = int(np.searchsorted(dates, IS_START, side="left"))
    k1, k2 = len(env["sw1_names"]), len(env["sw2_names"])
    unk2 = env["unk2"]
    m = env["macro"]

    s2_semi_f = np.array([nm in br.SW2_SEMI for nm in env["sw2_names"]], bool)
    s2_brk_f = np.array([nm in br.SW2_BRK for nm in env["sw2_names"]], bool)
    s2_neb_f = np.array([nm in br.SW2_NEB for nm in env["sw2_names"]], bool)
    s1_soe_f = np.array([nm in br.SW1_SOE for nm in env["sw1_names"]], bool)
    s1_re_f = np.array([nm in br.SW1_RE for nm in env["sw1_names"]], bool)
    non_bj_vec = np.array([br._is_non_bj(str(tk)) for tk in env["tickers"]], dtype=bool)

    s1_rows, s2_rows, s3_rows, s4_rows = [], [], [], []
    cand_pairs_by_ti: dict[int, set[int]] = defaultdict(set)

    for t in range(i_21, t_len):
        ds = str(dates[t])
        ht_t = env["ht"][t]; st_t = env["is_st"][t]; dl_t = env["dl"][t]
        amt20_t = env["amt20_yi"][t].astype(np.float64); rcl_t = env["close_raw"][t].astype(np.float64)
        r1_t = env["r1"][t].astype(np.float64); r5_t = env["r5"][t].astype(np.float64)
        r20_t = env["r20"][t].astype(np.float64); r60_t = env["r60"][t].astype(np.float64)
        s1_id = env["sw1"][t].astype(np.int32); s2_id = env["sw2"][t].astype(np.int32)
        ok2_all = (s2_id >= 0) & (s2_id < k2) & (s2_id != unk2)

        fh_t = env["fund_cnt"][t].astype(np.float64)
        pm_m4_t = env["pm_max4q"][t].astype(np.float64)
        pm_p4_t = env["pm_prev4q_max"][t].astype(np.float64)
        pm_nf_t = env["f_pm_newface_anti_old"][t].astype(np.float64)
        fh_sq_t = env["f_fh_sweet_qoq"][t].astype(np.float64)

        # ---- S1 Intact Policy V3.3 Pool ----
        mg_s1 = bool(m["sched_valve"][t] != 0 and m["w1_exempt"][t] > 0)
        if mg_s1:
            elig_s1 = ht_t & (~st_t) & (dl_t >= 120) & (amt20_t >= 2.0) & (rcl_t >= 1.2) & np.isfinite(r1_t) & (r1_t >= 0.04) & (env["zt_150yi_trap_5d"][t] == 0)
            cjs1 = np.array([int(j) for j in np.flatnonzero(elig_s1) if not br._s1_gov_blocked_j(env["gov_s1_by_j"], t, int(j), 20)], dtype=np.int32)
            if len(cjs1):
                p_row = m["pol_tbl"][t].astype(np.float64)
                pol_sc = p_row[0] * s2_semi_f[np.clip(s2_id, 0, k2 - 1)] + p_row[1] * s2_brk_f[np.clip(s2_id, 0, k2 - 1)] + p_row[2] * s2_neb_f[np.clip(s2_id, 0, k2 - 1)] + p_row[3] * s1_soe_f[np.clip(s1_id, 0, k1 - 1)] + p_row[4] * s1_re_f[np.clip(s1_id, 0, k1 - 1)]
                sw1_sh = env["sw1_amt_sh"][t].astype(np.float64); sw2_sh = env["sw2_amt_sh"][t].astype(np.float64); sw2_nl = env["sw2_n_liq"][t].astype(np.int32)
                sw1_r5 = env["sw1_r5"][t].astype(np.float64); sw2_r5 = env["sw2_r5"][t].astype(np.float64)
                top_s1 = set(np.argsort(np.where(sw1_sh >= 0.05, sw1_r5, -1e9))[::-1][:3].tolist())
                top_s2 = set(np.argsort(np.where((sw2_sh >= 0.015) & (sw2_nl >= 8), sw2_r5, -1e9))[::-1][:5].tolist())
                us_idx = np.where((s2_id >= 0) & (env["us_idx_sw2"][np.clip(s2_id, 0, k2 - 1)] >= 0), env["us_idx_sw2"][np.clip(s2_id, 0, k2 - 1)], env["us_idx_sw1"][np.clip(s1_id, 0, k1 - 1)])
                us_r20 = env["us_tbl"][t, np.clip(us_idx, 0, env["us_tbl"].shape[1] - 1)].astype(np.float64)
                us_scis = us_r20 - r20_t

                act_m = non_bj_vec & ht_t & np.isfinite(rcl_t) & (rcl_t > 0) & (~st_t) & (dl_t >= 60)
                intra_r20 = np.full(n_stk, np.nan, np.float64)
                for ki in np.unique(s2_id[cjs1]).tolist():
                    if ki < 0 or ki == unk2 or ki >= k2: continue
                    gm = act_m & (s2_id == ki) & np.isfinite(r20_t)
                    cnt = int(gm.sum())
                    if cnt >= 3: intra_r20[gm] = (rankdata(r20_t[gm], method="average") - 0.5) / float(cnt)
                    elif cnt >= 1: intra_r20[gm] = 0.5

                c3_r5_r, c3_r20_r, c3_dd120_r = float(m["c3_r5"][t]), float(m["c3_r20"][t]), float(m["c3_dd120"][t])
                c3_r20_f = c3_r20_r if np.isfinite(c3_r20_r) else 0.0; c3_r5_f = c3_r5_r if np.isfinite(c3_r5_r) else 0.0; c3_dd_f = c3_dd120_r if np.isfinite(c3_dd120_r) else 0.0
                sec_mac_dep = (np.isfinite(c3_r20_r) and c3_r20_r <= -0.025) or (np.isfinite(c3_r5_r) and c3_r5_r <= -0.020) or (np.isfinite(c3_dd120_r) and c3_dd120_r <= -0.080)
                sw2_dd_row = env["sw2_dd120"][t]; sw2_r5_row = env["sw2_r5_s1"][t]
                i3_row = env["k_inst3_t1"][t]; g20_row = env["k_gold_20d_t1"][t]; bz60_row = env["k_br_z60_t1"][t]; rp_row = env["k_ret_pct_t1"][t]
                lo120 = max(0, t - 119); ac_win120 = env["ac_ff"][lo120 : t + 1, cjs1]
                base_map, sec_stats = {}, {}
                for idx_c, j in enumerate(cjs1.tolist()):
                    u = us_scis[j]; r1_us = (22 if u >= 0.30 else (16 if u >= 0.20 else (9 if u >= 0.10 else (-14 if u >= 0.0 else -30)))) if np.isfinite(u) else 0
                    dd60v = float(env["dd60_s1"][t, j]); dd120v = float(env["dd120_s1"][t, j])
                    fh_j, pm_j = fh_t[j], pm_m4_t[j]
                    r2_lc = 0
                    if fh_j <= 50 and pm_j <= 4 and np.isfinite(dd120v):
                        r2_lc = 16 if dd120v <= -0.45 else (11 if dd120v <= -0.30 else 0)
                    elif fh_j <= 80 and np.isfinite(dd120v) and dd120v <= -0.30:
                        r2_lc = 5
                    elif fh_j > 120:
                        r2_lc = -6
                    is_wash_lo = (fh_j <= 50 and pm_j <= 4 and np.isfinite(dd120v) and dd120v <= -0.30) or (fh_j <= 80 and np.isfinite(dd120v) and dd120v <= -0.30)
                    if (not is_wash_lo) and fh_j > 120:
                        r2_lc += 6  # S1_V3 upgrade

                    k2_j = int(s2_id[j]); il = float(i3_row[k2_j]) if 0 <= k2_j < k2 else np.nan; g20v = float(g20_row[k2_j]) if 0 <= k2_j < k2 else np.nan; bz = float(bz60_row[k2_j]) if 0 <= k2_j < k2 else np.nan
                    p180v = float(env["pos180"][t, j]); low_mid = np.isfinite(p180v) and p180v < 0.65
                    r3_in = (14 if low_mid else 7) if (np.isfinite(il) and (il >= 0.50 or (np.isfinite(g20v) and g20v >= 1))) else (6 if (np.isfinite(il) and il > 0.0) else (-8 if (np.isfinite(il) and il < -0.30) else (4 if (np.isfinite(bz) and bz >= 0.5) else 0)))
                    r4_pol = 12 if pol_sc[j] >= 4.0 else (8 if pol_sc[j] >= 2.0 else (4 if pol_sc[j] > 0.0 else 0))
                    r5_pos = (12 if (np.isfinite(p180v) and p180v < 0.25) else (6 if (np.isfinite(p180v) and p180v < 0.55) else 0)) + ((10 if dd60v <= -0.35 else (5 if dd60v <= -0.25 else (-6 if dd60v > -0.15 else 0))) if np.isfinite(dd60v) else 0)
                    r6_ig = (10 + (8 if (low_mid and r1_t[j] >= 0.14) else (4 if (low_mid and r1_t[j] >= 0.08) else 0))) if env["is_20cm"][j] else 0
                    bc3v, bdnv = float(env["beta_c3"][t, j]), float(env["beta_st"][t, j])
                    r7_bt = 9 if ((np.isfinite(bc3v) and bc3v >= 1.8) or (np.isfinite(bdnv) and bdnv >= 1.5)) else (5 if ((np.isfinite(bc3v) and bc3v >= 1.3) or (np.isfinite(bdnv) and bdnv >= 1.2)) else (-8 if (np.isfinite(bc3v) and bc3v < 0.9) else 0))
                    mr40v = float(env["mr40_s1"][t, j])
                    r8_sc_zf = ((8 if mr40v >= 0.80 else (4 if mr40v >= 0.50 else 0)) + (6 if (mr40v >= 0.60 and amt20_t[j] >= 8.0) else 0)) if np.isfinite(mr40v) else 0
                    r8_sc = r8_sc_zf + (6 if (fh_j <= 50 and np.isfinite(dd120v) and dd120v <= -0.30 and np.isfinite(il) and il > 0) else 0)
                    r9_cap = (5 + (5 if (int(s1_id[j]) in top_s1 or k2_j in top_s2) else 0)) if (sw1_sh[s1_id[j]] >= 0.05 and sw2_sh[k2_j] >= 0.015 and sw2_nl[k2_j] >= 8) else 0
                    r10_pen = (-16 if (np.isfinite(p180v) and p180v > 0.90) else (-8 if (np.isfinite(p180v) and p180v > 0.80) else 0))
                    aspkv = float(env["amt_spk"][t, j]); xqv = float(env["xq_surge_5v60"][t, j]); rpv = float(rp_row[k2_j]) if 0 <= k2_j < k2 else np.nan; fmvv = float(env["fmv"][t, j])
                    if ((np.isfinite(p180v) and p180v >= 0.65) or (np.isfinite(dd60v) and dd60v > -0.20)) and np.isfinite(aspkv) and aspkv >= 3.5: r10_pen -= 14
                    if np.isfinite(xqv) and xqv >= 2.5: r10_pen -= 18
                    if np.isfinite(rpv) and rpv >= 0.85: r10_pen -= 10
                    if np.isfinite(fmvv) and fmvv < 25.0: r10_pen -= 12

                    base_core_zf = 50 + r3_in + r4_pol + r6_ig + r7_bt + r8_sc_zf + r9_cap + r10_pen
                    base_core_v33 = 50 + r2_lc + r3_in + r4_pol + r6_ig + r7_bt + r8_sc + r9_cap + r10_pen
                    col120 = ac_win120[:, idx_c]
                    dsh120 = float(len(col120) - 1 - int(np.nanargmax(col120))) if np.isfinite(col120).any() else 60.0
                    base_map[j] = (base_core_zf, base_core_v33, r1_us, r2_lc, r5_pos, dsh120, us_scis[j])
                    if 0 <= k2_j < k2 and env["sw2_names"][k2_j] != "未知" and int(sw2_nl[k2_j]) >= 3:
                        if k2_j not in sec_stats:
                            sec_stats[k2_j] = [float(sw2_dd_row[k2_j]), float(sw2_r5_row[k2_j]), il, float(round(pol_sc[j], 2)), 1]
                        else:
                            sec_stats[k2_j][3] = max(sec_stats[k2_j][3], float(round(pol_sc[j], 2))); sec_stats[k2_j][4] += 1
                sec_rows = []
                for k2_j, (sdd, sr5, sin, spol, snc) in sec_stats.items():
                    s_clr = 14 if (np.isfinite(sdd) and sdd <= -0.22) else (7 if (np.isfinite(sdd) and sdd <= -0.15) else (-10 if ((not sec_mac_dep) and np.isfinite(sdd) and sdd > -0.15) else 0))
                    s_slp = 10 if (np.isfinite(sr5) and sr5 <= -0.05) else (8 if sec_mac_dep else -4)
                    s_ins = 8 if (np.isfinite(sin) and sin >= 0.30) else (2 if (np.isfinite(sin) and sin >= 0.0) else -6)
                    s_pol = 6 if (spol >= 2.0 and snc >= 2) else (2 if spol >= 2.0 else 0)
                    csc = int(s_clr + s_slp + s_ins + s_pol)
                    sec_rows.append(((csc, -sdd if np.isfinite(sdd) else 0.0, 1 if np.isfinite(sin) else 0, sin if np.isfinite(sin) else 0.0), k2_j, csc))
                sec_rows.sort(key=lambda x: x[0], reverse=True)
                sec_map = {k2_j: (csc, rk) for rk, (_, k2_j, csc) in enumerate(sec_rows, 1)}
                for j in cjs1.tolist():
                    bc_zf, bc_v33, r1u, r2lc, r5p, dsh120, us_sc_v = base_map[j]
                    k2_j = int(s2_id[j]); c_sec_sc, c_sec_rk = sec_map.get(k2_j, (-20, 99))
                    sw2_r5_f = float(sw2_r5_row[k2_j]) if (0 <= k2_j < k2 and np.isfinite(sw2_r5_row[k2_j])) else 0.0
                    dd120_f = float(env["dd120_s1"][t, j]) if np.isfinite(env["dd120_s1"][t, j]) else 0.0
                    r20_f = float(r20_t[j]) if np.isfinite(r20_t[j]) else 0.0
                    amtr20_f = float(env["amtr20"][t, j]) if np.isfinite(env["amtr20"][t, j]) else 1.0
                    intra_f = float(intra_r20[j]) if np.isfinite(intra_r20[j]) else 0.5
                    r5_ex_f = float(r5_t[j] - sw2_r5_row[k2_j]) if (0 <= k2_j < k2 and np.isfinite(r5_t[j]) and np.isfinite(sw2_r5_row[k2_j])) else 0.0
                    slump_s = (c3_r20_f <= -0.025) or (c3_r5_f <= -0.020) or (sw2_r5_f <= -0.050)
                    fall_k = (not slump_s) and (dd120_f <= -0.30) and (r20_f <= -0.15)
                    c_sec_g = 10 if (c_sec_rk <= 2 and c_sec_sc >= 14) else -40
                    c_stk_c = 12 if dd120_f <= -0.30 else (6 if dd120_f <= -0.18 else 0)
                    c_mac = -14 if fall_k else (10 if slump_s else (4 if c3_dd_f <= -0.08 else -6))
                    c_int = (6 if intra_f >= 0.65 else (3 if r5_ex_f > 0.0 else 0)) + (8 if (r1_t[j] >= 0.065 and amtr20_f >= 1.20) else (-6 if r1_t[j] < 0.055 else 2)) + (-8 if (dsh120 >= 75.0 and r1_t[j] < 0.065) else 0)
                    sc_zf = int(bc_zf + c_sec_g + c_stk_c + c_mac + c_int)
                    sc_v33 = int(bc_v33 + c_sec_g + c_stk_c + c_mac + c_int)
                    tie_s1 = round(float(pol_sc[j]), 2) * 1e4 + float(r1_t[j]) * 1e2 + min(float(amt20_t[j]), 999.0) * 1e-3
                    cand_pairs_by_ti[t].add(j)
                    s1_rows.append({
                        "date": ds, "ti": t, "j": j, "ticker": str(env["tickers"][j]), "code": str(env["codes"][j]),
                        "sw2": env["sw2_names"][k2_j] if 0 <= k2_j < k2 else "未知",
                        "score_zf_base": sc_zf, "score_v33_orig": sc_v33, "s1_pol_sc": float(round(pol_sc[j], 2)),
                        "s1_c_sec_score": int(c_sec_sc), "s1_c_sec_rank": int(c_sec_rk),
                        "s1_c_sec_gate": int(c_sec_g), "s1_c_stk_clr": int(c_stk_c), "s1_c_macro": int(c_mac), "s1_c_intra": int(c_int),
                        "s1_dsh120": float(dsh120), "s1_us_scis": float(us_sc_v) if np.isfinite(us_sc_v) else np.nan,
                        "s1_r2_lc": int(r2lc), "s1_tie_orig": float(tie_s1), "macro_gate": 1,
                    })

        # ---- S2 Intact Rotation V3 Pool ----
        cjs2 = np.flatnonzero(env["elig_s2"][t])
        if len(cjs2):
            s2j = s2_id[cjs2]; ok2j = ok2_all[cjs2]
            il3 = np.full(len(cjs2), np.nan); d20 = np.full(len(cjs2), np.nan); d5 = np.full(len(cjs2), np.nan); zt5 = np.full(len(cjs2), np.nan); sw2_r1_j = np.zeros(len(cjs2))
            il3[ok2j] = env["k_inst3_t1"][t, s2j[ok2j]]; d20[ok2j] = env["d20_rk"][t, s2j[ok2j]]; d5[ok2j] = env["d5_rk"][t, s2j[ok2j]]; zt5[ok2j] = env["zt_5d"][t, s2j[ok2j]]; sw2_r1_j[ok2j] = env["sw2_r1"][t, s2j[ok2j]]
            sw2_el = 0.35 * np.nan_to_num(d20, nan=0.5) + 0.35 * np.nan_to_num(d5, nan=0.5) + 0.15 * np.clip(np.nan_to_num(zt5, nan=0.0) * 10.0, 0.0, 1.0) + 0.15 * np.nan_to_num(np.where(np.isfinite(il3), np.clip((il3 + 1.0) / 2.0, 0.0, 1.0), 0.5), nan=0.5)
            rkw = env["rk_wave"][t, cjs2]; rk20 = env["rk_20cm"][t, cjs2]; brk180 = env["brk180"][t, cjs2]; a20v60 = env["amt20v60"][t, cjs2]
            r1v = r1_t[cjs2]; amtr = env["amtr20"][t, cjs2]; p180v = env["pos180"][t, cjs2]; up1 = env["upsh1"][t, cjs2]; is20j = env["is_20cm"][cjs2]
            w_pts = np.where(rkw >= 0.90, 10, np.where(rkw >= 0.75, 5, np.where(rk20 >= 0.90, 5, 0)))
            r2_pt = np.where(brk180 >= 0.92, 6, np.where(brk180 >= 0.86, 3, 0)) + np.where(a20v60 >= 1.55, 4, 0)
            outp = r1v - sw2_r1_j
            r3_pt = np.where(is20j & (r1v >= 0.06) & (amtr >= 1.3), 10, np.where((r1v >= 0.04) & (outp >= 0.015) & (amtr >= 1.2), 6, np.where((r1v >= 0.02) & (outp >= 0.01) & (amtr >= 1.1), 3, 0)))
            clx = np.where((p180v >= 0.70) & (amtr >= 2.2) & (up1 >= 0.35) & (r1v < 0), -12, 0)
            fh2 = fh_t[cjs2]; sq2 = fh_sq_t[cjs2]; pmn2 = pm_nf_t[cjs2]; pmp2 = pm_p4_t[cjs2]
            r5_pt = np.where(sq2 >= 0.95, 10, np.where(sq2 >= 0.78, 6, np.where(sq2 >= 0.50, 2, 0))) + np.where(pmn2 >= 1.0, 4, 0)
            crd2 = np.where((pmp2 >= 3) | (fh2 >= 220), -10, np.where((pmp2 >= 2) | (fh2 >= 120), -5, 0))
            sc_s2_zf = (60 + w_pts + r2_pt + r3_pt + clx).astype(np.int32)
            sc_s2_v33 = (sc_s2_zf + r5_pt + crd2).astype(np.int32)
            fhc2 = env["fh_qcore_cnt"][t, cjs2].astype(np.float64)
            sqc2 = env["f_fh_qcore_sq"][t, cjs2].astype(np.float64)
            pmnc2 = env["f_pm_qcore_nf"][t, cjs2].astype(np.float64)
            pmpc2 = env["pm_qcore_p4"][t, cjs2].astype(np.float64)
            r5_qc = np.where(sqc2 >= 0.95, 10, np.where(sqc2 >= 0.78, 6, np.where(sqc2 >= 0.50, 2, 0))) + np.where(pmnc2 >= 1.0, 4, 0)
            crd_qc = np.where((pmpc2 >= 3) | (fhc2 >= 220), -10, np.where((pmpc2 >= 2) | (fhc2 >= 120), -5, 0))
            sc_s2_qcore = (sc_s2_zf + r5_qc + crd_qc).astype(np.int32)
            tie_s2 = np.nan_to_num(rkw, nan=0.0) + 0.2 * np.nan_to_num(sw2_el, nan=0.5)
            g_s2 = int(bool(m["g1c"][t]) and bool(m["rebound_ok"][t]))
            if g_s2:
                keep2 = (sc_s2_v33 >= 76) | (sc_s2_zf >= 71) | (sc_s2_qcore >= 76)
                for k_i in np.flatnonzero(keep2).tolist():
                    j = int(cjs2[k_i]); k2_j = int(s2j[k_i])
                    cand_pairs_by_ti[t].add(j)
                    s2_rows.append({
                        "date": ds, "ti": t, "j": j, "ticker": str(env["tickers"][j]), "code": str(env["codes"][j]),
                        "sw2": env["sw2_names"][k2_j] if ok2j[k_i] else "未知",
                        "score_zf_base": int(sc_s2_zf[k_i]), "score_v33_orig": int(sc_s2_v33[k_i]), "score_v33_qcore": int(sc_s2_qcore[k_i]),
                        "s2_r5_chip": int(r5_pt[k_i]), "s2_crd": int(crd2[k_i]), "s2_r5_qcore": int(r5_qc[k_i]), "s2_crd_qcore": int(crd_qc[k_i]),
                        "s2_sw2_el": float(sw2_el[k_i]), "s2_tie_orig": float(tie_s2[k_i]), "macro_gate": g_s2,
                    })

        # ---- S3 Intact Main-Trend V3 Pool ----
        cjs3 = cjs2
        if len(cjs3):
            s3j = s2_id[cjs3]; ok3j = ok2_all[cjs3]
            rlv = np.zeros(len(cjs3)); il3_s = np.full(len(cjs3), np.nan); t5_rk = np.full(len(cjs3), 999, np.int16)
            rlv[ok3j] = env["k_ret_pct"][t, s3j[ok3j]]; il3_s[ok3j] = env["k_inst3_t1"][t, s3j[ok3j]]; t5_rk[ok3j] = env["k2_t5_rk20"][t, s3j[ok3j]]
            p18 = env["pos180"][t, cjs3]; bk18 = env["brk180"][t, cjs3]; fin18 = np.isfinite(bk18) & np.isfinite(p18)
            r1_pt = np.zeros(len(cjs3), np.int32)
            r1_pt[fin18 & (p18 < 0.45)] = 4; r1_pt[fin18 & (p18 >= 0.55) & (p18 <= 0.88)] = 7; r1_pt[fin18 & (bk18 >= 0.88) & (p18 <= 0.92)] = 10
            r1_pt[fin18 & (p18 > 0.92) & (rlv >= 0.70)] -= 10
            i20 = env["f_intra_sw2_r20"][t, cjs3]; i60 = env["f_intra_sw2_r60"][t, cjs3]; fi20 = np.isfinite(i20)
            r2_noamt = np.where(fi20 & (i20 >= 0.85), 8, np.where(fi20 & (i20 >= 0.65), 5, np.where(fi20 & (i20 < 0.45), -4, 0))) + np.where(np.isfinite(i60) & (i60 >= 0.75), 4, 0)
            acv, m20v, m60v, slv = env["ac_ff"][t, cjs3], env["ma20"][t, cjs3], env["ma60"][t, cjs3], env["ma20_sl5"][t, cjs3]
            vwv = np.nan_to_num(env["f_vwap_s20"][t, cjs3].astype(np.float64), nan=0.0)
            ab20 = np.isfinite(m20v) & (acv > m20v); bull = ab20 & np.isfinite(m60v) & np.isfinite(slv) & (m60v < m20v) & (slv > 0)
            r3_trim = np.where(bull, 5, np.where(~ab20, -14, 0)) + np.where(vwv >= 0.76, 3, 0)
            r4_str = np.where(np.isfinite(il3_s), np.where(il3_s >= 0.50, 12, np.where(il3_s > 0.0, 6, -12)), -6)

            fsq3 = np.nan_to_num(fh_sq_t[cjs3], nan=0.0); fc3 = np.nan_to_num(fh_t[cjs3], nan=0.0)
            pm3 = np.nan_to_num(pm_p4_t[cjs3], nan=0.0); dd3 = np.nan_to_num(env["dd120_h"][t, cjs3], nan=0.0)
            m4_3 = np.nan_to_num(env["mr40_s3"][t, cjs3], nan=0.0)
            dual_m = ((m4_3 >= 0.50) & (np.where(fi20, i20, 0.0) >= 0.70)) | ((fc3 <= 60.0) & (pm3 <= 2.0) & (dd3 <= -0.25))
            r7_pt = np.where(fsq3 >= 0.983, 8, np.where(fsq3 >= 0.788, 4, 0)) + np.where(dual_m, 4, 0)
            e20v = np.nan_to_num(env["d_is_20cm_el"][t, cjs3].astype(np.float64), nan=0.0); wbv = np.nan_to_num(env["d_wash_bell"][t, cjs3].astype(np.float64), nan=0.0)
            r8_pt = np.where(env["is_20cm"][cjs3], 4, 0) + np.where(e20v >= 0.83, 8, 0) + np.where(wbv >= 0.78, 4, 0)
            dist3 = np.isfinite(il3_s) & (il3_s < 0.0)
            t_hi = (fc3 >= 200.0) & (pm3 >= 3.0); t_lo = (fc3 >= 120.0) & (pm3 >= 2.0) & (~t_hi)
            r9_base = np.where(dist3 & t_hi, -8, np.where(dist3 & t_lo, -4, 0))
            r9_uncond = np.where((fc3 >= 200.0) & (pm3 >= 2.0), np.where(dist3, -10, -6), r9_base)

            il_pos = np.isfinite(il3_s) & (il3_s >= 0.0)
            sec_o = np.where((t5_rk <= 5) & il_pos, 12, np.where((t5_rk <= 12) & il_pos, 6, np.where(t5_rk <= 25, 0, -10)))
            sc_s3_zf = (50 + r1_pt + r2_noamt + r3_trim + r4_str + r8_pt + sec_o).astype(np.int32)
            sc_s3_v33 = (sc_s3_zf + r7_pt + r9_uncond).astype(np.int32)
            bk_s = np.where(np.isfinite(bk18), bk18, 0.0)
            tie_s3 = bk_s * 1e4 + np.clip(amt20_t[cjs3], 0.0, 9999.0) * 1e-2
            g_s3 = int(bool(m["g1b"][t]))
            if g_s3:
                keep3 = (sc_s3_v33 >= 90) | (sc_s3_zf >= 78)
                for k_i in np.flatnonzero(keep3).tolist():
                    j = int(cjs3[k_i]); k2_j = int(s3j[k_i])
                    cand_pairs_by_ti[t].add(j)
                    s3_rows.append({
                        "date": ds, "ti": t, "j": j, "ticker": str(env["tickers"][j]), "code": str(env["codes"][j]),
                        "sw2": env["sw2_names"][k2_j] if ok3j[k_i] else "未知",
                        "score_zf_base": int(sc_s3_zf[k_i]), "score_v33_orig": int(sc_s3_v33[k_i]),
                        "s3_r7_chip": int(r7_pt[k_i]), "s3_r9_crowd": int(r9_uncond[k_i]),
                        "s3_sec_sw2": int(sec_o[k_i]), "s3_t5_rk": int(t5_rk[k_i]),
                        "s3_tie_orig": float(tie_s3[k_i]), "macro_gate": g_s3,
                    })

        # ---- S4 Intact US-Mapping V3 Pool ----
        cid_t = np.where(ok2_all & (env["us_s4_sw2_cid"][np.clip(s2_id, 0, k2 - 1)] >= 0), env["us_s4_sw2_cid"][np.clip(s2_id, 0, k2 - 1)],
                         np.where((s1_id >= 0) & (s1_id < k1), env["us_s4_sw1_cid"][np.clip(s1_id, 0, k1 - 1)], -1))
        has_us = cid_t >= 0; clip_c = np.clip(cid_t, 0, 6)
        us_r20 = np.where(has_us, env["us_s4_r20"][t, clip_c], np.nan); us_r60 = np.where(has_us, env["us_s4_r60"][t, clip_c], np.nan); us_ex20 = np.where(has_us, env["us_s4_ex20"][t, clip_c], np.nan)
        sc20 = us_r20 - np.nan_to_num(r20_t, nan=0.0); sc60 = us_r60 - np.nan_to_num(r60_t, nan=0.0)
        ac_t = env["ac_ff"][t]; ao_t = env["adj_open"][t]; m20_t = env["ma20"][t]; m60_t = env["ma60"][t]; m20s_t = env["ma20_sl5"][t]
        e4_wide = (ht_t & env["buyable_day"][t] & (~st_t) & (~env["gov_nofin"][t]) & (dl_t >= 120) & (rcl_t >= 1.2) & (amt20_t >= 2.0)
                   & (np.nan_to_num(env["zt_5d_stock"][t], nan=0.0) <= 2.0) & has_us & np.isfinite(us_r20) & (us_r20 >= 0.01) & np.isfinite(us_ex20)
                   & (us_ex20 >= -0.01) & (sc20 >= 0.01) & np.isfinite(m20_t) & (ac_t >= m20_t * 0.96) & np.isfinite(r1_t) & (r1_t >= 0.005) & (ac_t > ao_t))
        g_s4 = int(not bool(m["g1c"][t]))
        for j in np.flatnonzero(e4_wide).tolist():
            k2_j = int(s2_id[j]); s20v, ux20v, ur60v, s60v = float(sc20[j]), float(us_ex20[j]), float(us_r60[j]), float(sc60[j])
            i3v = float(env["k_inst3_t1"][t, k2_j]) if ok2_all[j] else np.nan; s2dv = float(env["d20_rk"][t, k2_j]) if ok2_all[j] else np.nan
            in20v = float(env["f_intra_sw2_r20"][t, j]); r1v = float(r1_t[j]); arv = float(env["amtr20"][t, j]); a2060 = float(env["amt20v60"][t, j])
            b_sc20 = 16 if s20v >= 0.22 else (10 if s20v >= 0.12 else 4)
            b_ux20 = 8 if ux20v >= 0.06 else (4 if ux20v >= 0.02 else 0)
            b_us60 = 6 if (np.isfinite(ur60v) and ur60v >= 0.15 and np.isfinite(s60v) and s60v >= 0.10) else 0
            b_i3 = (12 if i3v >= 0.50 else (6 if i3v > 0 else (-12 if i3v < -0.20 else -4))) if np.isfinite(i3v) else 0
            b_s2d = ((8 if s2dv >= 0.70 else (4 if s2dv >= 0.55 else -6)) if np.isfinite(s2dv) else 0) + (4 if (np.isfinite(in20v) and in20v >= 0.65) else 0)
            fhv, pmv = fh_t[j], pm_p4_t[j]
            b_crw = (12 if (fhv <= 50 and pmv <= 3) else (7 if (fhv <= 80 and pmv <= 4) else (-8 if (fhv > 140 or pmv >= 5) else 0))) + (
                5 if (pm_nf_t[j] >= 1.0 or fh_sq_t[j] >= 0.78) else 0
            )
            b_ign = (10 if (env["is_20cm"][j] and r1v >= 0.05 and arv >= 1.25) else (7 if (r1v >= 0.03 and arv >= 1.20) else (3 if (r1v >= 0.015 and arv >= 1.10) else 0))) + (4 if (np.isfinite(a2060) and a2060 >= 1.20) else 0)
            b_trd = 6 if (ac_t[j] >= m20_t[j] and np.isfinite(m60_t[j]) and m20_t[j] >= m60_t[j] * 0.97 and np.isfinite(m20s_t[j]) and m20s_t[j] > 0) else (2 if ac_t[j] >= m20_t[j] else 0)
            pv = float(env["pos120"][t, j]) if np.isfinite(env["pos120"][t, j]) else 0.5
            b_pos = 4 if pv <= 0.72 else (-10 if pv > 0.85 else -6)
            sh5v = float(env["k2_sh_5d"][t, k2_j]) if (ok2_all[j] and np.isfinite(env["k2_sh_5d"][t, k2_j])) else 0.0
            b_clm = (-8 if sh5v >= 0.042 else 0) + (-10 if (env["xq_surge_5v60"][t, j] >= 2.5 or env["ind_rep_p95"][t, j]) else 0)
            br_acc_v = float(env["br_cov_accel"][t, j])
            b_br = 4 if (env["br_fc_30d"][t, j] >= 1 or (np.isfinite(br_acc_v) and br_acc_v >= 1.5)) else 0
            sc4_zf = int(50 + b_sc20 + b_ux20 + b_us60 + b_i3 + b_s2d + b_ign + b_trd + b_pos + b_clm + b_br)
            sc4_v33 = int(sc4_zf + b_crw)
            strict4 = int(amt20_t[j] >= 2.5 and us_r20[j] >= 0.04 and us_ex20[j] >= 0.01 and s20v >= 0.05 and ac_t[j] >= m20_t[j] * 0.99 and r1v >= 0.015)
            cand_pairs_by_ti[t].add(j)
            s4_rows.append({
                "date": ds, "ti": t, "j": j, "ticker": str(env["tickers"][j]), "code": str(env["codes"][j]),
                "sw2": env["sw2_names"][k2_j] if ok2_all[j] else "未知",
                "score_zf_base": sc4_zf, "score_v33_orig": sc4_v33, "s4_b_crw": int(b_crw),
                "s4_strict_gate": strict4, "s4_us_cid": int(cid_t[j]),
                "s4_us_r20": float(us_r20[j]), "s4_us_r60": float(ur60v), "s4_us_ex20": float(ux20v),
                "s4_scis20": float(s20v), "s4_scis60": float(s60v), "macro_gate": g_s4,
            })

    kpl_map = br._replay_kpl_and_concept_pit(env, cand_pairs_by_ti, end_cutoff)

    uniq_j = np.array(sorted({j for s in cand_pairs_by_ti.values() for j in s}), dtype=np.int32)
    j_old2sub = {int(old_j): i for i, old_j in enumerate(uniq_j)}
    lim_ev = np.where(env["is_st"][:, uniq_j], np.float32(0.05), np.where(env["is_20cm"][uniq_j][None, :], np.float32(0.20), np.float32(0.10)))
    buyable_open = env["ht"][:, uniq_j] & (~env["is_st"][:, uniq_j]) & (~env["one_zt"][:, uniq_j]) & (~env["zt_open"][:, uniq_j]) & (env["adj_open"][:, uniq_j] > 0)
    sellable_open = env["ht"][:, uniq_j] & env["sellable_day"][:, uniq_j] & (env["adj_open"][:, uniq_j] > 0)
    sellable_close = env["ht"][:, uniq_j] & (~(env["r1"][:, uniq_j] <= (-lim_ev + 0.0025)))
    sim_hub = {
        "dates": dates, "d2i": {str(d): i for i, d in enumerate(dates)},
        "tickers": env["tickers"][uniq_j], "codes": env["codes"][uniq_j], "j_old2sub": j_old2sub, "uniq_j": uniq_j,
        "sw2": env["sw2"][:, uniq_j], "sw2_names": env["sw2_names"],
        "ht": env["ht"][:, uniq_j], "adj_open": env["adj_open"][:, uniq_j], "adj_high": env["adj_high"][:, uniq_j],
        "adj_low": env["adj_low"][:, uniq_j], "ac_ff": env["ac_ff"][:, uniq_j], "r20": env["r20"][:, uniq_j],
        "is_20cm": env["is_20cm"][uniq_j], "s5a_strict": env["s5a_strict"][:, uniq_j],
        "buyable_open": buyable_open, "sellable_open": sellable_open, "sellable_close": sellable_close,
        "csi300_cc_ret": m["csi300_cc_ret"], "sched_valve": m["sched_valve"], "w1_exempt": m["w1_exempt"],
        "g1b": m["g1b"], "g1c": m["g1c"], "rebound_ok": m["rebound_ok"],
    }

    pools = {}
    for sname, rows in (("S1", s1_rows), ("S2", s2_rows), ("S3", s3_rows), ("S4", s4_rows)):
        df = pd.DataFrame(rows)
        if not df.empty:
            df["j_sub"] = df["j"].map(j_old2sub).astype(np.int32)
            k_cols = [k for k in next(iter(kpl_map.values())).keys()] if kpl_map else []
            for kc in k_cols:
                dv = "" if kc == "d6_kpl_act_nm" else np.nan
                df[kc] = [kpl_map.get((int(ti_v), int(j_v)), {}).get(kc, dv) for ti_v, j_v in zip(df["ti"], df["j"])]
            if sname == "S3":
                sec_d = np.maximum(df["s3_sec_sw2"].to_numpy(np.int32), np.nan_to_num(df["d6_kpl_act_sec"].to_numpy(np.float64), nan=-10.0).astype(np.int32))
                df["s3_sec_dual"] = sec_d
                df["score_theme_secin20"] = df["score_v33_orig"].to_numpy(np.int32) - df["s3_sec_sw2"].to_numpy(np.int32) + sec_d
                df["score_theme_secin20_zf"] = df["score_zf_base"].to_numpy(np.int32) - df["s3_sec_sw2"].to_numpy(np.int32) + sec_d
        pools[sname] = df
    return pools, sim_hub


def attach_inst_holding_factors(df: pd.DataFrame, env: dict[str, Any]) -> pd.DataFrame:
    """Attach strictly PIT holding-count & top50_pm factors (whitelisted per 2026-11-28)."""
    if df.empty:
        return df.copy()
    ti_a = df["ti"].to_numpy(np.int32)
    j_a = df["j"].to_numpy(np.int32)
    out = df.copy()
    fc = env["fund_cnt"][ti_a, j_a].astype(np.float32)
    fc_q = env["fund_cnt_qoq"][ti_a, j_a].astype(np.float32)
    fsq = env["f_fh_sweet_qoq"][ti_a, j_a].astype(np.float32)
    pm_h = env["pm_n_hold"][ti_a, j_a].astype(np.float32)
    pm_m4 = env["pm_max4q"][ti_a, j_a].astype(np.float32)
    pm_p4 = env["pm_prev4q_max"][ti_a, j_a].astype(np.float32)
    pm_nf = env["f_pm_newface_anti_old"][ti_a, j_a].astype(np.float32)

    out["f_fund_cnt"] = fc
    out["f_fund_log"] = np.log1p(np.maximum(fc, 0.0)).astype(np.float32)
    out["f_fund_cnt_qoq"] = fc_q
    out["f_fh_sweet_qoq"] = fsq
    out["f_pm_n_hold"] = pm_h
    out["f_pm_max4q"] = pm_m4
    out["f_pm_prev4q_max"] = pm_p4
    out["f_pm_newface_anti_old"] = pm_nf
    out["f_fund_crowd_flag"] = ((fc >= 150.0) | (pm_p4 >= 3.0)).astype(np.float32)
    rt_s = np.nan_to_num(out["d1_real_turn"].to_numpy(np.float64), nan=10.0) if "d1_real_turn" in out.columns else 10.0
    out["f_fund_sweet_x_lock"] = (fsq * (1.0 / (1.0 + rt_s / 10.0))).astype(np.float32)
    fqc_c = env["fh_qcore_cnt"][ti_a, j_a].astype(np.float32)
    fqc_s = env["f_fh_qcore_sq"][ti_a, j_a].astype(np.float32)
    pmqc_p = env["pm_qcore_p4"][ti_a, j_a].astype(np.float32)
    pmqc_n = env["f_pm_qcore_nf"][ti_a, j_a].astype(np.float32)
    out["f_fh_qcore_cnt"] = fqc_c
    out["f_fh_qcore_sq"] = fqc_s
    out["f_pm_qcore_p4"] = pmqc_p
    out["f_pm_qcore_nf"] = pmqc_n
    out["f_fh_qcore_x_lock"] = (fqc_s * (1.0 / (1.0 + rt_s / 10.0))).astype(np.float32)
    assert_v2_compliant(out, "attach_inst_holding_factors")
    return out


def compute_exact_k2_sh5d(env: dict[str, Any]) -> np.ndarray:
    """Fix wave1b k2_sh_5d bug: compute exact SW2 5d stock trading turnover share matching v3_data_feed._compute_s2_desoe."""
    t_len, _ = env["ht"].shape
    k2 = len(env["sw2_names"])
    unk2 = env["unk2"]
    ind_amt = np.zeros((t_len, k2), dtype=np.float64)
    mkt_amt = np.zeros(t_len, dtype=np.float64)
    valid_k = np.zeros((t_len, k2), dtype=bool)
    for ti in range(t_len):
        ok_b = env["ht"][ti] & (~env["is_st"][ti]) & np.isfinite(env["r1"][ti])
        ok = ok_b & (env["sw2"][ti] >= 0) & (env["sw2"][ti] != unk2) & (env["sw2"][ti] < k2)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        mkt_amt[ti] = float(np.nansum(env["amt_yi"][ti, ok_b]))
        gs = env["sw2"][ti, idx]
        ga = np.nan_to_num(env["amt_yi"][ti, idx], nan=0.0).astype(np.float64)
        valid_k[ti, np.unique(gs)] = True
        ind_amt[ti] = np.bincount(gs, weights=ga, minlength=k2)
    sh_i = np.where(mkt_amt[:, None] > 1.0, ind_amt / np.maximum(mkt_amt[:, None], 1.0), 0.0)
    return br.roll_mean(np.where(valid_k, sh_i.astype(np.float32), np.nan), 5, 3)


def build_and_cache_v2_assets(end_cutoff: str = "2026-12-02", use_cache: bool = True) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    cache_dir = V2_DIR / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = end_cutoff.replace("-", "")
    sim_p = cache_dir / f"sim_hub_{tag}.npz"
    meta_p = cache_dir / f"sim_meta_{tag}.json"
    pool_ps = {k: cache_dir / f"pool_{k.lower()}_{tag}.parquet" for k in ("S1", "S2", "S3", "S4")}

    if use_cache and sim_p.exists() and meta_p.exists() and all(p.exists() for p in pool_ps.values()):
        npz = np.load(sim_p)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        sim_hub = {k: npz[k] for k in npz.files}
        sim_hub.update({
            "dates": np.array(meta["dates"], dtype="<U10"),
            "d2i": {d: i for i, d in enumerate(meta["dates"])},
            "tickers": np.array(meta["tickers"], dtype="<U12"),
            "codes": np.array(meta["codes"], dtype="<U6"),
            "sw2_names": meta["sw2_names"],
        })
        pools = {k: pd.read_parquet(p) for k, p in pool_ps.items()}
        print(f"[V2 Cache Hit] cutoff={end_cutoff} rss={br.rss_mb()}MB")
        return pools, sim_hub

    env = br.build_core_env(end_cutoff=end_cutoff)
    env["k2_sh_5d"] = compute_exact_k2_sh5d(env)
    inst = load_inst_holdings_local(env["dates"], env["codes"], end_cutoff)
    env.update(inst)
    us_rep_exact = load_exact_us_and_reports_v33(env["dates"], end_cutoff, env["codes"], env["sw2"], env["sw2_names"], env["unk2"])
    env.update(us_rep_exact)

    pools, sim_hub = extract_intact_v33_pools(env, end_cutoff=end_cutoff)
    all_codes = sorted({c for df in pools.values() if not df.empty for c in df["code"].astype(str).str.zfill(6).unique()})
    aux = br._build_aux_lookup(set(all_codes), env["dates"], end_cutoff)
    hold_map = {"S1": 40, "S2": 10, "S3": 10, "S4": 20}
    for k in ("S1", "S2", "S3", "S4"):
        if not pools[k].empty:
            pools[k] = br.enrich_candidates_226f(pools[k], env, end_cutoff, aux=aux)
            pools[k] = attach_inst_holding_factors(pools[k], env)
            pools[k] = br.attach_forward_open_returns(pools[k], sim_hub, hold_days=hold_map[k], rt_bps=30.0)
            pools[k].to_parquet(pool_ps[k], index=False, compression="zstd")
    del env, aux, inst, us_rep_exact
    gc.collect()

    arr_keys = ["uniq_j", "sw2", "ht", "adj_open", "adj_high", "adj_low", "ac_ff", "r20", "is_20cm", "s5a_strict",
                "buyable_open", "sellable_open", "sellable_close", "csi300_cc_ret", "sched_valve", "w1_exempt", "g1b", "g1c", "rebound_ok"]
    np.savez_compressed(sim_p, **{k: sim_hub[k] for k in arr_keys})
    meta_p.write_text(json.dumps({"dates": sim_hub["dates"].tolist(), "tickers": sim_hub["tickers"].tolist(),
                                  "codes": sim_hub["codes"].tolist(), "sw2_names": sim_hub["sw2_names"]}), encoding="utf-8")
    sz_str = {k: len(v) for k, v in pools.items()}
    print(f"[V2 Built & Cached] cutoff={end_cutoff} rss={br.rss_mb()}MB sizes={sz_str}")
    return pools, sim_hub


def load_v2_track(strat_code: str, end_cutoff: str = "2026-12-02") -> tuple[pd.DataFrame, dict[str, Any]]:
    cache_dir = V2_DIR / "_cache"
    tag = end_cutoff.replace("-", "")
    sim_p = cache_dir / f"sim_hub_{tag}.npz"
    meta_p = cache_dir / f"sim_meta_{tag}.json"
    pool_p = cache_dir / f"pool_{strat_code.lower()}_{tag}.parquet"
    if not (sim_p.exists() and meta_p.exists() and pool_p.exists()):
        pools, sh = build_and_cache_v2_assets(end_cutoff=end_cutoff, use_cache=True)
        return pools[strat_code], sh
    npz = np.load(sim_p)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    sim_hub = {k: npz[k] for k in npz.files}
    sim_hub.update({
        "dates": np.array(meta["dates"], dtype="<U10"),
        "d2i": {d: i for i, d in enumerate(meta["dates"])},
        "tickers": np.array(meta["tickers"], dtype="<U12"),
        "codes": np.array(meta["codes"], dtype="<U6"),
        "sw2_names": meta["sw2_names"],
    })
    return pd.read_parquet(pool_p), sim_hub


def simulate_v2_single_slot(
    cand_df: pd.DataFrame,
    sim_hub: dict[str, Any],
    score_col: str,
    thr: float,
    hold_days: int,
    rt_bps: float = 30.0,
    mode: str = "B",
    tie_col: str | None = None,
    apply_s5a: bool = True,
    s1_cooldown: int = 0,
    s1_upgrade: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    max_exit_date: str | None = None,
    exclude_924: bool = False,
    extra_filter: np.ndarray | None = None,
    prefilter_buyable_before_top3: bool = False,
    mark_open_eod_end: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Exact V3.3-parity single-slot simulator (supports prefilter_buyable_before_top3 for S2 & HOLDING_OPEN_EOD)."""
    dates = sim_hub["dates"]; T = len(dates)
    c_buy = 0.00125 * (rt_bps / 30.0)
    c_sell = 0.00175 * (rt_bps / 30.0)
    t_lo = int(np.searchsorted(dates, start_date or IS_START, side="left"))
    t_hi = int(np.searchsorted(dates, end_date or str(dates[-1]), side="right")) - 1
    t_ex_cap = min(T - 1, int(np.searchsorted(dates, max_exit_date, side="right")) - 1) if max_exit_date else (T - 1)

    m_mask = (cand_df["macro_gate"].to_numpy(int) == 1) & (cand_df[score_col].to_numpy(float) >= thr)
    if extra_filter is not None: m_mask &= extra_filter
    sub = cand_df[m_mask].copy()
    by_ts: dict[int, list[dict]] = defaultdict(list)
    if not sub.empty:
        sub["_tie"] = sub[tie_col].to_numpy(float) if (tie_col and tie_col in sub.columns) else 0.0
        sub = sub.sort_values(["ti", score_col, "_tie", "j"], ascending=[True, False, False, True], kind="mergesort")
        for r in sub.itertuples(index=False):
            ts = int(r.ti)
            if ts < t_lo or ts > t_hi: continue
            ds_s = str(r.date)
            if exclude_924 and (VAL_924_LO <= ds_s <= VAL_924_HI): continue
            by_ts[ts].append({"m": int(r.j_sub), "j": int(r.j), "ticker": r.ticker, "code": r.code, "sw2": r.sw2, "sc": float(getattr(r, score_col))})

    ht, ao, ah, ac = sim_hub["ht"], sim_hub["adj_open"], sim_hub["adj_high"], sim_hub["ac_ff"]
    bo, so, sc_ok, r20, s5a = sim_hub["buyable_open"], sim_hub["sellable_open"], sim_hub["sellable_close"], sim_hub["r20"], sim_hub["s5a_strict"]

    def _is_buy(ts: int, t_ent: int, c: dict, min_gap: float = -9.0):
        m = c["m"]
        if t_ent > t_ex_cap or not bo[t_ent, m]: return None
        px_e = float(ao[t_ent, m]); prev_c = float(ac[ts, m])
        if not (np.isfinite(px_e) and px_e > 0 and np.isfinite(prev_c) and prev_c > 0): return None
        gap = px_e / prev_c - 1.0
        r20_v = float(r20[ts, m]) if np.isfinite(r20[ts, m]) else 0.0
        if gap < min_gap or gap > 0.08 or (r20_v > 0 and gap > 0.05): return None
        return px_e, gap

    def _pick(ts: int, t_ent: int, min_sc: float | None = None, min_gap: float = -9.0):
        raw = [c for c in by_ts.get(ts, []) if (min_sc is None or c["sc"] > min_sc) and (not (apply_s5a and bool(s5a[ts, c["m"]])))]
        if prefilter_buyable_before_top3:
            raw = [c for c in raw if (t_ent <= t_ex_cap and bool(bo[t_ent, c["m"]]))]
        for rk, c in enumerate(raw[:3], 1):
            b_ok = _is_buy(ts, t_ent, c, min_gap=min_gap)
            if b_ok is not None:
                return rk, c, b_ok[0], b_ok[1]
        return None

    ew_day_rets = []
    for ts in sorted(by_ts):
        if ts + 1 > t_ex_cap: continue
        day_r = []
        for c in by_ts[ts]:
            if apply_s5a and bool(s5a[ts, c["m"]]): continue
            b_ok = _is_buy(ts, ts + 1, c)
            if b_ok is None: continue
            px_e, _ = b_ok; m = c["m"]
            ex_t = min(t_ex_cap, ts + 1 + hold_days)
            while ex_t < t_ex_cap and not so[ex_t, m]: ex_t += 1
            px_x = float(ao[ex_t, m]) if (so[ex_t, m] and np.isfinite(ao[ex_t, m]) and ao[ex_t, m] > 0) else float(ac[ex_t, m])
            if np.isfinite(px_x) and px_x > 0:
                day_r.append(((1.0 - c_sell) * px_x) / ((1.0 + c_buy) * px_e) - 1.0)
        if day_r: ew_day_rets.append(float(np.mean(day_r)))

    cash = 1.0; pos = None; last_s1_sig = -999; trades = []; daily_rets = []
    for t in range(max(1, t_lo), t_ex_cap + 1):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        sold_today = False
        if pos is not None:
            m = pos["m"]
            do_sell = pos["pending"] or (t - pos["ent_t"] >= hold_days) or (mode == "A" and t >= pos["t_peak"])
            if (not do_sell) and s1_upgrade and pos.get("swaps_done", 0) == 0 and (1 <= t - pos["ent_t"] <= 8):
                pk = _pick(t - 1, t, min_sc=pos["sc"], min_gap=-0.03)
                if pk is not None and pk[1]["m"] != m and so[t, m]:
                    px_x = float(ao[t, m]); proc = pos["sh"] * px_x * (1.0 - c_sell)
                    trades.append({"ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                                   "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]), "hold_days": int(t - pos["ent_t"]),
                                   "score": pos["sc"], "ret": proc / pos["cb"] - 1.0, "peak_held": pos["peak_h"], "exit_reason": "UPGRADE_SWITCH"})
                    cash = proc; pos = None; sold_today = True
                    rk, c, px_e, gap = pk; cb = cash
                    if s1_cooldown > 0: last_s1_sig = t - 1
                    w_hi = min(t_ex_cap, t + hold_days); tp = w_hi
                    if mode == "A" and t + 1 <= w_hi:
                        best_ah = -1.0
                        for k in range(t + 1, w_hi + 1):
                            if ht[k, c["m"]] and sc_ok[k, c["m"]] and np.isfinite(ah[k, c["m"]]) and ah[k, c["m"]] > best_ah:
                                best_ah = float(ah[k, c["m"]]); tp = k
                    pos = {"m": c["m"], "ticker": c["ticker"], "code": c["code"], "sw2": c["sw2"], "sig_t": t - 1, "ent_t": t, "px_in": px_e, "cb": cb,
                           "sh": (cb / (1.0 + c_buy)) / px_e, "last_ac": px_e, "peak_h": 0.0, "pending": False, "sc": c["sc"], "t_peak": tp, "rsn": "", "swaps_done": 1}
                    cash = 0.0
            if pos is not None and do_sell:
                can_s = so[t, m] if (mode == "B" or pos["pending"]) else (sc_ok[t, m] or so[t, m])
                if can_s or t == t_ex_cap:
                    if mode == "A" and t == pos["t_peak"] and not pos["pending"] and np.isfinite(ah[t, m]):
                        px_x = float(ah[t, m]); rsn = f"PEAK_IN_{hold_days}D"
                    elif so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                        px_x = float(ao[t, m]); rsn = pos["rsn"] or f"TIME_EXIT_{hold_days}D"
                    else:
                        px_x = float(ac[t, m]); rsn = "END_MARK"
                    proc = pos["sh"] * px_x * (1.0 - c_sell)
                    trades.append({"ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                                   "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]), "hold_days": int(max(1, t - pos["ent_t"])),
                                   "score": pos["sc"], "ret": proc / pos["cb"] - 1.0, "peak_held": pos["peak_h"], "exit_reason": rsn})
                    cash = proc; pos = None; sold_today = True
                else:
                    pos["pending"] = True

        if pos is None and not sold_today and t <= min(t_hi + 1, t_ex_cap - 1):
            ts = t - 1
            if ts >= t_lo and (s1_cooldown == 0 or (ts - last_s1_sig >= s1_cooldown)):
                pk = _pick(ts, t)
                if pk is not None:
                    rk, c, px_e, gap = pk; cb = cash
                    if s1_cooldown > 0: last_s1_sig = ts
                    w_hi = min(t_ex_cap, t + hold_days); tp = w_hi
                    if mode == "A" and t + 1 <= w_hi:
                        best_ah = -1.0
                        for k in range(t + 1, w_hi + 1):
                            if ht[k, c["m"]] and sc_ok[k, c["m"]] and np.isfinite(ah[k, c["m"]]) and ah[k, c["m"]] > best_ah:
                                best_ah = float(ah[k, c["m"]]); tp = k
                    pos = {"m": c["m"], "ticker": c["ticker"], "code": c["code"], "sw2": c["sw2"], "sig_t": ts, "ent_t": t, "px_in": px_e, "cb": cb,
                           "sh": (cb / (1.0 + c_buy)) / px_e, "last_ac": px_e, "peak_h": 0.0, "pending": False, "sc": c["sc"], "t_peak": tp, "rsn": ""}
                    cash = 0.0

        if pos is not None:
            m = pos["m"]
            cur_ac = float(ac[t, m]) if (ht[t, m] and np.isfinite(ac[t, m]) and ac[t, m] > 0) else pos["last_ac"]
            cur_ah = float(ah[t, m]) if (ht[t, m] and np.isfinite(ah[t, m]) and ah[t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac; pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
        else:
            end_eq = cash
        daily_rets.append(end_eq / max(prev_eq, 1e-12) - 1.0)

    if pos is not None and mark_open_eod_end:
        px_x = float(pos["last_ac"]); proc = pos["sh"] * px_x * (1.0 - c_sell)
        trades.append({"ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                       "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t_ex_cap]), "hold_days": int(t_ex_cap - pos["ent_t"]),
                       "score": pos["sc"], "ret": proc / pos["cb"] - 1.0, "peak_held": pos["peak_h"], "exit_reason": "HOLDING_OPEN_EOD"})

    tdf = pd.DataFrame(trades)
    dr = np.asarray(daily_rets, dtype=np.float64)
    c3 = sim_hub["csi300_cc_ret"][max(1, t_lo) : t_ex_cap + 1]
    stats = br.compute_split_stats(tdf, dr, c3, ew_day_rets)
    return tdf, stats


def simulate_v2_merged(
    strat_cfgs: dict[str, dict[str, Any]],
    sim_hub: dict[str, Any],
    rt_bps: float = 30.0,
    mode: str = "B",
    start_date: str | None = None,
    end_date: str | None = None,
    max_exit_date: str | None = None,
    exclude_924: bool = False,
    s1_upgrade: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Exact V3.3-parity 4-strategy 100% single-slot simulator (P_S1_S3_S2_S4 + R2 yield + s5a_strict)."""
    dates = sim_hub["dates"]; T = len(dates)
    c_buy = 0.00125 * (rt_bps / 30.0)
    c_sell = 0.00175 * (rt_bps / 30.0)
    t_lo = int(np.searchsorted(dates, start_date or IS_START, side="left"))
    t_hi = int(np.searchsorted(dates, end_date or str(dates[-1]), side="right")) - 1
    t_ex_cap = min(T - 1, int(np.searchsorted(dates, max_exit_date, side="right")) - 1) if max_exit_date else (T - 1)

    by_ts_fam: dict[str, dict[int, list[dict]]] = {}
    for fam in ("S1", "S3", "S2", "S4"):
        cfg = strat_cfgs[fam]; cdf = cfg["df"]; sc_c = cfg["score_col"]; thr = cfg["thr"]
        m_mask = (cdf["macro_gate"].to_numpy(int) == 1) & (cdf[sc_c].to_numpy(float) >= thr)
        if cfg.get("extra_filter") is not None: m_mask &= cfg["extra_filter"]
        sub = cdf[m_mask].copy()
        fmap: dict[int, list[dict]] = defaultdict(list)
        if not sub.empty:
            tc = cfg.get("tie_col")
            sub["_tie"] = sub[tc].to_numpy(float) if (tc and tc in sub.columns) else 0.0
            sub = sub.sort_values(["ti", sc_c, "_tie", "j"], ascending=[True, False, False, True], kind="mergesort")
            for r in sub.itertuples(index=False):
                ts = int(r.ti)
                if ts < t_lo or ts > t_hi: continue
                ds_s = str(r.date)
                if exclude_924 and (VAL_924_LO <= ds_s <= VAL_924_HI): continue
                fmap[ts].append({"m": int(r.j_sub), "j": int(r.j), "ticker": r.ticker, "code": r.code, "sw2": r.sw2, "sc": float(getattr(r, sc_c))})
        by_ts_fam[fam] = fmap

    ht, ao, ah, ac = sim_hub["ht"], sim_hub["adj_open"], sim_hub["adj_high"], sim_hub["ac_ff"]
    bo, so, sc_ok, r20, s5a = sim_hub["buyable_open"], sim_hub["sellable_open"], sim_hub["sellable_close"], sim_hub["r20"], sim_hub["s5a_strict"]

    def _try_pick(ts: int, t_ent: int, fam: str, min_sc: float | None = None, min_gap: float = -9.0, ignore_cd: bool = False):
        if fam == "S1" and (not ignore_cd) and (ts - last_s1_sig < 8): return None
        raw = by_ts_fam[fam].get(ts, [])
        if fam in ("S1", "S2", "S3"):
            raw = [c for c in raw if not bool(s5a[ts, c["m"]])]
        if min_sc is not None:
            raw = [c for c in raw if c["sc"] > min_sc]
        if fam == "S2":
            raw = [c for c in raw if (t_ent <= t_ex_cap and bool(bo[t_ent, c["m"]]))]
        for c in raw[:3]:
            m = c["m"]
            if t_ent > t_ex_cap or not bo[t_ent, m]: continue
            px_e = float(ao[t_ent, m]); prev_c = float(ac[ts, m])
            if not (np.isfinite(px_e) and px_e > 0 and np.isfinite(prev_c) and prev_c > 0): continue
            gap = px_e / prev_c - 1.0; r20_v = float(r20[ts, m]) if np.isfinite(r20[ts, m]) else 0.0
            if gap < min_gap or gap > 0.08 or (r20_v > 0 and gap > 0.05): continue
            return c, px_e, gap
        return None

    def _open(fam: str, pk, cb: float, t_ent: int, swaps_done: int = 0):
        c, px_e, _ = pk; H = int(strat_cfgs[fam]["H"])
        w_hi = min(t_ex_cap, t_ent + H); tp = w_hi
        if mode == "A" and t_ent + 1 <= w_hi:
            best_ah = -1.0
            for k in range(t_ent + 1, w_hi + 1):
                if ht[k, c["m"]] and sc_ok[k, c["m"]] and np.isfinite(ah[k, c["m"]]) and ah[k, c["m"]] > best_ah:
                    best_ah = float(ah[k, c["m"]]); tp = k
        return {"fam": fam, "m": c["m"], "ticker": c["ticker"], "code": c["code"], "sw2": c["sw2"], "sig_t": t_ent - 1,
                "ent_t": t_ent, "H": H, "px_in": px_e, "cb": cb, "sh": (cb / (1.0 + c_buy)) / px_e,
                "last_ac": px_e, "peak_h": 0.0, "pending": False, "sc": c["sc"], "t_peak": tp, "rsn": "", "swaps_done": swaps_done}

    cash = 1.0; pos = None; last_s1_sig = -999; trades = []; daily_rets = []
    for t in range(max(1, t_lo), t_ex_cap + 1):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        sold_today = False
        if pos is not None:
            m = pos["m"]
            if pos["fam"] == "S4" and t > pos["ent_t"] and not pos["pending"] and so[t, m] and t <= min(t_hi + 1, t_ex_cap - 1):
                for wf in ("S1", "S3", "S2"):
                    pk_y = _try_pick(t - 1, t, wf)
                    if pk_y is not None:
                        px_x = float(ao[t, m]); proc = pos["sh"] * px_x * (1.0 - c_sell)
                        trades.append({"strat": pos["fam"], "ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                                       "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]), "hold_days": int(t - pos["ent_t"]), "score": pos["sc"],
                                       "ret": proc / pos["cb"] - 1.0, "peak_held": pos["peak_h"], "exit_reason": f"YIELD_R2_TO_{wf}"})
                        if wf == "S1": last_s1_sig = t - 1
                        pos = _open(wf, pk_y, proc, t, 0); cash = 0.0; sold_today = True; break
            if (not sold_today) and s1_upgrade and pos["fam"] == "S1" and pos["swaps_done"] == 0 and (1 <= t - pos["ent_t"] <= 8) and not pos["pending"] and t <= min(t_hi + 1, t_ex_cap - 1):
                pk_s = _try_pick(t - 1, t, "S1", min_sc=pos["sc"], min_gap=-0.03, ignore_cd=True)
                if pk_s is not None and pk_s[0]["m"] != m and so[t, m]:
                    px_x = float(ao[t, m]); proc = pos["sh"] * px_x * (1.0 - c_sell)
                    trades.append({"strat": "S1", "ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                                   "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]), "hold_days": int(t - pos["ent_t"]), "score": pos["sc"],
                                   "ret": proc / pos["cb"] - 1.0, "peak_held": pos["peak_h"], "exit_reason": "SWAP_S1_1_8D"})
                    last_s1_sig = t - 1; pos = _open("S1", pk_s, proc, t, 1); cash = 0.0; sold_today = True
            if not sold_today:
                do_sell = pos["pending"] or (t - pos["ent_t"] >= pos["H"]) or (mode == "A" and t >= pos["t_peak"])
                if do_sell:
                    can_s = so[t, m] if (mode == "B" or pos["pending"]) else (sc_ok[t, m] or so[t, m])
                    if can_s or t == t_ex_cap:
                        if mode == "A" and t == pos["t_peak"] and not pos["pending"] and np.isfinite(ah[t, m]):
                            px_x = float(ah[t, m]); rsn = f"PEAK_IN_{pos['H']}D"
                        elif so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                            px_x = float(ao[t, m]); rsn = pos["rsn"] or f"TIME_EXIT_{pos['H']}D"
                        else:
                            px_x = float(ac[t, m]); rsn = "END_MARK"
                        proc = pos["sh"] * px_x * (1.0 - c_sell)
                        trades.append({"strat": pos["fam"], "ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                                       "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]), "hold_days": int(max(1, t - pos["ent_t"])), "score": pos["sc"],
                                       "ret": proc / pos["cb"] - 1.0, "peak_held": pos["peak_h"], "exit_reason": rsn})
                        cash = proc; pos = None; sold_today = True
                    else:
                        pos["pending"] = True

        if pos is None and not sold_today and t <= min(t_hi + 1, t_ex_cap - 1) and (t - 1 >= t_lo):
            for fam in ("S1", "S3", "S2", "S4"):
                pk = _try_pick(t - 1, t, fam)
                if pk is not None:
                    if fam == "S1": last_s1_sig = t - 1
                    pos = _open(fam, pk, cash, t, 0); cash = 0.0; break

        if pos is not None:
            m = pos["m"]
            cur_ac = float(ac[t, m]) if (ht[t, m] and np.isfinite(ac[t, m]) and ac[t, m] > 0) else pos["last_ac"]
            cur_ah = float(ah[t, m]) if (ht[t, m] and np.isfinite(ah[t, m]) and ah[t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac; pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
        else:
            end_eq = cash
        daily_rets.append(end_eq / max(prev_eq, 1e-12) - 1.0)

    if pos is not None:
        px_x = float(pos["last_ac"]); proc = pos["sh"] * px_x * (1.0 - c_sell)
        trades.append({"strat": pos["fam"], "ticker": pos["ticker"], "code": pos["code"], "sw2": pos["sw2"], "signal_date": str(dates[pos["sig_t"]]),
                       "entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t_ex_cap]), "hold_days": int(t_ex_cap - pos["ent_t"]), "score": pos["sc"],
                       "ret": proc / pos["cb"] - 1.0, "peak_held": pos["peak_h"], "exit_reason": "HOLDING_OPEN_EOD"})

    tdf = pd.DataFrame(trades); dr = np.asarray(daily_rets, np.float64)
    c3 = sim_hub["csi300_cc_ret"][max(1, t_lo) : t_ex_cap + 1]
    return tdf, br.compute_split_stats(tdf, dr, c3)


def eval_v2_d15_suite(
    cand_df: pd.DataFrame, sim_hub: dict[str, Any], score_col: str, thr: float, hold_days: int,
    tie_col: str | None = None, s1_cooldown: int = 0, s1_upgrade: bool = False,
    open_vault: bool = False, extra_filter: np.ndarray | None = None,
    prefilter_buyable_before_top3: bool = False,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    kw = dict(score_col=score_col, thr=thr, hold_days=hold_days, tie_col=tie_col, s1_cooldown=s1_cooldown,
              s1_upgrade=s1_upgrade, extra_filter=extra_filter, prefilter_buyable_before_top3=prefilter_buyable_before_top3)
    _, res["IS"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=IS_START, end_date=IS_END, max_exit_date=IS_END, **kw)
    for yr in ("2021", "2022", "2023"):
        _, res[f"IS_{yr}"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=f"{yr}-01-01", end_date=f"{yr}-12-31", max_exit_date=IS_END, **kw)
    _, res["VAL_RAW"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=VAL_START, end_date=VAL_END, max_exit_date=VAL_END, exclude_924=False, **kw)
    _, res["VAL_EX924"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=VAL_START, end_date=VAL_END, max_exit_date=VAL_END, exclude_924=True, **kw)
    res["IS_MODE_A"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="A", start_date=IS_START, end_date=IS_END, max_exit_date=IS_END, **kw)[1]
    res["VAL_EX924_MODE_A"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="A", start_date=VAL_START, end_date=VAL_END, max_exit_date=VAL_END, exclude_924=True, **kw)[1]
    if open_vault:
        end_v = str(sim_hub["dates"][-1])
        _, res["VAULT"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=VAULT_START, end_date=end_v, **kw)
        res["VAULT_MODE_A"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="A", start_date=VAULT_START, end_date=end_v, **kw)[1]
        t_full, res["FULL_30BPS"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="B", start_date=IS_START, end_date=end_v, **kw)
        res["FULL_50BPS"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=50.0, mode="B", start_date=IS_START, end_date=end_v, **kw)[1]
        res["FULL_120BPS"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=120.0, mode="B", start_date=IS_START, end_date=end_v, **kw)[1]
        res["FULL_MODE_A"] = simulate_v2_single_slot(cand_df, sim_hub, rt_bps=30.0, mode="A", start_date=IS_START, end_date=end_v, **kw)[1]
        res["trades_full"] = t_full
    return res


V2_INST_SPECS = [
    {"factor": "f_fund_cnt", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3合法共享", "desc": "公募持仓家数PIT(T+1可见)"},
    {"factor": "f_fund_log", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3合法共享", "desc": "公募持仓家数log1p"},
    {"factor": "f_fund_cnt_qoq", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3合法共享", "desc": "公募持仓家数环比增量"},
    {"factor": "f_fh_sweet_qoq", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3合法共享", "desc": "公募持仓2至80家甜区净增率"},
    {"factor": "f_pm_n_hold", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3合法共享", "desc": "Top50基金经理持有家数"},
    {"factor": "f_pm_max4q", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3合法共享", "desc": "近4季Top50基金经理最大持有数"},
    {"factor": "f_pm_prev4q_max", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3合法共享", "desc": "前4季历史最高Top50抱团数(老抱团)"},
    {"factor": "f_pm_newface_anti_old", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3合法共享", "desc": "新进重仓面孔且非老抱团反指"},
    {"factor": "f_fund_crowd_flag", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3合法反指", "desc": "老抱团拥挤标志(fund>=150或prev4q>=3)"},
    {"factor": "f_fund_sweet_x_lock", "dim": "D10_CoEv_2nd", "source_strategy": "现役V3.3×缩量二波", "desc": "公募新面孔甜区×低换手锁仓"},
    {"factor": "f_fh_qcore_cnt", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3核心重仓(Q1/Q3不续尾)", "desc": "公募核心持仓家数(Q1/Q3仅重仓)"},
    {"factor": "f_fh_qcore_sq", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3核心重仓(S2_ORIG原底)", "desc": "公募核心持仓2至80家甜区净增率"},
    {"factor": "f_pm_qcore_p4", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3核心重仓", "desc": "Top50基金经理前4季最大核心抱团"},
    {"factor": "f_pm_qcore_nf", "dim": "D4_Inst_Hold", "source_strategy": "现役V3.3核心重仓", "desc": "Top50基金经理核心新面孔反抱团"},
    {"factor": "f_fh_qcore_x_lock", "dim": "D10_CoEv_2nd", "source_strategy": "现役V3.3核心×缩量二波", "desc": "公募核心新面孔甜区×低换手锁仓"},
    {"factor": "score_v33_orig", "dim": "D0_Baseline", "source_strategy": "现役V3.3原分", "desc": "现役V3.3完整原版打分(含fund_cnt/pm)"},
]


def get_v2_factor_catalog(extra_specs: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
    cat = list(br.get_factor_catalog()) + list(V2_INST_SPECS)
    if extra_specs:
        cat += list(extra_specs)
    return cat


def compute_v2_is_atlas_and_slices(
    df_pool: pd.DataFrame,
    extra_specs: list[dict[str, str]],
    out_csv_path: Path,
    colinear_r: float = 0.65,
    require_macro_gate: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    return br.compute_is_factor_atlas_and_slices(
        df_pool=df_pool,
        extra_specs=list(V2_INST_SPECS) + list(extra_specs),
        out_csv_path=out_csv_path,
        colinear_r=colinear_r,
        require_macro_gate=require_macro_gate,
    )


def run_v2_anti_ablation_and_slices(
    cand_df: pd.DataFrame,
    sim_hub: dict[str, Any],
    pos_col: str,
    anti_col: str,
    comb_col: str,
    thr: float,
    hold_days: int,
    tie_col: str | None = None,
    s1_cooldown: int = 0,
    s1_upgrade: bool = False,
    open_vault: bool = False,
    extra_filter: np.ndarray | None = None,
    prefilter_buyable_before_top3: bool = False,
) -> dict[str, Any]:
    """Compare Positive-Only vs Positive + Anti-Indicator scorecard on intact V3.3 pool."""
    kw = dict(
        hold_days=hold_days,
        tie_col=tie_col,
        s1_cooldown=s1_cooldown,
        s1_upgrade=s1_upgrade,
        extra_filter=extra_filter,
        prefilter_buyable_before_top3=prefilter_buyable_before_top3,
    )
    res = {
        "pos_only": eval_v2_d15_suite(cand_df, sim_hub, pos_col, thr, open_vault=open_vault, **kw),
        "pos_plus_anti": eval_v2_d15_suite(cand_df, sim_hub, comb_col, thr, open_vault=open_vault, **kw),
    }
    m_sel = (
        (cand_df["date"] >= IS_START)
        & (cand_df["date"] <= IS_END)
        & (cand_df["macro_gate"] == 1)
        & (cand_df[comb_col] >= thr)
        & cand_df["fwd_buyable"]
        & np.isfinite(cand_df["fwd_ret"])
    )
    if extra_filter is not None:
        m_sel &= extra_filter
    s_df = cand_df[m_sel]
    slice_perf = {}
    if not s_df.empty:
        masks = {
            "10cm": s_df["d1_is_20cm"] < 0.5,
            "20cm": s_df["d1_is_20cm"] > 0.5,
            "small_mv_lt40": s_df["d1_real_fmv_yi"] < 40.0,
            "midlg_mv_ge40": s_df["d1_real_fmv_yi"] >= 40.0,
            "sec_early": (s_df["d5_sw2_dd120"] <= -0.15) | (s_df["d5_sw2_d20_rk"].fillna(0.5) < 0.65),
            "sec_crowd": (s_df["d5_sw2_dd120"] > -0.10) | (s_df["d5_sw2_d20_rk"].fillna(0.5) >= 0.75),
            "mkt_bull": s_df["d9_mkt_ew_r10"] > 0.02,
            "mkt_ice": s_df["d9_mkt_ew_r10"] < -0.02,
        }
        for k, mk in masks.items():
            ss = s_df.loc[mk, "fwd_ret"].to_numpy(np.float64)
            slice_perf[k] = {
                "n": int(len(ss)),
                "mean_ret_pct": round(float(np.mean(ss) * 100.0), 2) if len(ss) else None,
                "win_rate_pct": round(float(np.mean(ss > 0) * 100.0), 1) if len(ss) else None,
            }
    res["is_selected_slices"] = slice_perf
    return res


def verify_v2_20241231_truncation_parity(
    strat_code: str,
    score_fn: Callable[[pd.DataFrame], pd.DataFrame],
    score_col: str,
    thr: float,
    hold_days: int,
    full_df: pd.DataFrame,
    full_sim_hub: dict[str, Any],
    s1_cooldown: int = 0,
    s1_upgrade: bool = False,
    tie_col: str | None = None,
    extra_filter_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    prefilter_buyable_before_top3: bool = False,
) -> dict[str, Any]:
    """Rebuild from raw files truncated <= 2024-12-31 and assert 0.0 drift on features, scores & settled trades."""
    df_tr_raw, hub_tr = load_v2_track(strat_code, end_cutoff="2024-12-31")
    df_tr = score_fn(df_tr_raw)
    df_fl = score_fn(full_df[full_df["date"] <= "2024-12-31"].copy())
    m = pd.merge(
        df_tr[["date", "code", "score_v33_orig", score_col, "fwd_ret"]],
        df_fl[["date", "code", "score_v33_orig", score_col, "fwd_ret"]],
        on=["date", "code"],
        suffixes=("_tr", "_fl"),
    )
    sc_diff = float(np.nanmax(np.abs(m[f"{score_col}_tr"] - m[f"{score_col}_fl"]))) if not m.empty else 0.0
    v33_diff = float(np.nanmax(np.abs(m["score_v33_orig_tr"] - m["score_v33_orig_fl"]))) if not m.empty else 0.0
    ef_tr = extra_filter_fn(df_tr) if extra_filter_fn else None
    ef_fl = extra_filter_fn(df_fl) if extra_filter_fn else None
    tr_t, _ = simulate_v2_single_slot(
        df_tr, hub_tr, score_col, thr, hold_days, 30.0, "B", tie_col, True, s1_cooldown, s1_upgrade,
        IS_START, "2024-12-16", "2024-12-31", extra_filter=ef_tr, prefilter_buyable_before_top3=prefilter_buyable_before_top3,
    )
    tr_f, _ = simulate_v2_single_slot(
        df_fl, full_sim_hub, score_col, thr, hold_days, 30.0, "B", tie_col, True, s1_cooldown, s1_upgrade,
        IS_START, "2024-12-16", "2024-12-31", extra_filter=ef_fl, prefilter_buyable_before_top3=prefilter_buyable_before_top3,
    )
    ret_diff = 0.0
    if not tr_t.empty and len(tr_t) == len(tr_f):
        ret_diff = float(np.max(np.abs(tr_t["ret"].to_numpy() - tr_f["ret"].to_numpy())))
    elif len(tr_t) != len(tr_f):
        ret_diff = 999.0
    return {
        "cutoff": "2024-12-31",
        "matched_rows": int(len(m)),
        "tr_rows": int(len(df_tr)),
        "fl_rows": int(len(df_fl)),
        "max_v33_diff": round(v33_diff, 8),
        "max_score_diff": round(sc_diff, 8),
        "n_trades_tr": int(len(tr_t)),
        "n_trades_fl": int(len(tr_f)),
        "max_trade_ret_diff": round(ret_diff, 8),
        "passed": bool(len(m) == len(df_tr) == len(df_fl) and v33_diff < 1e-6 and sc_diff < 1e-6 and ret_diff < 1e-6),
    }


if __name__ == "__main__":
    cut = sys.argv[1] if len(sys.argv) > 1 else "2026-12-02"
    uc = (sys.argv[2] == "1") if len(sys.argv) > 2 else True
    pools, sh = build_and_cache_v2_assets(end_cutoff=cut, use_cache=uc)
    print("V2 CATALOG COUNT:", len(get_v2_factor_catalog()), "SIZES:", {k: len(v) for k, v in pools.items()}, "PEAK RSS MB:", br.rss_mb())

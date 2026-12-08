#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 2: Build strict PIT ZSXQ theme & stock feature stores + 2026-02-28 zero-drift truncation test."""
from __future__ import annotations

import argparse
import bisect
import ctypes
import gc
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zsxq_common as zc  # noqa: E402
import l41_theme_taxonomy as lt  # noqa: E402
import w0_3_theme_dictionary as td  # noqa: E402
import w0_3_scanners as sc_mod  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _rolling_prior_stats(
    arr: np.ndarray,
    avail: np.ndarray,
    win: int = 60,
    min_periods: int = 10,
    min_sd: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling [t-win .. t-1] Z-score and surge ratio."""
    T, K = arr.shape
    ok = avail[:, None] & np.isfinite(arr)
    x = np.where(ok, arr, 0.0)
    cs_k = np.cumsum(ok.astype(np.int32), axis=0)
    cs_x = np.cumsum(x, axis=0)
    cs_x2 = np.cumsum(x * x, axis=0)
    z_out = np.zeros((T, K), dtype=np.float32)
    sg_out = np.ones((T, K), dtype=np.float32)
    for t in range(1, T):
        if not avail[t]:
            continue
        hi, lo = t - 1, t - win - 1
        cnt = cs_k[hi] - (cs_k[lo] if lo >= 0 else 0)
        en = cnt >= min_periods
        if np.any(en):
            cf = np.maximum(cnt[en], 1).astype(np.float64)
            mu = (cs_x[hi, en] - (cs_x[lo, en] if lo >= 0 else 0.0)) / cf
            var = np.maximum((cs_x2[hi, en] - (cs_x2[lo, en] if lo >= 0 else 0.0)) / cf - mu * mu, 0.0)
            sd = np.maximum(np.sqrt(var), min_sd)
            z_out[t, en] = ((x[t, en] - mu) / sd).astype(np.float32)
            sg_out[t, en] = (x[t, en] / np.maximum(mu, 0.15)).astype(np.float32)
    return z_out, sg_out


def _rolling_sum_causal(arr: np.ndarray, avail: np.ndarray, win: int) -> np.ndarray:
    """Strictly causal rolling sum over [t-win+1 .. t] using available days."""
    T, K = arr.shape
    x = np.where(avail[:, None], arr, 0.0)
    cs = np.cumsum(x, axis=0)
    out = np.zeros((T, K), dtype=np.float32)
    for t in range(T):
        if not avail[t]:
            continue
        lo = t - win
        out[t] = (cs[t] - (cs[lo] if lo >= 0 else 0.0)).astype(np.float32)
    return out


def _indep_waves_10d(pulse: np.ndarray, min_gap: int = 2) -> np.ndarray:
    """Count distinct catalyst wave peaks in trailing 10 trading days separated by >= min_gap days."""
    T, K = pulse.shape
    out = np.zeros((T, K), dtype=np.int16)
    for t in range(T):
        lo = max(0, t - 9)
        for k in range(K):
            cnt, last = 0, -999
            for tt in range(lo, t + 1):
                if pulse[tt, k] and (tt - last >= min_gap):
                    cnt += 1
                    last = tt
            out[t, k] = cnt
    return out


def _build_pit_membership(
    cal: list[str],
    codes: list[str],
    sw2_list: list[str],
    cutoff: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly PIT stock_sw2 (T, N) int16 and sub_mask (T, N) uint64."""
    T, N = len(cal), len(codes)
    c2j = {c: j for j, c in enumerate(codes)}
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sub_to_idx = {tid: i for i, tid in enumerate(sub_ids)}

    sw = pd.read_parquet(zc.SW_PIT_PQ)
    sw_cut = sw[sw["start_date"].astype(str).str[:10] <= cutoff].copy()
    sw21 = sw_cut[sw_cut["is_sw2021"]]
    sw14 = sw_cut[~sw_cut["is_sw2021"]]
    xwalk: dict[str, str] = {}
    if not sw21.empty and not sw14.empty:
        s21t = sw21.sort_values(["code", "start_date"]).drop_duplicates("code", keep="first")[["code", "sw2"]]
        s14t = sw14.sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
        m = s14t.merge(s21t, on="code", how="inner")
        if not m.empty:
            cw = m.groupby(["industry_code", "sw2"]).size().reset_index(name="cnt").sort_values(
                ["industry_code", "cnt", "sw2"], ascending=[True, False, True], kind="mergesort"
            ).drop_duplicates("industry_code", keep="first")
            xwalk = dict(zip(cw["industry_code"].astype(str), cw["sw2"].astype(str)))

    sw_cut["sw2_res"] = sw_cut["sw2"].fillna(sw_cut["industry_code"].map(xwalk))
    sw_cut = sw_cut[sw_cut["sw2_res"].notna()].sort_values(["code", "start_date", "sw2_res"], kind="mergesort")

    stock_sw2 = np.full((T, N), -1, dtype=np.int16)
    sub_mask = np.zeros((T, N), dtype=np.uint64)
    tmp_sw: dict[int, list[tuple[int, int]]] = defaultdict(list)
    sw3_events: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for r in sw_cut.itertuples(index=False):
        j = c2j.get(str(r.code).zfill(6))
        if j is None:
            continue
        sd_s = str(r.start_date)[:10]
        si = sw2_to_idx.get(str(r.sw2_res))
        if si is not None:
            tmp_sw[j].append((bisect.bisect_left(cal, sd_s), si))
        if pd.notna(r.sw3) and str(r.sw3) in lt.SW3_TO_SUB:
            sw3_events[j].append((sd_s, str(r.sw3)))

    for j, lst in tmp_sw.items():
        lst.sort(key=lambda x: x[0])
        for k_i, (ti_s, si) in enumerate(lst):
            ti_e = lst[k_i + 1][0] if k_i + 1 < len(lst) else T
            s, e = max(0, ti_s), min(T, ti_e)
            if e > s:
                stock_sw2[s:e, j] = si

    for j, evs in sw3_events.items():
        evs.sort(key=lambda x: x[0])
        for k_i, (sd_s, sw3_nm) in enumerate(evs):
            ti_s = bisect.bisect_left(cal, sd_s)
            ti_e = bisect.bisect_left(cal, evs[k_i + 1][0]) if k_i + 1 < len(evs) else T
            mv = 0
            for tid in lt.SW3_TO_SUB.get(sw3_nm, []):
                mv |= (1 << sub_to_idx[tid])
            s, e = max(0, ti_s), min(T, ti_e)
            if mv and e > s:
                sub_mask[s:e, j] |= np.uint64(mv)

    mainop_rx = {sub_to_idx[tid]: re.compile("|".join(td._w(t) for t in terms)) for tid, terms in lt.MAINOP_STRICT_TERMS.items()}
    cb = pd.read_parquet(zc.CB_PIT_PQ, columns=["record_type", "pit_avail_date", "report_date", "code", "item_name", "revenue_pct"])
    cb = cb[cb["pit_avail_date"].astype(str).str[:10] <= cutoff].copy()
    cb["c6"] = cb["code"].astype(str).str.zfill(6)
    cb = cb[cb["c6"].isin(c2j)]

    cb_mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].sort_values(["c6", "pit_avail_date", "report_date"], kind="mergesort")
    item_cache = {}
    for s_it in set(cb_mp["item_name"].astype(str)):
        mv = 0
        for si, rx in mainop_rx.items():
            if rx.search(s_it):
                mv |= (1 << si)
        item_cache[s_it] = mv
    cur_c6, cur_key, evs_m = None, None, []
    any_ok, ok_mv, h2_cnt, h2_mv, cur_ti = False, 0, 0, 0, T

    def _flush(c6_v: str | None, evs: list[tuple[int, int]]) -> None:
        if not c6_v or not evs:
            return
        j = c2j[c6_v]
        for k_i, (ti_p, mv_v) in enumerate(evs):
            ti_e = evs[k_i + 1][0] if k_i + 1 < len(evs) else T
            s, e = max(0, ti_p), min(T, ti_e)
            if mv_v and e > s:
                sub_mask[s:e, j] |= np.uint64(mv_v)

    for c6_v, pav_v, rdt_v, rev_p, it_s in zip(
        cb_mp["c6"], cb_mp["pit_avail_date"].astype(str).str[:10],
        cb_mp["report_date"].astype(str), cb_mp["revenue_pct"], cb_mp["item_name"].astype(str)
    ):
        key = (c6_v, pav_v, rdt_v)
        if key != cur_key:
            if cur_key is not None and cur_ti < T:
                evs_m.append((cur_ti, ok_mv if any_ok else h2_mv))
            if c6_v != cur_c6:
                _flush(cur_c6, evs_m)
                cur_c6, evs_m = c6_v, []
            cur_key = key
            cur_ti = bisect.bisect_left(cal, pav_v)
            any_ok, ok_mv, h2_cnt, h2_mv = False, 0, 0, 0
        mv_v = item_cache[it_s]
        if pd.isna(rev_p) or float(rev_p) >= 0.12:
            any_ok = True
            ok_mv |= mv_v
        if h2_cnt < 2:
            h2_mv |= mv_v
            h2_cnt += 1
    if cur_key is not None and cur_ti < T:
        evs_m.append((cur_ti, ok_mv if any_ok else h2_mv))
    _flush(cur_c6, evs_m)

    for r in cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].itertuples(index=False):
        j = c2j[r.c6]
        ti_s = bisect.bisect_left(cal, str(r.pit_avail_date)[:10])
        if ti_s >= T:
            continue
        s, e = max(0, ti_s), min(T, ti_s + 500)
        mv = 0
        for part in re.split(r"[+、,，()（）]", str(r.item_name or "")):
            for tid in lt.KPL_TO_SUB.get(part.strip(), []):
                mv |= (1 << sub_to_idx[tid])
        if mv and e > s:
            sub_mask[s:e, j] |= np.uint64(mv)

    kpl_p = zc.DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
    if kpl_p.exists():
        with open(kpl_p, encoding="utf-8") as fk:
            for ln in fk:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                dt_s = str(d.get("date", ""))[:10]
                if dt_s < "2024-06-01" or dt_s > cutoff:
                    continue
                ti_k = bisect.bisect_left(cal, dt_s)
                if ti_k >= T:
                    continue
                s, e = max(0, ti_k), min(T, ti_k + 180)
                if e <= s:
                    continue
                for p in d.get("plates", []):
                    tids = lt.KPL_TO_SUB.get(str(p.get("plate", "")).strip(), [])
                    for st in p.get("stocks", []):
                        j = c2j.get(str(st[0]).zfill(6))
                        if j is None:
                            continue
                        sub_s = set(tids)
                        if len(st) > 2 and st[2]:
                            sub_s.update(lt.KPL_TO_SUB.get(str(st[2]).strip(), []))
                        mv = 0
                        for tid in sub_s:
                            mv |= (1 << sub_to_idx[tid])
                        if mv:
                            sub_mask[s:e, j] |= np.uint64(mv)
    return stock_sw2, sub_mask


def build_feature_stores(cutoff: str, out_theme: Path, out_stock: Path | None) -> dict:
    t0 = time.time()
    cal_all = zc.load_trading_calendar(cutoff)
    cal = [d for d in cal_all if "2025-02-13" <= d <= cutoff]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}

    # Active listed A-share universe strictly <= cutoff
    t1_codes = pq.read_table(
        zc.TABLE1_PQ, columns=["code6"], filters=[("date", ">=", "2025-02-13"), ("date", "<=", cutoff)]
    ).column("code6").unique().to_pylist()
    codes = sorted(str(c).zfill(6) for c in t1_codes)
    N = len(codes)
    c2j = {c: j for j, c in enumerate(codes)}

    # Load Table 2 strictly <= cutoff (ZERO fwd_* columns!)
    t2_cols = [
        "trade_date", "theme_layer", "theme_id", "theme_name",
        "amt_surge_20d", "F_amt_share_2d_chg", "F_up_dn_spread_ratio",
        "F_rel_spread_ratio_2d", "ex_5d_prior", "ex_10d_prior",
        "F_spiral_break_alert", "score_track2_money",
    ]
    assert not any(c.startswith("fwd_") for c in t2_cols), "FORBIDDEN fwd_*!"
    t2_df = pd.read_parquet(
        zc.TABLE2_PQ, columns=t2_cols,
        filters=[("trade_date", ">=", "2025-02-13"), ("trade_date", "<=", cutoff)],
    )
    sw2_list = sorted(t2_df[t2_df["theme_layer"] == "SW2"]["theme_name"].astype(str).unique().tolist())
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sub_names = [x[1] for x in td.SUB_THEME_DEFS]
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}
    sub_to_idx = {tid: i for i, tid in enumerate(sub_ids)}
    K_sw2, K_sub = len(sw2_list), len(sub_ids)

    stock_sw2, sub_mask = _build_pit_membership(cal, codes, sw2_list, cutoff)

    # Load cleaned ZSXQ posts strictly <= cutoff
    df_z = pd.read_parquet(zc.WORK_DIR / "_cleaned_zsxq_pit.parquet")
    df_z = df_z[(df_z["date"] <= cutoff) & (df_z["eod_trade_date"] <= cutoff) & (~df_z["is_empty_or_ad"]) & (~df_z["is_recap"])].reset_index(drop=True)

    # C Aho-Corasick matcher for keyword mapping (SW2 + SUB_THEME)
    lib, ac_obj, pat_meta = sc_mod.build_ac_matcher(True, cutoff, set(), sw2_list, include_stock_names=False)
    out_buf = (ctypes.c_int32 * 512)()
    gold_sub_i = sub_to_idx["SUB_GOLD_PRECIOUS"]
    gold_sw2_i = sw2_to_idx["贵金属"]

    def _alloc_theme_mats(K: int) -> dict[str, np.ndarray]:
        keys = (
            "eod_tk_raw", "eod_tk_indep", "eod_kw_raw", "eod_kw_indep",
            "eod_raw", "eod_indep", "eod_ph", "eod_min", "eod_brk",
            "eod_oc", "eod_fl", "eod_ocr",
            "pre_tk_indep", "pre_kw_indep", "pre_raw", "pre_indep",
            "pre_ph", "pre_oc", "pre_min", "pre_brk", "pre_ocr",
        )
        return {k: np.zeros((T, K), dtype=np.float32) for k in keys}

    m_sw2 = _alloc_theme_mats(K_sw2)
    m_sub = _alloc_theme_mats(K_sub)

    st_keys = (
        "eod_raw", "eod_indep", "eod_foc_indep", "eod_ph", "eod_min", "eod_brk",
        "eod_oc", "eod_ocr", "eod_risk",
        "pre_indep", "pre_ph", "pre_oc", "pre_min", "pre_brk", "pre_ocr", "pre_risk", "pre_only_risk",
    )
    m_st = {k: np.zeros((T, N), dtype=np.float32) for k in st_keys}
    eod_post_indep_day = np.zeros(T, dtype=np.float32)
    pre_post_indep_day = np.zeros(T, dtype=np.float32)
    seen_pre_sw2: set[tuple[int, int, int]] = set()
    seen_pre_sub: set[tuple[int, int, int]] = set()
    seen_pre_st: set[tuple[int, int, int]] = set()
    # Keep track of preopen-only cluster heads on a day even if intraday duplicate happened earlier
    seen_eod_sw2: set[tuple[int, int, int]] = set()
    seen_eod_sub: set[tuple[int, int, int]] = set()
    seen_eod_st: set[tuple[int, int, int]] = set()

    # Stream through cleaned ZSXQ posts (100% causal)
    for r in df_z.itertuples(index=False):
        ti_e = d2i.get(str(r.eod_trade_date))
        if ti_e is None:
            continue
        ti_p = d2i.get(str(r.preopen_trade_date)) if r.preopen_trade_date else None
        is_hd = bool(r.is_cluster_head)
        cid = int(r.dedup_cluster_id)
        is_ph, is_oc = bool(r.is_price_hike), bool(r.is_order_cat)
        is_mn, is_br = bool(r.is_minutes), bool(r.is_broker_report)
        is_fl, is_ocr = bool(r.is_flash), bool(r.is_ocr_dense)
        is_rk = bool(r.is_stock_risk)

        # 1) Keyword theme scan (stripped_text)
        txt = str(r.stripped_text or "")
        b = txt.encode("utf-8", errors="ignore")
        n_hits = lib.ac_scan_unique(ac_obj, b, len(b), out_buf, 512)
        kw_subs: set[int] = set()
        kw_sw2s: set[int] = set()
        for k_i in range(n_hits):
            s_ids, w_ids, _ = pat_meta[out_buf[k_i]]
            if s_ids:
                kw_subs.update(s_ids)
            if w_ids:
                kw_sw2s.update(w_ids)
        if "黄金" in txt and sc_mod.RE_GOLD.search(txt):
            kw_subs.add(gold_sub_i)
            kw_sw2s.add(gold_sw2_i)

        # 2) Precise PIT ticker -> stock & theme resolution
        tk_sw2s: set[int] = set()
        tk_subs: set[int] = set()
        tks_s = str(r.pit_listed_tickers or "")
        j_list = [c2j[c] for c in tks_s.split(",") if c in c2j] if tks_s else []
        is_foc = 0 < len(j_list) <= 10
        for j in j_list:
            w_i = int(stock_sw2[ti_e, j])
            if w_i >= 0:
                tk_sw2s.add(w_i)
            sm = int(sub_mask[ti_e, j])
            if sm:
                while sm:
                    lsb = sm & -sm
                    tk_subs.add(lsb.bit_length() - 1)
                    sm ^= lsb

        # 3) Accumulate theme matrices (separate tk, kw, and union)
        def _upd_theme(m: dict[str, np.ndarray], tk_s: set[int], kw_s: set[int]) -> None:
            for k in tk_s:
                m["eod_tk_raw"][ti_e, k] += 1.0
                if is_hd:
                    m["eod_tk_indep"][ti_e, k] += 1.0
            for k in kw_s:
                m["eod_kw_raw"][ti_e, k] += 1.0
                if is_hd:
                    m["eod_kw_indep"][ti_e, k] += 1.0
            for k in (tk_s | kw_s):
                m["eod_raw"][ti_e, k] += 1.0
                if is_hd:
                    m["eod_indep"][ti_e, k] += 1.0
                    if is_ph: m["eod_ph"][ti_e, k] += 1.0
                    if is_mn: m["eod_min"][ti_e, k] += 1.0
                    if is_br: m["eod_brk"][ti_e, k] += 1.0
                    if is_oc: m["eod_oc"][ti_e, k] += 1.0
                    if is_fl: m["eod_fl"][ti_e, k] += 1.0
                    if is_ocr: m["eod_ocr"][ti_e, k] += 1.0
            if ti_p is not None:
                if is_hd:
                    for k in tk_s: m["pre_tk_indep"][ti_p, k] += 1.0
                    for k in kw_s: m["pre_kw_indep"][ti_p, k] += 1.0
                for k in (tk_s | kw_s):
                    m["pre_raw"][ti_p, k] += 1.0
                    if is_hd:
                        m["pre_indep"][ti_p, k] += 1.0
                        if is_ph: m["pre_ph"][ti_p, k] += 1.0
                        if is_oc: m["pre_oc"][ti_p, k] += 1.0
                        if is_mn: m["pre_min"][ti_p, k] += 1.0
                        if is_br: m["pre_brk"][ti_p, k] += 1.0
                        if is_ocr: m["pre_ocr"][ti_p, k] += 1.0

        _upd_theme(m_sw2, tk_sw2s, kw_sw2s)
        _upd_theme(m_sub, tk_subs, kw_subs)

        # 4) Accumulate stock matrices
        if is_hd:
            eod_post_indep_day[ti_e] += 1.0
            if ti_p is not None:
                pre_post_indep_day[ti_p] += 1.0
        for j in j_list:
            m_st["eod_raw"][ti_e, j] += 1.0
            if is_hd:
                m_st["eod_indep"][ti_e, j] += 1.0
                if is_foc: m_st["eod_foc_indep"][ti_e, j] += 1.0
                if is_ph: m_st["eod_ph"][ti_e, j] += 1.0
                if is_mn: m_st["eod_min"][ti_e, j] += 1.0
                if is_br: m_st["eod_brk"][ti_e, j] += 1.0
                if is_oc: m_st["eod_oc"][ti_e, j] += 1.0
                if is_ocr: m_st["eod_ocr"][ti_e, j] += 1.0
            if ti_p is not None and is_hd:
                m_st["pre_indep"][ti_p, j] += 1.0
                if is_ph: m_st["pre_ph"][ti_p, j] += 1.0
                if is_oc: m_st["pre_oc"][ti_p, j] += 1.0
                if is_mn: m_st["pre_min"][ti_p, j] += 1.0
                if is_br: m_st["pre_brk"][ti_p, j] += 1.0
                if is_ocr: m_st["pre_ocr"][ti_p, j] += 1.0
        if is_rk and r.risk_tickers:
            for c_rk in str(r.risk_tickers).split(","):
                jr = c2j.get(c_rk)
                if jr is not None and (ti_e, cid, jr) not in seen_eod_st:
                    seen_eod_st.add((ti_e, cid, jr))
                    m_st["eod_risk"][ti_e, jr] += 1.0
                    if ti_p is not None:
                        m_st["pre_risk"][ti_p, jr] += 1.0
                        if str(r.clean_session_bucket) in ("PRE_OPEN", "NON_TRADE_DAY"):
                            m_st["pre_only_risk"][ti_p, jr] += 1.0

    lib.ac_free(ac_obj)
    del df_z, stock_sw2, sub_mask, seen_eod_st, seen_pre_sw2, seen_pre_sub, seen_pre_st, seen_eod_sw2, seen_eod_sub
    gc.collect()
    t1_max_dt = str(pq.read_table(zc.TABLE1_PQ, columns=["date"], filters=[("date", ">=", "2026-11-01")]).column("date").to_pandas().max())[:10]
    eod_avail = np.array([d <= t1_max_dt for d in cal], dtype=bool)
    pre_avail = np.ones(T, dtype=bool)
    df_sw2 = _finalize_theme_layer("SW2", sw2_list, sw2_list, m_sw2, cal, eod_avail, pre_avail, t2_df)
    df_sub = _finalize_theme_layer("SUB_THEME", sub_ids, sub_names, m_sub, cal, eod_avail, pre_avail, t2_df)
    df_theme = pd.concat([df_sw2, df_sub], ignore_index=True).sort_values(
        ["trade_date", "theme_layer", "theme_id"]
    ).reset_index(drop=True)
    out_theme.parent.mkdir(parents=True, exist_ok=True)
    tmp_t = out_theme.with_suffix(".parquet.tmp")
    df_theme.to_parquet(tmp_t, index=False, compression="zstd")
    import os
    os.replace(tmp_t, out_theme)

    stock_rows = 0
    if out_stock is not None:
        df_st = _finalize_stock_table(m_st, eod_post_indep_day, pre_post_indep_day, cal, codes, eod_avail, pre_avail, cutoff)
        df_st = df_st.sort_values(["trade_date", "code6"]).reset_index(drop=True)
        out_stock.parent.mkdir(parents=True, exist_ok=True)
        tmp_s = out_stock.with_suffix(".parquet.tmp")
        df_st.to_parquet(tmp_s, index=False, compression="zstd")
        os.replace(tmp_s, out_stock)
        stock_rows = len(df_st)
        del df_st
    gc.collect()
    return {
        "cutoff": cutoff,
        "trading_days": T,
        "cal_max": cal[-1],
        "theme_rows": int(len(df_theme)),
        "stock_rows": int(stock_rows),
        "quadrant_dist": df_theme[df_theme["eod_avail_flag"] == 1]["zsxq_quadrant"].value_counts().to_dict(),
        "elapsed_sec": round(time.time() - t0, 2),
    }



def _first_surge_mask(vals: np.ndarray, z60: np.ndarray, sg60: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """Detect fresh breakout after >= 10d quiet baseline and 0 surges in prior 3d."""
    T, K = vals.shape
    pulse = avail[:, None] & ((z60 >= 1.5) | ((vals >= 2.0) & (sg60 >= 2.0)))
    out = np.zeros((T, K), dtype=np.int8)
    for t in range(10, T):
        if not avail[t]:
            continue
        p3 = np.any(pulse[t - 3:t], axis=0)
        mx10 = np.max(z60[t - 10:t], axis=0)
        hit = pulse[t] & (~p3) & (mx10 < 1.2)
        out[t, hit] = 1
    return out


def _finalize_theme_layer(
    layer: str,
    ids: list[str],
    names: list[str],
    m: dict[str, np.ndarray],
    cal: list[str],
    eod_avail: np.ndarray,
    pre_avail: np.ndarray,
    t2_df: pd.DataFrame,
) -> pd.DataFrame:
    T, K = len(cal), len(ids)
    z_all, sg_all = _rolling_prior_stats(m["eod_indep"], eod_avail, 60, 10, 0.3)
    z_tk, _ = _rolling_prior_stats(m["eod_tk_indep"], eod_avail, 60, 10, 0.25)
    z_kw, _ = _rolling_prior_stats(m["eod_kw_indep"], eod_avail, 60, 10, 0.25)
    z_ph, sg_ph = _rolling_prior_stats(m["eod_ph"], eod_avail, 60, 10, 0.25)
    ph_first = _first_surge_mask(m["eod_ph"], z_ph, sg_ph, eod_avail)
    z_min, sg_min = _rolling_prior_stats(m["eod_min"], eod_avail, 60, 10, 0.25)
    z_brk, sg_brk = _rolling_prior_stats(m["eod_brk"], eod_avail, 60, 10, 0.25)
    z_oc, _ = _rolling_prior_stats(m["eod_oc"], eod_avail, 60, 10, 0.25)
    z_fl, _ = _rolling_prior_stats(m["eod_fl"], eod_avail, 60, 10, 0.25)
    z_ocr, _ = _rolling_prior_stats(m["eod_ocr"], eod_avail, 60, 10, 0.25)

    pz_all, psg_all = _rolling_prior_stats(m["pre_indep"], pre_avail, 60, 10, 0.25)
    pz_ph, _ = _rolling_prior_stats(m["pre_ph"], pre_avail, 60, 10, 0.20)
    pz_oc, _ = _rolling_prior_stats(m["pre_oc"], pre_avail, 60, 10, 0.20)
    pz_min, _ = _rolling_prior_stats(m["pre_min"], pre_avail, 60, 10, 0.20)
    pz_brk, _ = _rolling_prior_stats(m["pre_brk"], pre_avail, 60, 10, 0.20)

    cat_pulse = eod_avail[:, None] & ((z_all >= 1.0) | (z_ph >= 1.2) | (z_oc >= 1.2) | (z_min >= 1.2))
    waves10 = _indep_waves_10d(cat_pulse, min_gap=2)
    eod_rep = np.where(m["eod_indep"] > 0, m["eod_raw"] / np.maximum(m["eod_indep"], 1.0), 1.0)
    pre_rep = np.where(m["pre_indep"] > 0, m["pre_raw"] / np.maximum(m["pre_indep"], 1.0), 1.0)
    eod_tot = np.maximum(m["eod_indep"].sum(axis=1, keepdims=True), 1.0)
    pre_tot = np.maximum(m["pre_indep"].sum(axis=1, keepdims=True), 1.0)

    t_idx = np.repeat(np.arange(T, dtype=np.int32), K)
    k_idx = np.tile(np.arange(K, dtype=np.int32), T)
    cal_arr = np.array(cal, dtype=object)
    df = pd.DataFrame({
        "trade_date": cal_arr[t_idx],
        "theme_layer": layer,
        "theme_id": np.array(ids, dtype=object)[k_idx],
        "theme_name": np.array(names, dtype=object)[k_idx],
        "eod_avail_flag": np.repeat(eod_avail.astype(np.int8), K),
        "preopen_avail_flag": np.repeat(pre_avail.astype(np.int8), K),
        "eod_tk_raw_cnt": m["eod_tk_raw"].ravel().astype(np.int32),
        "eod_tk_indep_cnt": m["eod_tk_indep"].ravel().astype(np.int32),
        "eod_kw_raw_cnt": m["eod_kw_raw"].ravel().astype(np.int32),
        "eod_kw_indep_cnt": m["eod_kw_indep"].ravel().astype(np.int32),
        "eod_raw_cnt": m["eod_raw"].ravel().astype(np.int32),
        "eod_indep_cnt": m["eod_indep"].ravel().astype(np.int32),
        "eod_repeat_ratio": np.round(eod_rep.ravel(), 3).astype(np.float32),
        "eod_all_z60": np.round(z_all.ravel(), 4).astype(np.float32),
        "eod_all_surge60": np.round(sg_all.ravel(), 3).astype(np.float32),
        "eod_tk_z60": np.round(z_tk.ravel(), 4).astype(np.float32),
        "eod_kw_z60": np.round(z_kw.ravel(), 4).astype(np.float32),
        "eod_price_hike_cnt": m["eod_ph"].ravel().astype(np.int32),
        "eod_price_hike_z60": np.round(z_ph.ravel(), 4).astype(np.float32),
        "eod_price_hike_surge60": np.round(sg_ph.ravel(), 3).astype(np.float32),
        "eod_price_hike_first_surge": ph_first.ravel(),
        "eod_minutes_cnt": m["eod_min"].ravel().astype(np.int32),
        "eod_minutes_z60": np.round(z_min.ravel(), 4).astype(np.float32),
        "eod_minutes_surge60": np.round(sg_min.ravel(), 3).astype(np.float32),
        "eod_broker_cnt": m["eod_brk"].ravel().astype(np.int32),
        "eod_broker_z60": np.round(z_brk.ravel(), 4).astype(np.float32),
        "eod_broker_surge60": np.round(sg_brk.ravel(), 3).astype(np.float32),
        "eod_info_lead_gap": np.round((z_min - z_brk).ravel(), 4).astype(np.float32),
        "eod_order_cat_cnt": m["eod_oc"].ravel().astype(np.int32),
        "eod_order_cat_z60": np.round(z_oc.ravel(), 4).astype(np.float32),
        "eod_indep_waves_10d": waves10.ravel(),
        "eod_flash_cnt": m["eod_fl"].ravel().astype(np.int32),
        "eod_flash_z60": np.round(z_fl.ravel(), 4).astype(np.float32),
        "eod_ocr_table_cnt": m["eod_ocr"].ravel().astype(np.int32),
        "eod_ocr_z60": np.round(z_ocr.ravel(), 4).astype(np.float32),
        "eod_sov_pct": np.round((m["eod_indep"] / eod_tot * 100.0).ravel(), 3).astype(np.float32),
        "preopen_tk_indep_cnt": m["pre_tk_indep"].ravel().astype(np.int32),
        "preopen_kw_indep_cnt": m["pre_kw_indep"].ravel().astype(np.int32),
        "preopen_raw_cnt": m["pre_raw"].ravel().astype(np.int32),
        "preopen_indep_cnt": m["pre_indep"].ravel().astype(np.int32),
        "preopen_repeat_ratio": np.round(pre_rep.ravel(), 3).astype(np.float32),
        "preopen_z60": np.round(pz_all.ravel(), 4).astype(np.float32),
        "preopen_surge60": np.round(psg_all.ravel(), 3).astype(np.float32),
        "preopen_price_hike_cnt": m["pre_ph"].ravel().astype(np.int32),
        "preopen_price_hike_z60": np.round(pz_ph.ravel(), 4).astype(np.float32),
        "preopen_order_cat_cnt": m["pre_oc"].ravel().astype(np.int32),
        "preopen_order_cat_z60": np.round(pz_oc.ravel(), 4).astype(np.float32),
        "preopen_minutes_cnt": m["pre_min"].ravel().astype(np.int32),
        "preopen_broker_cnt": m["pre_brk"].ravel().astype(np.int32),
        "preopen_minutes_z60": np.round(pz_min.ravel(), 4).astype(np.float32),
        "preopen_broker_z60": np.round(pz_brk.ravel(), 4).astype(np.float32),
        "preopen_info_lead_gap": np.round((pz_min - pz_brk).ravel(), 4).astype(np.float32),
        "preopen_ocr_cnt": m["pre_ocr"].ravel().astype(np.int32),
        "preopen_sov_pct": np.round((m["pre_indep"] / pre_tot * 100.0).ravel(), 3).astype(np.float32),
    })
    t2_sub = t2_df[t2_df["theme_layer"] == layer].drop(columns=["theme_name"]).rename(columns={
        "score_track2_money": "t2_score_money",
        "F_amt_share_2d_chg": "t2_amt_share_2d_chg",
        "F_rel_spread_ratio_2d": "t2_rel_spread_2d",
        "F_spiral_break_alert": "t2_spiral_break_alert",
    })
    df = df.merge(t2_sub, on=["trade_date", "theme_layer", "theme_id"], how="left")
    avail_m = df["eod_avail_flag"].to_numpy() == 1
    has_t2 = df["t2_score_money"].notna().to_numpy() & avail_m
    z_hot = (
        (df["eod_all_z60"] >= 1.0) | (df["eod_price_hike_z60"] >= 1.2)
        | (df["eod_order_cat_z60"] >= 1.2) | (df["eod_minutes_z60"] >= 1.2)
    ).to_numpy()
    f_strong = (
        (df["t2_score_money"].fillna(0.0) >= 46.0)
        & ((df["t2_amt_share_2d_chg"].fillna(0.0) > 0.0) | (df["t2_rel_spread_2d"].fillna(0.0) >= 0.20))
    ).to_numpy()
    ext = ((df["ex_5d_prior"].fillna(0.0) >= 0.05) | (df["ex_10d_prior"].fillna(0.0) >= 0.10)).to_numpy()
    bleed = ((df["F_up_dn_spread_ratio"].fillna(0.0) <= -0.10) & (df["amt_surge_20d"].fillna(0.0) >= 1.05)).to_numpy()
    f_break = ((df["t2_spiral_break_alert"].fillna(0) == 1) | (ext & bleed))

    q = np.full(len(df), "Z_Q0_Neutral", dtype=object)
    q = np.where(has_t2 & z_hot & (~f_strong) & (df["t2_rel_spread_2d"].fillna(0.0) <= 0.08), "Z_Q3_FakeNoise", q)
    q = np.where(has_t2 & (~z_hot) & f_strong, "Z_Q2_StealthMoney", q)
    q = np.where(has_t2 & z_hot & f_strong, "Z_Q1_Resonance", q)
    q = np.where(has_t2 & z_hot & f_break, "Z_Q4_SpiralBreak", q)
    df["zsxq_quadrant"] = q
    for ql in ("Z_Q1_Resonance", "Z_Q2_StealthMoney", "Z_Q3_FakeNoise", "Z_Q4_SpiralBreak"):
        df[ql] = (q == ql).astype(np.int8)
    df = df.drop(columns=["amt_surge_20d", "F_up_dn_spread_ratio", "ex_5d_prior", "ex_10d_prior"])
    return df


def _finalize_stock_table(
    m_st: dict[str, np.ndarray],
    eod_post_day: np.ndarray,
    pre_post_day: np.ndarray,
    cal: list[str],
    codes: list[str],
    eod_avail: np.ndarray,
    pre_avail: np.ndarray,
    cutoff: str,
) -> pd.DataFrame:
    T, N = len(cal), len(codes)
    c2j = {c: j for j, c in enumerate(codes)}
    # Exact PIT active listing mask from stock_flow_chip_pit (plus 2026-12-03 active stocks carried to 2026-12-04)
    t1_pairs = pq.read_table(
        zc.TABLE1_PQ, columns=["date", "code6"],
        filters=[("date", ">=", "2025-02-13"), ("date", "<=", cutoff)],
    ).to_pandas()
    d2i = {d: i for i, d in enumerate(cal)}
    listed_mask = np.zeros((T, N), dtype=bool)
    ti_p = t1_pairs["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    jj_p = t1_pairs["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    ok_p = (ti_p >= 0) & (jj_p >= 0)
    listed_mask[ti_p[ok_p], jj_p[ok_p]] = True
    for _di in range(1, T):
        if not listed_mask[_di].any():
            listed_mask[_di] = listed_mask[_di - 1]
    del t1_pairs, ti_p, jj_p, ok_p

    z_all, sg_all = _rolling_prior_stats(m_st["eod_indep"], eod_avail, 60, 10, 0.15)
    z_ph, sg_ph = _rolling_prior_stats(m_st["eod_ph"], eod_avail, 60, 10, 0.10)
    ph_first = _first_surge_mask(m_st["eod_ph"], z_ph, sg_ph, eod_avail)
    z_min, _ = _rolling_prior_stats(m_st["eod_min"], eod_avail, 60, 10, 0.10)
    z_brk, _ = _rolling_prior_stats(m_st["eod_brk"], eod_avail, 60, 10, 0.10)
    z_oc, _ = _rolling_prior_stats(m_st["eod_oc"], eod_avail, 60, 10, 0.10)
    z_ocr, _ = _rolling_prior_stats(m_st["eod_ocr"], eod_avail, 60, 10, 0.10)
    pz_all, _ = _rolling_prior_stats(m_st["pre_indep"], pre_avail, 60, 10, 0.10)

    cat_pulse = eod_avail[:, None] & ((z_all >= 1.5) | (m_st["eod_ph"] >= 1.0) | (m_st["eod_oc"] >= 1.0))
    waves10 = np.zeros((T, N), dtype=np.int16)
    active_cols = np.flatnonzero(np.any(cat_pulse, axis=0))
    for k in active_cols:
        col_p = cat_pulse[:, k]
        for t in range(T):
            lo = max(0, t - 9)
            cnt, last = 0, -999
            for tt in range(lo, t + 1):
                if col_p[tt] and (tt - last >= 2):
                    cnt += 1
                    last = tt
            waves10[t, k] = cnt

    rk_5d = _rolling_sum_causal(m_st["eod_risk"], eod_avail, 5).astype(np.int16)
    rk_4d_prior = np.zeros((T, N), dtype=np.int16)
    cs_rk = np.cumsum(np.where(eod_avail[:, None], m_st["eod_risk"], 0.0), axis=0)
    for t in range(1, T):
        lo = t - 5
        rk_4d_prior[t] = (cs_rk[t - 1] - (cs_rk[lo] if lo >= 0 else 0.0)).astype(np.int16)
    pre_rk_5d = rk_4d_prior + m_st["pre_only_risk"].astype(np.int16)

    eod_rep = np.where(m_st["eod_indep"] > 0, m_st["eod_raw"] / np.maximum(m_st["eod_indep"], 1.0), 1.0)
    eod_sov = (m_st["eod_indep"] / np.maximum(eod_post_day[:, None], 1.0)) * 100.0
    pre_sov = (m_st["pre_indep"] / np.maximum(pre_post_day[:, None], 1.0)) * 100.0

    ti_m, jj_m = np.nonzero(listed_mask)
    cal_arr = np.array(cal, dtype=object)
    code_arr = np.array(codes, dtype=object)
    df_st = pd.DataFrame({
        "trade_date": cal_arr[ti_m],
        "code6": code_arr[jj_m],
        "eod_avail_flag": eod_avail[ti_m].astype(np.int8),
        "preopen_avail_flag": pre_avail[ti_m].astype(np.int8),
        "eod_raw_cnt": m_st["eod_raw"][ti_m, jj_m].astype(np.int16),
        "eod_indep_cnt": m_st["eod_indep"][ti_m, jj_m].astype(np.int16),
        "eod_focused_indep_cnt": m_st["eod_foc_indep"][ti_m, jj_m].astype(np.int16),
        "eod_repeat_ratio": np.round(eod_rep[ti_m, jj_m], 3).astype(np.float32),
        "eod_all_z60": np.round(z_all[ti_m, jj_m], 4).astype(np.float32),
        "eod_all_surge60": np.round(sg_all[ti_m, jj_m], 3).astype(np.float32),
        "eod_price_hike_cnt": m_st["eod_ph"][ti_m, jj_m].astype(np.int16),
        "eod_price_hike_z60": np.round(z_ph[ti_m, jj_m], 4).astype(np.float32),
        "eod_price_hike_first_surge": ph_first[ti_m, jj_m],
        "eod_minutes_cnt": m_st["eod_min"][ti_m, jj_m].astype(np.int16),
        "eod_minutes_z60": np.round(z_min[ti_m, jj_m], 4).astype(np.float32),
        "eod_broker_cnt": m_st["eod_brk"][ti_m, jj_m].astype(np.int16),
        "eod_broker_z60": np.round(z_brk[ti_m, jj_m], 4).astype(np.float32),
        "eod_info_lead_gap": np.round((z_min - z_brk)[ti_m, jj_m], 4).astype(np.float32),
        "eod_order_cat_cnt": m_st["eod_oc"][ti_m, jj_m].astype(np.int16),
        "eod_order_cat_z60": np.round(z_oc[ti_m, jj_m], 4).astype(np.float32),
        "eod_indep_waves_10d": waves10[ti_m, jj_m],
        "eod_ocr_table_cnt": m_st["eod_ocr"][ti_m, jj_m].astype(np.int16),
        "eod_ocr_z60": np.round(z_ocr[ti_m, jj_m], 4).astype(np.float32),
        "eod_sov_pct": np.round(eod_sov[ti_m, jj_m], 3).astype(np.float32),
        "preopen_indep_cnt": m_st["pre_indep"][ti_m, jj_m].astype(np.int16),
        "preopen_z60": np.round(pz_all[ti_m, jj_m], 4).astype(np.float32),
        "preopen_price_hike_cnt": m_st["pre_ph"][ti_m, jj_m].astype(np.int16),
        "preopen_order_cat_cnt": m_st["pre_oc"][ti_m, jj_m].astype(np.int16),
        "preopen_minutes_cnt": m_st["pre_min"][ti_m, jj_m].astype(np.int16),
        "preopen_broker_cnt": m_st["pre_brk"][ti_m, jj_m].astype(np.int16),
        "preopen_ocr_cnt": m_st["pre_ocr"][ti_m, jj_m].astype(np.int16),
        "preopen_sov_pct": np.round(pre_sov[ti_m, jj_m], 3).astype(np.float32),
        "eod_risk_alert_cnt": m_st["eod_risk"][ti_m, jj_m].astype(np.int16),
        "preopen_risk_alert_cnt": m_st["pre_risk"][ti_m, jj_m].astype(np.int16),
        "risk_alert_5d_cnt": rk_5d[ti_m, jj_m],
        "preopen_risk_alert_5d_cnt": pre_rk_5d[ti_m, jj_m],
    })
    return df_st


def _diff_panels(full_p: Path, trunc_p: Path, key_cols: list[str], cutoff: str) -> dict:
    a = pd.read_parquet(full_p)
    a = a[a["trade_date"] <= cutoff].sort_values(key_cols).reset_index(drop=True)
    b = pd.read_parquet(trunc_p)
    b = b[b["trade_date"] <= cutoff].sort_values(key_cols).reset_index(drop=True)
    assert len(a) == len(b), f"Row mismatch <= {cutoff}: {len(a)} vs {len(b)}"
    assert list(a.columns) == list(b.columns), "Column mismatch"
    max_abs = 0.0
    worst_col = ""
    nan_mm = 0
    str_mm = 0
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]):
            va = a[col].to_numpy(dtype=np.float64)
            vb = b[col].to_numpy(dtype=np.float64)
            na, nb = np.isnan(va), np.isnan(vb)
            nan_mm += int(np.sum(na != nb))
            both = (~na) & (~nb)
            if np.any(both):
                d = float(np.max(np.abs(va[both] - vb[both])))
                if d > max_abs:
                    max_abs, worst_col = d, col
        else:
            sm = int(np.sum(a[col].fillna("").astype(str).to_numpy() != b[col].fillna("").astype(str).to_numpy()))
            str_mm += sm
    return {
        "rows_checked": int(len(a)),
        "last_date_checked": str(a["trade_date"].max()),
        "max_abs_diff": max_abs,
        "worst_col": worst_col,
        "nan_mismatch": nan_mm,
        "str_mismatch": str_mm,
        "pass": (max_abs == 0.0 and nan_mm == 0 and str_mm == 0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--verify-trunc", default="2026-02-28")
    args = ap.parse_args()

    eff_cutoff = args.cutoff or zc.load_trading_calendar("")[-1]
    meta = build_feature_stores(eff_cutoff, zc.OUT_THEME_PQ, zc.OUT_STOCK_PQ)
    print("[FULL]", json.dumps(meta, ensure_ascii=False), flush=True)
    if args.verify_trunc:
        tr_t = zc.WORK_DIR / f"_trunc_{args.verify_trunc}_theme.parquet"
        tr_s = zc.WORK_DIR / f"_trunc_{args.verify_trunc}_stock.parquet"
        meta_tr = build_feature_stores(args.verify_trunc, tr_t, tr_s)
        d_theme = _diff_panels(zc.OUT_THEME_PQ, tr_t, ["trade_date", "theme_layer", "theme_id"], args.verify_trunc)
        d_stock = _diff_panels(zc.OUT_STOCK_PQ, tr_s, ["trade_date", "code6"], args.verify_trunc)
        tr_t.unlink(missing_ok=True)
        tr_s.unlink(missing_ok=True)
        out = {"full": meta, "trunc": meta_tr, "diff_theme": d_theme, "diff_stock": d_stock}
        (zc.WORK_DIR / "step2_trunc_proof.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
        print("[TRUNC PROOF]", json.dumps({"diff_theme": d_theme, "diff_stock": d_stock}, ensure_ascii=False), flush=True)
        assert d_theme["pass"] and d_stock["pass"], "Zero-leakage truncation check FAILED!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

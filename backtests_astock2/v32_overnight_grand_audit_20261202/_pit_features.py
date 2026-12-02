#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
PIT (Point-In-Time) daily market & stock-level short-term feature builder for Module 3 (9 ideas).
100% causal <= cutoff_str, SQLite strictly ?mode=ro, zero accounting, peak RSS < 1800 MB.
"""
from __future__ import annotations

import gc
import json
import os
import re
import resource
import sqlite3
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RESC_DIR = SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"
if str(RESC_DIR) not in sys.path:
    sys.path.insert(0, str(RESC_DIR))
import run_s4_s5_rescue as r0  # noqa: E402


RE_REDUCE_PLAN = re.compile(r"减持.*计划|拟减持|减持预披露|预披露.*减持")
RE_REDUCE_DONE = re.compile(r"完毕|完成|届满|终止|结果|进展|情况|过半|不再减持|不减持")
RE_REDUCE_ANY = re.compile(r"减持")
RE_REG_INQ = re.compile(r"立案|调查|监管函|工作函|问询函|警示函|处罚|责令改正|纪律处分")
RE_CLARIFY = re.compile(r"澄清|不存在|未涉及|未开展|严重异常波动|异动核查|股价异动")
RE_UNLOCK = re.compile(r"限售股.*上市|解除限售|解禁")
RE_UNLOCK_INCENTIVE = re.compile(r"股权激励|股票期权|限制性股票激励|员工持股")


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _load_top10_lockup_for_env(dates: np.ndarray, codes: np.ndarray, cutoff_str: str) -> np.ndarray:
    """Build PIT top-10 freeholder lockup ratio (T, M) strictly using ann_date <= date <= cutoff_str."""
    T, M = len(dates), len(codes)
    lock_mat = np.full((T, M), np.nan, dtype=np.float32)
    c6_to_ms: dict[str, list[int]] = {}
    for m_i, c6 in enumerate(codes):
        c6_to_ms.setdefault(str(c6).zfill(6), []).append(m_i)

    s_hi = cutoff_str
    sources = [
        SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json",
        SIM / "backtests_astock2/rd022_20cm_strategy_suite_20261124/part2_native_strategies/pit_top10_20cm_summary.json",
    ]
    merged_pts: dict[str, list[tuple[str, str, float]]] = {}
    for jp in sources:
        if not jp.exists():
            continue
        hd = json.loads(jp.read_text(encoding="utf-8"))
        for c6, recs in hd.items():
            c6s = str(c6).zfill(6)
            if c6s not in c6_to_ms or not isinstance(recs, list):
                continue
            for x in recs:
                if isinstance(x, (list, tuple)) and len(x) >= 3:
                    ad, ed, lv = str(x[0])[:10], str(x[1])[:10], x[2]
                    if lv is not None and "2000-01-01" <= ad <= s_hi:
                        fv = float(lv)
                        if np.isfinite(fv):
                            merged_pts.setdefault(c6s, []).append((ad, ed, float(np.clip(fv, 0.0, 95.0))))
        del hd

    # Stream-light load of pit_top10_freeholders_cache.json only for missing or recent updates
    free_p = SIM / "backtests_astock/sandbox_lab/pit_top10_freeholders_cache.json"
    if free_p.exists():
        fd = json.loads(free_p.read_text(encoding="utf-8"))
        for c6, recs in fd.items():
            c6s = str(c6).zfill(6)
            if c6s not in c6_to_ms or not isinstance(recs, list):
                continue
            by_ann: dict[tuple[str, str], float] = {}
            for r in recs:
                ad = str(r.get("NOTICE_DATE", ""))[:10]
                ed = str(r.get("END_DATE", ""))[:10]
                val = r.get("FREE_HOLDNUM_RATIO")
                if "2000-01-01" <= ad <= s_hi and val is not None:
                    by_ann[(ad, ed)] = by_ann.get((ad, ed), 0.0) + float(val)
            for (ad, ed), tot in by_ann.items():
                merged_pts.setdefault(c6s, []).append((ad, ed, float(np.clip(tot, 0.0, 95.0))))
        del fd

    for c6s, pts in merged_pts.items():
        pts.sort(key=lambda z: (z[0], z[1]))
        best_ed, cur_v = "", np.nan
        ms = c6_to_ms[c6s]
        for k_i, (ad, ed, lv) in enumerate(pts):
            if ed >= best_ed:
                best_ed, cur_v = ed, lv
            if not np.isfinite(cur_v):
                continue
            s_i = int(np.searchsorted(dates, ad, side="left"))
            if s_i < T:
                e_i = int(np.searchsorted(dates, pts[k_i + 1][0], side="left")) if k_i + 1 < len(pts) else T
                for m_i in ms:
                    lock_mat[s_i:min(e_i, T), m_i] = cur_v
    gc.collect()
    return lock_mat


def _load_90d_notices_pit(dates: np.ndarray, codes: np.ndarray, cutoff_str: str) -> dict[str, np.ndarray]:
    """
    Build (T, M) boolean matrices for 4 toxic notice categories over trailing 90 calendar days
    strictly <= ts (available at ts EOD before ts+1 open, <= cutoff_str).
    Combines pit_reg_tox_notices_5y_complete + cninfo_notices_5y_pit.db (?mode=ro) + notices.db (?mode=ro).
    """
    T, M = len(dates), len(codes)
    d_nums = pd.to_datetime(dates).to_numpy("datetime64[D]").astype(np.int64)
    c6_to_ms: dict[str, list[int]] = {}
    for m_i, c6 in enumerate(codes):
        c6_to_ms.setdefault(str(c6).zfill(6), []).append(m_i)
    code_set = set(c6_to_ms.keys())

    frames = []
    tox_p = SIM / "data/pit_reg_tox_notices_5y_complete.parquet"
    if tox_p.exists():
        tx = pd.read_parquet(tox_p, columns=["sec_code", "pub_datetime_cst", "title"])
        tx["c6"] = tx["sec_code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
        tx = tx[tx["c6"].isin(code_set)].copy()
        tx["ndate"] = tx["pub_datetime_cst"].astype(str).str.slice(0, 10)
        tx["tm"] = tx["pub_datetime_cst"].astype(str).str.slice(11, 19)
        tx = tx[tx["ndate"] <= cutoff_str]
        ti = np.searchsorted(dates, tx["ndate"].to_numpy("<U10"), side="left")
        on_day = (ti < T) & (dates[np.minimum(ti, T - 1)] == tx["ndate"].to_numpy("<U10"))
        ai = np.where(on_day & (tx["tm"].to_numpy(str) >= "15:00:00"), ti + 1, ti)
        tx["ai"] = ai
        tx["src_u"] = True
        frames.append(tx[["c6", "ai", "title", "src_u"]])
        del tx

    cn_p = SIM / "data/cninfo_notices_5y_pit.db"
    if cn_p.exists():
        con = sqlite3.connect(f"file:{cn_p}?mode=ro", uri=True)
        rows = con.execute(
            "SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst <= ? "
            "AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%调查%' OR title LIKE '%问询%' "
            "OR title LIKE '%监管%' OR title LIKE '%警示%' OR title LIKE '%处罚%' OR title LIKE '%责令%' "
            "OR title LIKE '%澄清%' OR title LIKE '%异动%' OR title LIKE '%不存在%' OR title LIKE '%未涉及%' "
            "OR title LIKE '%解禁%' OR title LIKE '%限售股%')",
            (f"{cutoff_str} 15:00:00",),
        ).fetchall()
        con.close()
        if rows:
            df_c = pd.DataFrame(rows, columns=["sec_code", "pub_datetime_cst", "title"])
            df_c["c6"] = df_c["sec_code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
            df_c = df_c[df_c["c6"].isin(code_set)].copy()
            df_c["ndate"] = df_c["pub_datetime_cst"].astype(str).str.slice(0, 10)
            df_c["tm"] = df_c["pub_datetime_cst"].astype(str).str.slice(11, 19)
            ti = np.searchsorted(dates, df_c["ndate"].to_numpy("<U10"), side="left")
            on_day = (ti < T) & (dates[np.minimum(ti, T - 1)] == df_c["ndate"].to_numpy("<U10"))
            ai = np.where(on_day & (df_c["tm"].to_numpy(str) >= "15:00:00"), ti + 1, ti)
            df_c["ai"] = ai
            df_c["src_u"] = False
            frames.append(df_c[["c6", "ai", "title", "src_u"]])
            del df_c

    ndb_p = SIM / "backtest/2026-08-24-daban/notices.db"
    if ndb_p.exists() and cutoff_str >= "2025-01-01":
        con = sqlite3.connect(f"file:{ndb_p}?mode=ro", uri=True)
        rows = con.execute(
            "SELECT code, ndate, title FROM notice WHERE ndate <= ? "
            "AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%调查%' OR title LIKE '%问询%' "
            "OR title LIKE '%监管%' OR title LIKE '%警示%' OR title LIKE '%处罚%' OR title LIKE '%责令%' "
            "OR title LIKE '%澄清%' OR title LIKE '%异动%' OR title LIKE '%不存在%' OR title LIKE '%未涉及%' "
            "OR title LIKE '%解禁%' OR title LIKE '%限售股%')",
            (cutoff_str,),
        ).fetchall()
        con.close()
        if rows:
            df_n = pd.DataFrame(rows, columns=["c6", "ndate", "title"])
            df_n["c6"] = df_n["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
            df_n = df_n[df_n["c6"].isin(code_set)].copy()
            df_n["ai"] = np.searchsorted(dates, df_n["ndate"].to_numpy("<U10"), side="left")
            df_n["src_u"] = False
            frames.append(df_n[["c6", "ai", "title", "src_u"]])
            del df_n

    cats = ("tox_reduce_plan", "tox_reduce_any", "tox_reg_inq", "tox_clarify", "tox_unlock_big", "tox_unlock_all", "tox_any4", "tox_uniform_src")
    out = {k: np.zeros((T, M), dtype=bool) for k in cats}
    if not frames:
        return out
    all_n = pd.concat(frames, ignore_index=True)
    all_n = all_n[(all_n["ai"] >= 0) & (all_n["ai"] < T)].sort_values("src_u", ascending=False)
    all_n = all_n.drop_duplicates(["c6", "ai", "title"]).reset_index(drop=True)
    del frames

    ttls = all_n["title"].astype(str)
    m_red_plan = ttls.str.contains(RE_REDUCE_PLAN, regex=True) & (~ttls.str.contains(RE_REDUCE_DONE, regex=True))
    m_red_any = ttls.str.contains(RE_REDUCE_ANY, regex=True) & (~ttls.str.contains(RE_REDUCE_DONE, regex=True))
    m_reg = ttls.str.contains(RE_REG_INQ, regex=True)
    m_clr = ttls.str.contains(RE_CLARIFY, regex=True)
    m_unl_all = ttls.str.contains(RE_UNLOCK, regex=True)
    m_unl_big = m_unl_all & (~ttls.str.contains(RE_UNLOCK_INCENTIVE, regex=True))
    m_any = m_red_plan | m_reg | m_clr | m_unl_big
    m_uni = all_n["src_u"].to_numpy(bool) & m_any.to_numpy(bool)

    cat_masks = {
        "tox_reduce_plan": m_red_plan.to_numpy(bool),
        "tox_reduce_any": m_red_any.to_numpy(bool),
        "tox_reg_inq": m_reg.to_numpy(bool),
        "tox_clarify": m_clr.to_numpy(bool),
        "tox_unlock_big": m_unl_big.to_numpy(bool),
        "tox_unlock_all": m_unl_all.to_numpy(bool),
        "tox_any4": m_any.to_numpy(bool),
        "tox_uniform_src": m_uni,
    }

    c6_arr = all_n["c6"].to_numpy(str)
    ai_arr = all_n["ai"].to_numpy(np.int32)
    for cat_nm, mask_c in cat_masks.items():
        idxs = np.flatnonzero(mask_c)
        mat = out[cat_nm]
        for r_i in idxs:
            ai0 = int(ai_arr[r_i])
            d_cut = d_nums[ai0] + 90
            hi = int(np.searchsorted(d_nums, d_cut, side="right"))
            for m_i in c6_to_ms[c6_arr[r_i]]:
                mat[ai0:hi, m_i] = True
    del all_n
    gc.collect()
    return out


def _compute_features_core(nf_dir: Path, dates: np.ndarray, tickers: np.ndarray, codes: np.ndarray, cutoff_str: str) -> dict:
    """Compute all Module 3 features cleanly from mmap slices + PIT JSON/DBs."""
    T, M = len(dates), len(tickers)
    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, str(dates[0]), side="left"))
    warm = min(i0, 75)
    g_start = i0 - warm
    g_end = i0 + T
    tickers_all = np.load(nf_dir / "tickers.npy").astype(str)
    codes_all = np.load(nf_dir / "codes.npy").astype(str)
    bt_all = np.load(nf_dir / "board_type.npy").astype(np.int8)
    N_all = len(tickers_all)
    non_bj_all = ~(
        (bt_all == 2) | (bt_all == 3) | np.char.endswith(tickers_all, ".BJ")
        | np.char.startswith(codes_all, "8") | np.char.startswith(codes_all, "4")
        | np.char.startswith(codes_all, "920")
    )
    is_20cm_all = np.array([str(t).startswith(("300", "301", "688", "689")) for t in tickers_all], dtype=bool)
    lim_all = np.full(N_all, 0.10, dtype=np.float32)
    lim_all[(bt_all == 1) | (bt_all == 2)] = 0.20
    lim_all[bt_all == 3] = 0.30

    with open(r0.SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw2_names = list(sw_vocab["sw2"])
    K2, unk2 = len(sw2_names), int(sw_vocab["unk2"])

    _mm = lambda nm: np.load(nf_dir / f"{nm}.npy", mmap_mode="r")
    ht_mm = _mm("has_trade")
    trad_mm = _mm("tradable_T")
    st_mm = _mm("is_st")
    zt_mm = _mm("zt_flag")
    has_dt_file = (nf_dir / "dt_flag.npy").exists()
    dt_mm = _mm("dt_flag") if has_dt_file else None
    ao_mm = _mm("adj_open")
    ah_mm = _mm("adj_high")
    al_mm = _mm("adj_low")
    ac_mm = _mm("adj_close")
    pac_mm = _mm("prev_adj_close")
    r1_mm = _mm("r1")
    r5_mm = _mm("r5")
    r20_mm = _mm("r20")
    amtr_mm = _mm("amt_ratio20")
    amt_mm = _mm("amount_yuan")
    a20_mm = _mm("amt20_yi")
    ma10_mm = _mm("ma10")
    pos120_mm = _mm("pos120")
    sw2_mm = _mm("sw2")
    dl_mm = _mm("days_listed")
    cr_mm = _mm("close_raw")
    fmv_mm = _mm("float_mv_yi")

    zt_cnt = np.zeros(T, dtype=np.int32)
    dt_cnt = np.zeros(T, dtype=np.int32)
    zt20_cnt = np.zeros(T, dtype=np.int32)
    hit_zt_cnt = np.zeros(T, dtype=np.int32)
    broken_zt_cnt = np.zeros(T, dtype=np.int32)
    zb_rate = np.zeros(T, dtype=np.float32)
    max_streak = np.zeros(T, dtype=np.int32)
    promo_rate = np.full(T, np.nan, dtype=np.float32)
    fb_promo = np.full(T, np.nan, dtype=np.float32)
    zt_next_open_prem = np.full(T, np.nan, dtype=np.float32)
    zt_next_close_prem = np.full(T, np.nan, dtype=np.float32)
    fb_avg_open_ts = np.full(T, np.nan, dtype=np.float32)
    fb_avg_open_next = np.full(T, np.nan, dtype=np.float32)
    up_ratio = np.zeros(T, dtype=np.float32)
    mkt_amt_tot = np.zeros(T + warm, dtype=np.float64)
    ew_r1 = np.zeros(T + warm, dtype=np.float64)

    sec_zt_cnt = np.zeros((T, K2), dtype=np.int16)
    sec_yizi_cnt = np.zeros((T, K2), dtype=np.int16)
    sec_leader_break_raw = np.zeros((T, K2), dtype=bool)
    sec_leader_break_1st = np.zeros((T, K2), dtype=bool)
    sec_leader_j = np.full((T, K2), -1, dtype=np.int32)

    t2j_all = {str(tk): j for j, tk in enumerate(tickers_all)}
    need_j = np.array([t2j_all[str(tk)] for tk in tickers], dtype=np.int32)

    dt_60d_cnt = np.zeros((T, M), dtype=np.int16)
    dt_60d_consec = np.zeros((T, M), dtype=np.int16)
    worst_r5_60d = np.zeros((T, M), dtype=np.float32)
    pos120_max_60d = np.zeros((T, M), dtype=np.float32)

    ht_env_w = np.asarray(ht_mm[g_start:g_end, need_j], dtype=bool)
    st_env_w = np.asarray(st_mm[g_start:g_end, need_j], dtype=bool)
    if dt_mm is not None:
        dt_env_w = np.asarray(dt_mm[g_start:g_end, need_j], dtype=bool) & (~st_env_w)
    else:
        r1_env_w = np.asarray(r1_mm[g_start:g_end, need_j], dtype=np.float32)
        lim_need = lim_all[need_j][None, :]
        dt_env_w = ht_env_w & (~st_env_w) & (r1_env_w <= (-lim_need + 0.0025))
        del r1_env_w, lim_need
    del ht_env_w, st_env_w
    r5_env_w = np.asarray(r5_mm[g_start:g_end, need_j], dtype=np.float32)
    p120_env_w = np.asarray(pos120_mm[g_start:g_end, need_j], dtype=np.float32)
    c_dt = np.zeros((len(dt_env_w), M), dtype=np.int16)
    for k in range(len(dt_env_w)):
        c_dt[k] = dt_env_w[k].astype(np.int16) if k == 0 else np.where(dt_env_w[k], c_dt[k - 1] + 1, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in range(T):
            w_hi = warm + t + 1
            w_lo = max(0, w_hi - 60)
            dt_60d_cnt[t] = dt_env_w[w_lo:w_hi].sum(axis=0, dtype=np.int16)
            dt_60d_consec[t] = c_dt[w_lo:w_hi].max(axis=0)
            w_r5 = r5_env_w[w_lo:w_hi]
            has_f5 = np.isfinite(w_r5).any(axis=0)
            worst_r5_60d[t] = np.where(has_f5, np.nanmin(np.where(has_f5[None, :], w_r5, 0.0), axis=0), 0.0)
            w_p = p120_env_w[w_lo:w_hi]
            has_fp = np.isfinite(w_p).any(axis=0)
            pos120_max_60d[t] = np.where(has_fp, np.nanmax(np.where(has_fp[None, :], w_p, 0.5), axis=0), 0.5)
    del dt_env_w, r5_env_w, p120_env_w, c_dt

    env_sw2 = np.asarray(sw2_mm[i0:g_end, need_j], dtype=np.int32)
    env_r1 = np.asarray(r1_mm[i0:g_end, need_j], dtype=np.float32)
    env_amt_y = np.asarray(amt_mm[i0:g_end, need_j], dtype=np.float32)
    amt_w = np.asarray(amt_mm[g_start:g_end, need_j], dtype=np.float32)
    ht_w = np.asarray(ht_mm[g_start:g_end, need_j], dtype=bool)
    amt_w_clean = np.where(ht_w & (amt_w > 0), amt_w, np.nan)
    env_amt20_prev = pd.DataFrame(amt_w_clean).shift(1).rolling(20, min_periods=10).mean().to_numpy(np.float32)[warm:]
    env_fmv = np.asarray(fmv_mm[i0:g_end, need_j], dtype=np.float32)
    del amt_w, ht_w, amt_w_clean

    lock_mat = _load_top10_lockup_for_env(dates, codes, cutoff_str)
    eff_lock = np.where(np.isfinite(lock_mat), lock_mat, np.float32(38.0))
    env_true_fmv = env_fmv * (np.float32(1.0) - eff_lock / np.float32(100.0))
    env_true_fmv_cov = np.isfinite(lock_mat)
    del lock_mat, eff_lock

    streak_vec = np.zeros(N_all, dtype=np.int32)
    prev_zt = np.zeros(N_all, dtype=bool)
    prev_fb_ny = np.zeros(N_all, dtype=bool)
    prev_r20_ok = np.zeros(N_all, dtype=np.float32)
    prev_sw2 = np.full(N_all, -1, dtype=np.int32)
    prev_elig_sec = np.zeros(N_all, dtype=bool)

    for g_idx in range(g_start, g_end):
        ht_v = np.asarray(ht_mm[g_idx], dtype=bool)
        trad_v = np.asarray(trad_mm[g_idx], dtype=bool)
        st_v = np.asarray(st_mm[g_idx], dtype=bool)
        zt_raw = np.asarray(zt_mm[g_idx], dtype=bool)
        r1_v = np.asarray(r1_mm[g_idx], dtype=np.float32)
        if dt_mm is not None:
            dt_raw = np.asarray(dt_mm[g_idx], dtype=bool)
        else:
            lim_eff = np.where(st_v, np.float32(0.05), lim_all)
            dt_raw = ht_v & (r1_v <= (-lim_eff + 0.0025))
        ao_v = np.asarray(ao_mm[g_idx], dtype=np.float32)
        ah_v = np.asarray(ah_mm[g_idx], dtype=np.float32)
        al_v = np.asarray(al_mm[g_idx], dtype=np.float32)
        ac_v = np.asarray(ac_mm[g_idx], dtype=np.float32)
        pac_v = np.asarray(pac_mm[g_idx], dtype=np.float32)
        r20_v = np.asarray(r20_mm[g_idx], dtype=np.float32)
        amt_v = np.asarray(amt_mm[g_idx], dtype=np.float32)
        a20_v = np.asarray(a20_mm[g_idx], dtype=np.float32)
        amtr_v = np.asarray(amtr_mm[g_idx], dtype=np.float32)
        ma10_v = np.asarray(ma10_mm[g_idx], dtype=np.float32)
        sw2_v = np.asarray(sw2_mm[g_idx], dtype=np.int32)
        dl_v = np.asarray(dl_mm[g_idx], dtype=np.float32)
        cr_v = np.asarray(cr_mm[g_idx], dtype=np.float32)

        u_v = ht_v & trad_v & (~st_v) & non_bj_all
        zt_v = u_v & zt_raw
        dt_v = u_v & dt_raw
        yizi_v = zt_v & (np.abs(ah_v - al_v) <= np.maximum(ah_v * 1e-4, 1e-4))
        with np.errstate(divide="ignore", invalid="ignore"):
            hi_ret = np.where(pac_v > 0, ah_v / pac_v - 1.0, -1.0)
        hit_v = u_v & (hi_ret >= (lim_all - 0.0025))
        brk_v = hit_v & (~zt_v)

        streak_vec = np.where(zt_v, streak_vec + 1, 0)
        fb_ny_v = zt_v & (streak_vec == 1) & (~yizi_v)

        w_i = g_idx - g_start
        ok_a = ht_v & non_bj_all
        if ok_a.any():
            mkt_amt_tot[w_i] = float(np.nansum(amt_v[ok_a]))
            r1_ok = r1_v[ok_a]
            if np.isfinite(r1_ok).any():
                ew_r1[w_i] = float(np.nanmean(np.clip(r1_ok, -0.35, 0.35)))

        t = g_idx - i0
        if t >= 0:
            zt_c = int(zt_v.sum())
            dt_c = int(dt_v.sum())
            hit_c = int(hit_v.sum())
            brk_c = int(brk_v.sum())
            zt_cnt[t] = zt_c
            dt_cnt[t] = dt_c
            zt20_cnt[t] = int((zt_v & is_20cm_all).sum())
            hit_zt_cnt[t] = hit_c
            broken_zt_cnt[t] = brk_c
            zb_rate[t] = round(brk_c / max(hit_c, 1) * 100.0, 2)
            max_streak[t] = int(streak_vec[u_v].max()) if u_v.any() else 0
            if ok_a.any():
                up_ratio[t] = float(np.mean(r1_v[ok_a] > 0))

            pz_tr = prev_zt & ht_v & (pac_v > 0)
            if pz_tr.any():
                zt_next_open_prem[t] = float(np.nanmean((ao_v[pz_tr] / pac_v[pz_tr] - 1.0) * 100.0))
                zt_next_close_prem[t] = float(np.nanmean((ac_v[pz_tr] / pac_v[pz_tr] - 1.0) * 100.0))
                promo_rate[t] = float(np.mean(zt_v[prev_zt]) * 100.0) if prev_zt.sum() > 0 else np.nan

            pfb_tr = prev_fb_ny & ht_v & (pac_v > 0)
            if prev_fb_ny.sum() > 0:
                fb_promo[t] = float(np.mean(zt_v[prev_fb_ny]) * 100.0)
            if pfb_tr.any():
                v_fb = float(np.nanmean((ao_v[pfb_tr] / pac_v[pfb_tr] - 1.0) * 100.0))
                fb_avg_open_ts[t] = v_fb
                if t >= 1:
                    fb_avg_open_next[t - 1] = v_fb

            ok2 = (sw2_v >= 0) & (sw2_v < K2) & (sw2_v != unk2)
            if (zt_v & ok2).any():
                np.add.at(sec_zt_cnt[t], sw2_v[zt_v & ok2], 1)
            if (yizi_v & ok2).any():
                np.add.at(sec_yizi_cnt[t], sw2_v[yizi_v & ok2], 1)

            if t >= 1:
                for ki in range(K2):
                    if ki == unk2:
                        continue
                    cands_k = np.flatnonzero(prev_elig_sec & (prev_sw2 == ki) & (prev_r20_ok >= 0.20))
                    if len(cands_k) == 0:
                        continue
                    j_ld = int(cands_k[int(np.argmax(prev_r20_ok[cands_k]))])
                    sec_leader_j[t, ki] = j_ld
                    if ht_v[j_ld] and np.isfinite(amtr_v[j_ld]) and amtr_v[j_ld] >= 1.20:
                        is_brk = bool(dt_v[j_ld]) or bool(
                            np.isfinite(r1_v[j_ld]) and (r1_v[j_ld] <= -0.07)
                            and np.isfinite(ma10_v[j_ld]) and (ac_v[j_ld] < ma10_v[j_ld])
                        )
                        if is_brk:
                            sec_leader_break_raw[t, ki] = True
                            if t == 0 or not sec_leader_break_raw[max(0, t - 10):t, ki].any():
                                sec_leader_break_1st[t, ki] = True

        prev_zt = zt_v
        prev_fb_ny = fb_ny_v
        prev_sw2 = sw2_v
        prev_r20_ok = np.where(np.isfinite(r20_v), r20_v, -9.0)
        prev_elig_sec = u_v & (dl_v >= 60) & (cr_v >= 1.2) & (a20_v >= 2.0)

    amt_s = pd.Series(mkt_amt_tot)
    mkt_amt_r20 = (amt_s / amt_s.shift(1).rolling(20, min_periods=10).mean()).to_numpy(np.float32)[warm:]
    ew_idx = pd.Series(np.cumprod(1.0 + ew_r1))
    ew_r5 = (ew_idx / ew_idx.shift(5) - 1.0).to_numpy(np.float32)[warm:]

    w1b = pd.read_parquet(
        r0.W1B_PARQ,
        columns=["date", "dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close", "dmp_ew_cc_ret"],
    )
    w1b["d"] = w1b["date"].astype(str).str[:10]
    w1b = w1b[w1b["d"] <= cutoff_str].sort_values("d").drop_duplicates("d").reset_index(drop=True)
    w1b["ew_i"] = (1.0 + w1b["dmp_ew_cc_ret"].fillna(0.0)).cumprod()
    w1b["ew_dd60_w"] = w1b["ew_i"] / w1b["ew_i"].rolling(60, min_periods=20).max() - 1.0
    for c in ("csi300", "chinext", "csi1000"):
        cl = w1b[f"dmp_{c}_close"]
        w1b[f"{c}_r1"] = cl / cl.shift(1) - 1.0
        w1b[f"{c}_r5"] = cl / cl.shift(5) - 1.0
        w1b[f"{c}_r10"] = cl / cl.shift(10) - 1.0
        w1b[f"{c}_dd20"] = cl / cl.rolling(20, min_periods=10).max() - 1.0
        w1b[f"{c}_dd60"] = cl / cl.rolling(60, min_periods=20).max() - 1.0
        w1b[f"{c}_vs_ma20"] = cl / cl.rolling(20, min_periods=10).mean() - 1.0
    wev = w1b.set_index("d").reindex([str(d) for d in dates]).reset_index()

    idx_surge = (wev["chinext_r1"] >= 0.035) | (wev["csi300_r1"] >= 0.025) | (wev["csi1000_r1"] >= 0.035)
    pre_dd = (
        (wev["ew_dd60_w"].shift(1) <= -0.06) | (wev["ew_dd60_w"].shift(2) <= -0.06) | (wev["ew_dd60_w"].shift(3) <= -0.06)
        | (wev["csi300_dd60"].shift(1) <= -0.06) | (wev["csi300_dd60"].shift(2) <= -0.06) | (wev["csi300_dd60"].shift(3) <= -0.06)
    )
    raw_t0 = idx_surge.to_numpy(bool) & (up_ratio >= 0.82) & pre_dd.fillna(False).to_numpy(bool)
    t0_tape = np.zeros(T, dtype=bool)
    last_t0 = -99
    for t in range(T):
        if raw_t0[t] and (t - last_t0 > 8):
            t0_tape[t] = True
            last_t0 = t

    vol_broad_up = (
        ((wev["csi300_r1"] >= 0.015) | (wev["chinext_r1"] >= 0.020) | (wev["csi1000_r1"] >= 0.020)).to_numpy(bool)
        & (up_ratio >= 0.70)
        & (mkt_amt_r20 >= 1.15)
    )

    gz_vs20 = wev["csi1000_vs_ma20"].fillna(0.0).to_numpy() * 100.0
    gz_dd20 = wev["csi1000_dd20"].fillna(0.0).to_numpy() * 100.0
    gz_r5 = wev["csi1000_r5"].fillna(0.0).to_numpy() * 100.0
    gz_r10 = wev["csi1000_r10"].fillna(0.0).to_numpy() * 100.0
    ew_r5_p = np.nan_to_num(ew_r5, nan=0.0) * 100.0
    x_score = (
        0.25 * np.clip((-1.0 - gz_vs20) / 5.5, 0.0, 1.0)
        + 0.25 * np.clip((-3.0 - gz_dd20) / 8.5, 0.0, 1.0)
        + 0.20 * np.clip((-1.5 - gz_r5) / 5.5, 0.0, 1.0)
        + 0.15 * np.clip((-2.0 - gz_r10) / 7.5, 0.0, 1.0)
        + 0.15 * np.clip((-1.5 - ew_r5_p) / 5.0, 0.0, 1.0)
    ) * 100.0

    pr_v = np.nan_to_num(promo_rate, nan=25.0)
    prem_v = np.nan_to_num(zt_next_close_prem, nan=0.5)
    y_score = (
        0.25 * np.clip((35.0 - pr_v) / 22.0, 0.0, 1.0)
        + 0.25 * np.clip((1.0 - prem_v) / 3.5, 0.0, 1.0)
        + 0.25 * np.clip((zb_rate - 30.0) / 16.0, 0.0, 1.0)
        + 0.25 * np.clip((dt_cnt - 8.0) / 22.0, 0.0, 1.0)
    ) * 100.0
    rd049_red_floor = (gz_dd20 <= -13.5) | (gz_r10 <= -11.5) | (gz_r5 <= -8.5)

    l_red_freeze = (zt_cnt < 35) | (dt_cnt >= 25) | (prem_v < -1.0) | (pr_v < 15.0)
    l_green_gold = (~l_red_freeze) & (zt_cnt >= 45) & (dt_cnt < 12) & (zb_rate < 35.0) & (pr_v >= 25.0) & (prem_v >= 0.5)
    l_infight = (~l_red_freeze) & (~l_green_gold)
    l_climax = (zt_cnt >= 95) & (pr_v >= 35.0) & (prem_v >= 2.5)

    tox_mats = _load_90d_notices_pit(dates, codes, cutoff_str)

    return {
        "zt_cnt": zt_cnt, "dt_cnt": dt_cnt, "zt20_cnt": zt20_cnt, "zb_rate": zb_rate,
        "max_streak": max_streak, "promo_rate": promo_rate, "fb_promo": fb_promo,
        "zt_next_open_prem": zt_next_open_prem, "zt_next_close_prem": zt_next_close_prem,
        "fb_avg_open_ts": fb_avg_open_ts, "fb_avg_open_next": fb_avg_open_next,
        "up_ratio": up_ratio, "mkt_amt_r20": mkt_amt_r20,
        "t0_tape": t0_tape, "vol_broad_up": vol_broad_up,
        "x_score": x_score.astype(np.float32), "y_score": y_score.astype(np.float32),
        "rd049_red_floor": rd049_red_floor,
        "l_red_freeze": l_red_freeze, "l_infight": l_infight, "l_green_gold": l_green_gold, "l_climax": l_climax,
        "sec_zt_cnt": sec_zt_cnt, "sec_yizi_cnt": sec_yizi_cnt,
        "sec_leader_break_raw": sec_leader_break_raw, "sec_leader_break_1st": sec_leader_break_1st,
        "sec_leader_j": sec_leader_j, "need_j": need_j,
        "unk2": np.int32(unk2), "K2": np.int32(K2),
        "env_sw2": env_sw2, "env_r1": env_r1, "env_amt_y": env_amt_y, "env_amt20_prev": env_amt20_prev,
        "env_fmv": env_fmv, "env_true_fmv": env_true_fmv, "env_true_fmv_cov": env_true_fmv_cov,
        "dt_60d_cnt": dt_60d_cnt, "dt_60d_consec": dt_60d_consec,
        "worst_r5_60d": worst_r5_60d, "pos120_max_60d": pos120_max_60d,
        **tox_mats,
    }


def build_pit_features_isolated(ctx: dict, nf_dir: Path, cutoff_str: str | None = None) -> dict:
    """Run heavy mmap/JSON extraction in a clean subprocess so peak RSS stays strictly < 1800 MB."""
    env = ctx["env"]
    eff_cut = cutoff_str or str(env.dates[-1])
    tag = "trunc" if cutoff_str else "full"
    meta_p = Path(f"/tmp/v32_feat_in_{tag}.npz")
    out_p = Path(f"/tmp/v32_feat_out_{tag}.npz")
    np.savez(meta_p, dates=env.dates, tickers=env.tickers, codes=env.codes)
    try:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-feats", str(nf_dir), str(meta_p), str(out_p), eff_cut]
        out_txt = subprocess.check_output(cmd, text=True).strip()
        z = np.load(out_p, allow_pickle=False)
        feats = {k: z[k] for k in z.files}
        z.close()
        feats["unk2"] = int(feats["unk2"])
        feats["K2"] = int(feats["K2"])
        feats["j2m"] = {int(j): int(m_i) for m_i, j in enumerate(feats["need_j"])}
        feats["worker_rss_mb"] = float(out_txt.splitlines()[-1].split("RSS=")[-1])
        return feats
    finally:
        for p in (meta_p, out_p):
            if p.exists():
                p.unlink()


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "--worker-feats":
        for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[_k] = "1"
        nf_p = Path(sys.argv[2])
        in_z = np.load(sys.argv[3], allow_pickle=False)
        dts, tks, cds = in_z["dates"], in_z["tickers"], in_z["codes"]
        in_z.close()
        res_d = _compute_features_core(nf_p, dts, tks, cds, sys.argv[5])
        np.savez(sys.argv[4], **res_d)
        print(f"OK RSS={rss_mb()}")

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Pure non-financial broker, concept, community euphoria, heat, ZT, and regulatory risk loaders."""
from __future__ import annotations

import gc
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from nofin_sources import (
    DATA_DIR,
    EM_IND_TO_SW2,
    EUPHORIA_RE,
    HEAT_PARQ,
    POL_PARQ,
    REGIME_PARQ,
    RE_DELIST_CLEAR,
    RE_DELIST_WARN,
    RE_DETENTION_CASE,
    RE_DETENTION_CLEAR,
    norm_code6,
)


def _rolling_sum_2d(arr: np.ndarray, win: int) -> np.ndarray:
    cs = np.cumsum(arr.astype(np.int32), axis=0, dtype=np.int32)
    out = cs.copy()
    if win < arr.shape[0]:
        out[win:] = cs[win:] - cs[:-win]
    return out


def causal_sliding_p95(
    counts: np.ndarray,
    active_mask: np.ndarray,
    win_days: int = 250,
    cap: int = 200,
    min_pos_obs: int = 20,
) -> np.ndarray:
    """Strictly causal sliding-window cross-sectional positive-obs 95th percentile flag."""
    n_t, n_s = counts.shape
    flag_out = np.full((n_t, n_s), np.nan, dtype=np.float32)
    hist_ring = np.zeros((win_days, cap + 1), dtype=np.int32)
    roll_hist = np.zeros(cap + 1, dtype=np.int32)
    ring_idx = 0
    for t in range(n_t):
        if not active_mask[t]:
            continue
        row = counts[t]
        pos = row[row > 0]
        roll_hist -= hist_ring[ring_idx]
        day_hist = np.zeros(cap + 1, dtype=np.int32)
        if len(pos) > 0:
            clipped = np.clip(pos, 1, cap)
            day_hist = np.bincount(clipped, minlength=cap + 1)[: cap + 1].astype(np.int32)
        hist_ring[ring_idx] = day_hist
        roll_hist += day_hist
        ring_idx = (ring_idx + 1) % win_days

        tot_pos = int(roll_hist[1:].sum())
        flag_row = np.zeros(n_s, dtype=np.float32)
        if tot_pos >= min_pos_obs:
            cdf = np.cumsum(roll_hist).astype(np.float64) / float(tot_pos)
            thresh_arr = np.flatnonzero(cdf[1:] >= 0.95)
            p95_val = int(thresh_arr[0] + 1) if len(thresh_arr) > 0 else cap
            pos_idx = np.flatnonzero(row > 0)
            if len(pos_idx) > 0:
                flag_row[pos_idx] = (row[pos_idx] >= p95_val).astype(np.float32)
        else:
            pos_idx = np.flatnonzero(row >= 2)
            if len(pos_idx) > 0:
                flag_row[pos_idx] = 1.0
        flag_out[t] = flag_row
    return flag_out


def _recompute_notice_avail(pub_dt_arr: np.ndarray, cal_dates: np.ndarray) -> np.ndarray:
    """PIT available trading date: < 09:20:00 on trading day -> same day; else next trading day."""
    n = len(pub_dt_arr)
    out = np.full(n, "", dtype="<U10")
    if n == 0 or len(cal_dates) == 0:
        return out
    pub_s = pd.Series(pub_dt_arr).astype(str).str.strip()
    pub_d = pub_s.str.slice(0, 10).to_numpy("<U10")
    pub_t = pub_s.str.slice(11, 19).to_numpy("<U8")
    pub_t = np.where(np.char.str_len(pub_t) < 5, "00:00:00", pub_t)
    T = len(cal_dates)
    idx_le = np.searchsorted(cal_dates, pub_d, side="left")
    is_trd = (idx_le < T) & (cal_dates[np.minimum(idx_le, T - 1)] == pub_d)
    same_ok = is_trd & (pub_t < "09:20:00")
    idx_gt = np.searchsorted(cal_dates, pub_d, side="right")
    f_idx = np.where(same_ok, idx_le, idx_gt)
    valid = (f_idx >= 0) & (f_idx < T)
    out[valid] = cal_dates[f_idx[valid]]
    return out


def load_nonfin_reg_risk_matrix(
    dates_all: np.ndarray,
    tickers_all: list[str],
    cutoff_date: str | None,
) -> np.ndarray:
    """Build (T_all, N_s) bool matrix of active non-financial severe risk notices (detention/delist risk, 60d window)."""
    cal_u = dates_all.astype("<U10")
    n_t = len(cal_u)
    n_s = len(tickers_all)
    code6_to_s = {t.split(".")[0]: i for i, t in enumerate(tickers_all)}
    d_to_t = {str(d): i for i, d in enumerate(cal_u)}

    events: list[tuple[str, str, str]] = []  # (avail_date, code6, kind: 'BAD'|'CLEAR')
    db_path = DATA_DIR / "cninfo_notices_5y_pit.db"
    if db_path.exists():
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        con.execute("PRAGMA cache_size = -16384")
        end_dt = f"{cutoff_date} 23:59:59" if cutoff_date else "9999-12-31 23:59:59"
        rows = con.execute(
            """
            SELECT sec_code, title, pub_datetime_cst FROM notices
            WHERE pub_datetime_cst <= ?
              AND (title LIKE '%立案%' OR title LIKE '%留置%' OR title LIKE '%退市风险%' OR title LIKE '%风险警示%')
            """,
            (end_dt,),
        ).fetchall()
        con.close()
        if rows:
            df_n = pd.DataFrame(rows, columns=["sec_code", "title", "pub_dt"])
            df_n["av"] = _recompute_notice_avail(df_n["pub_dt"].to_numpy(), cal_u)
            for c6, ttl, av in zip(norm_code6(df_n["sec_code"]), df_n["title"].astype(str), df_n["av"]):
                if not av or (cutoff_date and av > cutoff_date):
                    continue
                if RE_DETENTION_CLEAR.search(ttl) or RE_DELIST_CLEAR.search(ttl):
                    events.append((str(av), str(c6), "CLEAR"))
                elif RE_DETENTION_CASE.search(ttl) or RE_DELIST_WARN.search(ttl):
                    events.append((str(av), str(c6), "BAD"))

    rt_path = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
    if rt_path.exists():
        rt = pd.read_parquet(rt_path, columns=["sec_code", "pub_datetime_cst", "title"])
        rt["pub_datetime_cst"] = rt["pub_datetime_cst"].astype(str)
        if cutoff_date:
            rt = rt[rt["pub_datetime_cst"].str.slice(0, 10) <= cutoff_date]
        if not rt.empty:
            rt["av"] = _recompute_notice_avail(rt["pub_datetime_cst"].to_numpy(), cal_u)
            for c6, ttl, av in zip(norm_code6(rt["sec_code"]), rt["title"].astype(str), rt["av"]):
                if not av or (cutoff_date and av > cutoff_date):
                    continue
                if RE_DETENTION_CLEAR.search(ttl) or RE_DELIST_CLEAR.search(ttl):
                    events.append((str(av), str(c6), "CLEAR"))
                elif RE_DETENTION_CASE.search(ttl) or RE_DELIST_WARN.search(ttl):
                    events.append((str(av), str(c6), "BAD"))

    bad_mat = np.zeros((n_t, n_s), dtype=bool)
    by_stock: dict[int, list[tuple[int, str]]] = {}
    for av, c6, kind in events:
        si = code6_to_s.get(c6, -1)
        ti = d_to_t.get(av, -1)
        if si >= 0 and ti >= 0:
            by_stock.setdefault(si, []).append((ti, kind))
    for si, evs in by_stock.items():
        evs.sort(key=lambda x: x[0])
        active_until = -1
        for ti, kind in evs:
            if kind == "BAD":
                active_until = max(active_until, min(n_t - 1, ti + 60))
                bad_mat[ti : active_until + 1, si] = True
            else:
                bad_mat[ti : min(n_t, active_until + 1), si] = False
                active_until = -1
    gc.collect()
    return bad_mat


def _map_ts_1500(cal_u: np.ndarray, d_arr: np.ndarray, hm_arr: np.ndarray, code6_to_s: dict[str, int], sym_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n_t = len(cal_u)
    idx = np.searchsorted(cal_u, d_arr, side="left")
    in_rng = idx < n_t
    after = np.zeros(len(idx), dtype=bool)
    after[in_rng] = (cal_u[idx[in_rng]] == d_arr[in_rng]) & (hm_arr[in_rng] > "15:00:00")
    idx[after] += 1
    s_idx = np.array([code6_to_s.get(str(sym).strip().zfill(6), -1) for sym in sym_list], dtype=np.int32)
    valid = (idx < n_t) & (s_idx >= 0)
    return idx[valid], s_idx[valid]


def load_broker_concept_social_zt(
    dates_all: np.ndarray,
    tickers_all: list[str],
    cutoff_date: str | None,
    cache_dir: Path,
) -> dict[str, Path]:
    """Build & save pure non-financial broker, concept, community euphoria, and ZT matrices to disk (<500 MB RSS)."""
    cal_u = dates_all.astype("<U10")
    n_t, n_s = len(cal_u), len(tickers_all)
    code6_to_s = {t.split(".")[0]: i for i, t in enumerate(tickers_all)}
    d_to_t = {str(d): i for i, d in enumerate(cal_u)}
    out_paths: dict[str, Path] = {}

    def _save(k: str, arr: np.ndarray) -> None:
        p = cache_dir / f"soc_{k}.npy"
        # Save transposed (N_s, T_all) C-contiguous so each ticker row is contiguous 11KB in RAM
        np.save(p, np.ascontiguousarray(arr.T), allow_pickle=False)
        out_paths[k] = p

    # 1. Broker coverage counts ONLY (exclude 头豹研究院, push 00:00:00 -> T+1, zero target/rating/forecast)
    br = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "code", "org_name", "is_first_coverage"],
    )
    br["publish_date"] = br["publish_date"].astype(str).str.slice(0, 10)
    br = br[br["org_name"] != "头豹研究院"].copy()
    if cutoff_date:
        br = br[br["publish_date"] <= cutoff_date].copy()
    assert "头豹研究院" not in set(br["org_name"].dropna().unique())
    br["c6"] = norm_code6(br["code"])
    t_idx = np.searchsorted(cal_u, br["publish_date"].to_numpy(dtype="<U10"), side="left") + 1
    s_idx = br["c6"].map(code6_to_s).fillna(-1).to_numpy(dtype=np.int32)
    keep = (t_idx >= 0) & (t_idx < n_t) & (s_idx >= 0)
    cov_1d = np.zeros((n_t, n_s), dtype=np.int16)
    fc_1d = np.zeros((n_t, n_s), dtype=np.int16)
    if keep.any():
        np.add.at(cov_1d, (t_idx[keep], s_idx[keep]), 1)
        is_fc = br["is_first_coverage"].iloc[keep].fillna(False).astype(bool).to_numpy()
        if is_fc.any():
            np.add.at(fc_1d, (t_idx[keep][is_fc], s_idx[keep][is_fc]), 1)
    del br
    gc.collect()

    br_active = cal_u >= "2021-01-05"
    br_30 = _rolling_sum_2d(cov_1d, 30).astype(np.float32)
    br_180 = _rolling_sum_2d(cov_1d, 180).astype(np.float32)
    br_30[~br_active, :] = np.nan
    br_180[~br_active, :] = np.nan
    br_accel = (br_30 / np.maximum(br_180 / 6.0, 0.5)).astype(np.float32)
    br_accel[~br_active, :] = np.nan
    _save("broker_cov_30d", br_30)
    _save("broker_cov_180d", br_180)
    _save("broker_accel", br_accel)
    del br_30, br_180, br_accel, cov_1d
    br_fc30 = _rolling_sum_2d(fc_1d, 30).astype(np.float32)
    br_fc30[~br_active, :] = np.nan
    _save("broker_first_cov_30d", br_fc30)
    del br_fc30, fc_1d
    gc.collect()

    # 2. Concept additions ONLY KPL_CONCEPT_FIRST_ADD_PIT / IR_REPORT_CONCEPT_MENTION_PIT
    cb = pd.read_parquet(
        DATA_DIR / "a_concept_business_pit.parquet",
        columns=["record_type", "pit_avail_date", "code"],
        filters=[("record_type", "in", ["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"])],
    )
    cb["av"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        cb = cb[cb["av"] <= cutoff_date].copy()
    cb["c6"] = norm_code6(cb["code"])
    t_c = np.searchsorted(cal_u, cb["av"].to_numpy(dtype="<U10"), side="left")
    s_c = cb["c6"].map(code6_to_s).fillna(-1).to_numpy(dtype=np.int32)
    ok_c = (t_c >= 0) & (t_c < n_t) & (s_c >= 0)
    kpl_1d = np.zeros((n_t, n_s), dtype=np.int16)
    ir_1d = np.zeros((n_t, n_s), dtype=np.int16)
    if ok_c.any():
        is_kpl = (cb["record_type"].iloc[ok_c] == "KPL_CONCEPT_FIRST_ADD_PIT").to_numpy()
        np.add.at(kpl_1d, (t_c[ok_c][is_kpl], s_c[ok_c][is_kpl]), 1)
        np.add.at(ir_1d, (t_c[ok_c][~is_kpl], s_c[ok_c][~is_kpl]), 1)
    del cb
    kpl_20d = _rolling_sum_2d(kpl_1d, 20).astype(np.float32)
    kpl_60d = _rolling_sum_2d(kpl_1d, 60).astype(np.float32)
    kpl_20d[cal_u < "2018-04-03", :] = np.nan
    kpl_60d[cal_u < "2018-04-03", :] = np.nan
    _save("kpl_add_20d", kpl_20d)
    _save("kpl_add_60d", kpl_60d)
    del kpl_1d, kpl_20d, kpl_60d
    ir_30d = _rolling_sum_2d(ir_1d, 30).astype(np.float32)
    ir_30d[cal_u < "2021-01-05", :] = np.nan
    _save("ir_mention_30d", ir_30d)
    del ir_1d, ir_30d
    gc.collect()

    # 3. Community crowding/euphoria (xueqiu_guba_5y_pit.db <= 2026-11-12 + astock_community_5y_pit.db > 2026-11-12)
    xq_1d = np.zeros((n_t, n_s), dtype=np.int16)
    gb_1d = np.zeros((n_t, n_s), dtype=np.int16)
    gb_e_1d = np.zeros((n_t, n_s), dtype=np.int16)

    end_ts = f"{cutoff_date} 15:00:00" if cutoff_date else "9999-12-31 23:59:59"
    end_xg = min(end_ts, "2026-11-12 15:00:00")
    con1 = sqlite3.connect(f"file:{DATA_DIR / 'xueqiu_guba_5y_pit.db'}?mode=ro", uri=True)
    con1.execute("PRAGMA cache_size = -16384")
    cur = con1.execute(
        "SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2021-01-01' AND created_time_str <= ?",
        (end_xg,),
    )
    while True:
        batch = cur.fetchmany(50_000)
        if not batch:
            break
        syms = [str(r[0]) for r in batch]
        ts = [str(r[1]) for r in batch]
        ti, si = _map_ts_1500(cal_u, np.array([x[:10] for x in ts], dtype="<U10"), np.array([x[11:19] for x in ts], dtype="<U8"), code6_to_s, syms)
        if len(ti):
            np.add.at(xq_1d, (ti, si), 1)
    cur = con1.execute(
        "SELECT sec_code, pub_time, title FROM guba_posts WHERE pub_time >= '2021-01-01' AND pub_time <= ?",
        (end_xg,),
    )
    while True:
        batch = cur.fetchmany(50_000)
        if not batch:
            break
        syms = [str(r[0]) for r in batch]
        ts = [str(r[1]) for r in batch]
        ttls = [str(r[2] or "") for r in batch]
        d_arr = np.array([x[:10] for x in ts], dtype="<U10")
        hm_arr = np.array([x[11:19] for x in ts], dtype="<U8")
        ti, si = _map_ts_1500(cal_u, d_arr, hm_arr, code6_to_s, syms)
        if len(ti):
            np.add.at(gb_1d, (ti, si), 1)
            idx = np.searchsorted(cal_u, d_arr, side="left")
            in_rng = idx < n_t
            after = np.zeros(len(idx), dtype=bool)
            after[in_rng] = (cal_u[idx[in_rng]] == d_arr[in_rng]) & (hm_arr[in_rng] > "15:00:00")
            idx[after] += 1
            s_i = np.array([code6_to_s.get(s.strip().zfill(6), -1) for s in syms], dtype=np.int32)
            eu = np.array([bool(EUPHORIA_RE.search(t)) for t in ttls], dtype=bool)
            ok_e = (idx < n_t) & (s_i >= 0) & eu
            if ok_e.any():
                np.add.at(gb_e_1d, (idx[ok_e], s_i[ok_e]), 1)
    con1.close()

    # Append tail posts (> 2026-11-12 15:00:00) from astock_community_5y_pit.db with zero overlap
    ac_db = DATA_DIR / "astock_community_5y_pit.db"
    if ac_db.exists() and end_ts > "2026-11-12 15:00:00":
        con2 = sqlite3.connect(f"file:{ac_db}?mode=ro", uri=True)
        con2.execute("PRAGMA cache_size = -16384")
        cur = con2.execute(
            "SELECT source, symbol, pub_datetime_cst, title FROM community_posts WHERE pub_datetime_cst > '2026-11-12 15:00:00' AND pub_datetime_cst <= ?",
            (end_ts,),
        )
        while True:
            batch = cur.fetchmany(50_000)
            if not batch:
                break
            xq_s, xq_t, gb_s, gb_t, gb_tt = [], [], [], [], []
            for src, sym, dt_s, ttl in batch:
                if src == "xueqiu":
                    xq_s.append(str(sym))
                    xq_t.append(str(dt_s))
                elif "guba" in str(src):
                    gb_s.append(str(sym))
                    gb_t.append(str(dt_s))
                    gb_tt.append(str(ttl or ""))
            if xq_s:
                ti, si = _map_ts_1500(cal_u, np.array([x[:10] for x in xq_t], dtype="<U10"), np.array([x[11:19] for x in xq_t], dtype="<U8"), code6_to_s, xq_s)
                if len(ti):
                    np.add.at(xq_1d, (ti, si), 1)
            if gb_s:
                d_arr = np.array([x[:10] for x in gb_t], dtype="<U10")
                hm_arr = np.array([x[11:19] for x in gb_t], dtype="<U8")
                idx = np.searchsorted(cal_u, d_arr, side="left")
                in_rng = idx < n_t
                after = np.zeros(len(idx), dtype=bool)
                after[in_rng] = (cal_u[idx[in_rng]] == d_arr[in_rng]) & (hm_arr[in_rng] > "15:00:00")
                idx[after] += 1
                s_i = np.array([code6_to_s.get(s.strip().zfill(6), -1) for s in gb_s], dtype=np.int32)
                ok_g = (idx < n_t) & (s_i >= 0)
                if ok_g.any():
                    np.add.at(gb_1d, (idx[ok_g], s_i[ok_g]), 1)
                    eu = np.array([bool(EUPHORIA_RE.search(t)) for t in gb_tt], dtype=bool)
                    ok_ge = ok_g & eu
                    if ok_ge.any():
                        np.add.at(gb_e_1d, (idx[ok_ge], s_i[ok_ge]), 1)
        con2.close()
    gc.collect()

    xq_5d = _rolling_sum_2d(xq_1d, 5).astype(np.float32)
    xq_60d = _rolling_sum_2d(xq_1d, 60).astype(np.float32)
    xq_5d[~br_active, :] = np.nan
    xq_60d[~br_active, :] = np.nan
    _save("xq_cnt_5d", xq_5d)
    _save("xq_cnt_60d", xq_60d)
    del xq_5d, xq_60d
    xq_p95 = causal_sliding_p95(xq_1d, br_active, win_days=250, cap=200, min_pos_obs=20)
    _save("xq_1d_p95_pit", xq_p95)
    del xq_1d, xq_p95

    gb_5d = _rolling_sum_2d(gb_1d, 5).astype(np.float32)
    gb_60d = _rolling_sum_2d(gb_1d, 60).astype(np.float32)
    gb_5d[~br_active, :] = np.nan
    gb_60d[~br_active, :] = np.nan
    _save("gb_cnt_5d", gb_5d)
    _save("gb_cnt_60d", gb_60d)
    del gb_1d, gb_5d, gb_60d

    gb_e_5d = _rolling_sum_2d(gb_e_1d, 5).astype(np.float32)
    gb_e_5d[~br_active, :] = np.nan
    _save("gb_euph_5d", gb_e_5d)
    del gb_e_1d, gb_e_5d
    gc.collect()

    # 4. ZT micro tape (2021+, NaN pre-2021)
    zt_b_cnt = np.full((n_t, n_s), np.nan, dtype=np.float32)
    zt_db = DATA_DIR / "zt_micro_tape_5y_pit.db"
    if zt_db.exists():
        con3 = sqlite3.connect(f"file:{zt_db}?mode=ro", uri=True)
        end_z = cutoff_date or "9999-12-31"
        zt_rows = con3.execute(
            "SELECT trade_date, sec_code, board_count FROM zt_micro_tape WHERE trade_date <= ?",
            (end_z,),
        ).fetchall()
        con3.close()
        zt_b_cnt[br_active, :] = 0.0
        for td, sc, bc in zt_rows:
            ti = d_to_t.get(str(td)[:10], -1)
            si = code6_to_s.get(str(sc).strip().zfill(6), -1)
            if ti >= 0 and si >= 0:
                zt_b_cnt[ti, si] = float(bc or 1)
    _save("zt_board_cnt", zt_b_cnt)
    del zt_b_cnt
    gc.collect()
    return out_paths


def load_sw2_heat_and_indrep(
    dates_all: np.ndarray,
    sw2_list: list[str],
    cutoff_date: str | None,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Build (T_all, N_sw2) causal matrices for 3-layer heat and industry report P95."""
    cal_u = dates_all.astype("<U10")
    n_t, n_sw2 = len(cal_u), len(sw2_list)
    sw2_to_idx = {name: i for i, name in enumerate(sw2_list)}
    d_to_t = {str(d): i for i, d in enumerate(cal_u)}

    ir = pd.read_parquet(
        DATA_DIR / "a_industry_reports_5y_pit.parquet",
        columns=["publish_date", "org_name", "industry_name"],
    )
    ir["publish_date"] = ir["publish_date"].astype(str).str.slice(0, 10)
    ir = ir[ir["org_name"] != "头豹研究院"].copy()
    if cutoff_date:
        ir = ir[ir["publish_date"] <= cutoff_date].copy()
    ir["sw2"] = ir["industry_name"].astype(str).map(lambda x: EM_IND_TO_SW2.get(x, x))
    ir = ir[ir["sw2"].isin(sw2_to_idx)].copy()
    t_idx = np.searchsorted(cal_u, ir["publish_date"].to_numpy(dtype="<U10"), side="left") + 1
    keep = (t_idx >= 0) & (t_idx < n_t)
    ir_1d = np.zeros((n_t, n_sw2), dtype=np.int32)
    if keep.any():
        np.add.at(ir_1d, (t_idx[keep], ir["sw2"].iloc[keep].map(sw2_to_idx).to_numpy(dtype=np.int32)), 1)
    ir_30d = _rolling_sum_2d(ir_1d, 30)
    ir_active = cal_u >= "2021-01-05"
    ir_p95 = causal_sliding_p95(ir_30d, ir_active, win_days=250, cap=200, min_pos_obs=20)
    del ir, ir_1d, ir_30d

    ht = pd.read_parquet(
        HEAT_PARQ,
        columns=[
            "trade_date", "theme_layer", "theme_name",
            "heat_z_60d", "mainline_20d_z120", "flash_x_ir_resonance",
            "inst_ind_lead_z_3layer", "inst_lead_minus_retail_lag_3layer",
            "early_inst_golden_flag", "retail_lag_pct_rank", "broker_first_cov_share",
        ],
    )
    ht = ht[ht["theme_layer"] == "SW2"].copy()
    ht["trade_date"] = ht["trade_date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        ht = ht[ht["trade_date"] <= cutoff_date].copy()
    ht["t_i"] = ht["trade_date"].map(d_to_t)
    ht["s_i"] = ht["theme_name"].map(sw2_to_idx)
    ht = ht.dropna(subset=["t_i", "s_i"]).copy()
    ti = ht["t_i"].to_numpy(dtype=np.int32)
    si = ht["s_i"].to_numpy(dtype=np.int32)

    mats: dict[str, np.ndarray] = {"indrep_30d_p95": ir_p95}
    for src_k, out_k in [
        ("heat_z_60d", "sw2_heat_z60"),
        ("mainline_20d_z120", "sw2_mainline_z120"),
        ("flash_x_ir_resonance", "sw2_flash_ir_res"),
        ("inst_ind_lead_z_3layer", "sw2_inst_lead_z3"),
        ("inst_lead_minus_retail_lag_3layer", "sw2_inst_minus_retail3"),
        ("early_inst_golden_flag", "sw2_early_golden"),
        ("retail_lag_pct_rank", "sw2_retail_lag_rk"),
        ("broker_first_cov_share", "sw2_br_first_cov"),
    ]:
        mat = np.full((n_t, n_sw2), np.nan, dtype=np.float32)
        mat[ti, si] = ht[src_k].to_numpy(dtype=np.float32)
        mats[out_k] = mat
    del ht
    gc.collect()
    return mats, sw2_to_idx


def load_macro_prices_and_policy(dates_all: np.ndarray, cutoff_date: str | None) -> pd.DataFrame:
    """Load strictly raw CSI300/ChiNext index OHLC and causal policy rescue flags (zero valuations)."""
    reg = pd.read_parquet(REGIME_PARQ, columns=["date", "csi300_open", "csi300_close", "chinext_open", "chinext_close"])
    reg["date"] = reg["date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        reg = reg[reg["date"] <= cutoff_date]
    reg = reg.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    pol = pd.read_parquet(POL_PARQ, columns=["date", "me_eod_is_hard_rescue_20d", "me_eod_is_strong_rescue_5d"])
    pol["date"] = pol["date"].astype(str).str.slice(0, 10)
    if cutoff_date:
        pol = pol[pol["date"] <= cutoff_date]
    pol = pol.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    out = pd.DataFrame({"date": [str(d) for d in dates_all]})
    out = out.merge(reg, on="date", how="left").merge(pol, on="date", how="left")
    for c in ("csi300_open", "csi300_close", "chinext_open", "chinext_close"):
        out[c] = out[c].ffill().bfill()
    out["c300_ma20"] = out["csi300_close"].rolling(20, min_periods=15).mean()
    out["c300_ma60"] = out["csi300_close"].rolling(60, min_periods=40).mean()
    out["chx_ma20"] = out["chinext_close"].rolling(20, min_periods=15).mean()
    out["chx_ma60"] = out["chinext_close"].rolling(60, min_periods=40).mean()
    out["c300_r1"] = out["csi300_close"].pct_change(1).fillna(0.0)
    out["c300_r20"] = out["csi300_close"].pct_change(20).fillna(0.0)
    out["chx_r20"] = out["chinext_close"].pct_change(20).fillna(0.0)
    out["c300_ab20"] = (out["csi300_close"] > out["c300_ma20"]).astype(np.int8)
    out["c300_ab60"] = (out["csi300_close"] > out["c300_ma60"]).astype(np.int8)
    out["chx_ab20"] = (out["chinext_close"] > out["chx_ma20"]).astype(np.int8)
    out["chx_ab60"] = (out["chinext_close"] > out["chx_ma60"]).astype(np.int8)
    out["pol_rescue_20d"] = (out["me_eod_is_hard_rescue_20d"].fillna(0.0) > 0.5).astype(np.int8)
    return out

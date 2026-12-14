#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Family A (SW2 & KPL causal tape comovement) & Family B (KPL history, SW2 purity, MAINOP, ZSXQ)."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from auth_pit_common import (
    CB_PQ,
    DAILY_PQ,
    DELISTED_PQ,
    KPL_JSONL,
    SFC_PQ,
    STYLE_NOISE_PLATES,
    SW2_PQ,
    ZSXQ_PQ,
    get_plate_keywords,
    norm_plate,
    rolling_corr_shift1,
    rolling_max_shift0,
)


def load_panel_and_returns(cutoff: str) -> dict[str, Any]:
    """Load SFC skeleton (2021..cutoff) + 2020-06..2020-12 daily warmup for causal rolling windows."""
    sfc = pd.read_parquet(
        SFC_PQ,
        columns=["date", "code6", "mkt", "is_st", "listed_days", "close", "amt_yi", "ret", "is_zt", "fund_cnt_strict_pit"],
        filters=[("date", "<=", cutoff)],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["date", "code6"], kind="mergesort").drop_duplicates(["date", "code6"], keep="first").reset_index(drop=True)

    sfc_dates = sorted(sfc["date"].unique())
    codes = sorted(sfc["code6"].unique())
    c2j = {c: i for i, c in enumerate(codes)}
    N = len(codes)

    # Load 2020-06-01..2021-01-05 warmup prices from a_daily + a_delisted_daily
    w_frames = []
    for pq_p in (DAILY_PQ, DELISTED_PQ):
        d = pd.read_parquet(
            pq_p,
            columns=["date", "ticker", "adj_close", "amount"],
            filters=[("date", ">=", pd.Timestamp("2020-06-01")), ("date", "<", pd.Timestamp("2021-01-04"))],
        )
        d = d[~d["ticker"].astype(str).str.endswith(".BJ")].copy()
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        d["code6"] = d["ticker"].astype(str).str[:6]
        w_frames.append(d[["date", "code6", "adj_close", "amount"]])
    w_all = pd.concat(w_frames, ignore_index=True).sort_values(["code6", "date"]).drop_duplicates(["date", "code6"])
    w_all["pre_adj"] = w_all.groupby("code6")["adj_close"].shift(1)
    w_all["ret"] = np.where(
        (w_all["adj_close"] > 0) & (w_all["pre_adj"] > 0) & (w_all["amount"] > 0),
        w_all["adj_close"] / w_all["pre_adj"] - 1.0,
        np.nan,
    )
    w_all = w_all[w_all["date"] >= "2020-06-15"].copy()
    w_mkt_map = w_all.groupby("date")["ret"].mean().to_dict()
    w = w_all[w_all["code6"].isin(c2j)].copy()

    warm_dates = sorted(d for d in w_all["date"].unique() if d < sfc_dates[0])
    ext_dates = warm_dates + sfc_dates
    T_ext = len(ext_dates)
    i21 = len(warm_dates)
    d2t = {d: i for i, d in enumerate(ext_dates)}

    ret_mat = np.full((T_ext, N), np.nan, dtype=np.float64)
    zt_mat = np.zeros((T_ext, N), dtype=bool)

    wt = w["date"].map(d2t).to_numpy(np.int32)
    wj = w["code6"].map(c2j).to_numpy(np.int32)
    ret_mat[wt, wj] = w["ret"].to_numpy(np.float64)
    zt_mat[wt, wj] = w["ret"].fillna(0.0).to_numpy(np.float64) >= 0.095

    st = sfc["date"].map(d2t).to_numpy(np.int32)
    sj = sfc["code6"].map(c2j).to_numpy(np.int32)
    trad = (sfc["close"].fillna(0.0).to_numpy(np.float64) > 0) & (sfc["amt_yi"].fillna(0.0).to_numpy(np.float64) > 0) & np.isfinite(sfc["ret"].to_numpy(np.float64))
    s_ret = np.where(trad, sfc["ret"].to_numpy(np.float64), np.nan)
    ret_mat[st, sj] = s_ret
    zt_mat[st, sj] = sfc["is_zt"].fillna(False).to_numpy(bool) & trad

    mkt_mean = np.nanmean(ret_mat, axis=1, keepdims=True)
    for dt_w, i_w in d2t.items():
        if i_w < i21 and dt_w in w_mkt_map and np.isfinite(w_mkt_map[dt_w]):
            mkt_mean[i_w, 0] = float(w_mkt_map[dt_w])
    ex_ret = (ret_mat - mkt_mean).astype(np.float64)

    return {
        "sfc": sfc, "sfc_dates": sfc_dates, "ext_dates": ext_dates, "d2t": d2t,
        "codes": codes, "c2j": c2j, "N": N, "T_ext": T_ext, "i21": i21,
        "st": st, "sj": sj, "ret_mat": ret_mat, "ex_ret": ex_ret, "zt_mat": zt_mat,
    }


def _build_sw2014_crosswalk(sw_df: pd.DataFrame) -> dict[str, str]:
    sw21 = sw_df[sw_df["is_sw2021"].fillna(False)]
    sw14 = sw_df[~sw_df["is_sw2021"].fillna(False)]
    if sw21.empty or sw14.empty:
        return {}
    sw21_top = sw21.sort_values(["code", "start_date"]).drop_duplicates("code", keep="first")[["code", "sw2"]].rename(columns={"sw2": "sw2_21"})
    sw14_top = sw14.sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    m = sw14_top.merge(sw21_top, on="code", how="inner")
    m = m[m["sw2_21"].notna() & m["industry_code"].notna()]
    if m.empty:
        return {}
    cw = (
        m.groupby(["industry_code", "sw2_21"]).size().reset_index(name="cnt")
        .sort_values(["industry_code", "cnt", "sw2_21"], ascending=[True, False, True], kind="mergesort")
        .drop_duplicates("industry_code", keep="first")
    )
    return dict(zip(cw["industry_code"].astype(str), cw["sw2_21"].astype(str)))


def compute_sw2_tape_features(
    ctx: dict[str, Any], cutoff: str
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, list[tuple[str, str, int]]]]:
    """Compute strictly < date SW2 PIT sector comovement & return (features_dict, sw2_id_mat, all_sw_lookup)."""
    ext_dates = ctx["ext_dates"]
    T_ext, N = ctx["T_ext"], ctx["N"]
    c2j = ctx["c2j"]
    ex_ret, zt_mat = ctx["ex_ret"], ctx["zt_mat"]
    i21 = ctx["i21"]

    sw = pd.read_parquet(SW2_PQ)
    sw["code"] = sw["code"].astype(str).str.zfill(6)
    sw["start_date"] = sw["start_date"].astype(str).str[:10]
    sw["end_date"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw = sw[sw["start_date"] <= cutoff].copy()
    xwalk = _build_sw2014_crosswalk(sw)
    sw["sw2_res"] = sw["sw2"].fillna(sw["industry_code"].astype(str).map(xwalk))
    sw = sw[sw["sw2_res"].notna()].sort_values(["code", "start_date", "sw2_res"], kind="mergesort").copy()

    sw_names = sorted(sw["sw2_res"].unique())
    s2id = {s: idx for idx, s in enumerate(sw_names)}
    S = len(sw_names)

    sw2_id = np.full((T_ext, N), -1, dtype=np.int16)
    d_arr = np.array(ext_dates, dtype="<U10")
    all_sw_lookup: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    for r in sw.itertuples(index=False):
        sid = s2id[r.sw2_res]
        all_sw_lookup[r.code].append((r.start_date, r.end_date, sid))
        j = c2j.get(r.code)
        if j is not None:
            t0 = int(np.searchsorted(d_arr, r.start_date, side="left"))
            t1 = int(np.searchsorted(d_arr, r.end_date, side="right"))
            if t1 > t0:
                sw2_id[t0:t1, j] = sid

    # Compute leave-one-out SW2 sector excess return matrix & sector index
    sw2_idx = np.full((T_ext, S), np.nan, dtype=np.float64)
    sw2_loo = np.full((T_ext, N), np.nan, dtype=np.float64)
    valid_ex = np.isfinite(ex_ret)
    ex0 = np.where(valid_ex, ex_ret, 0.0).astype(np.float64)

    for sid in range(S):
        mask = sw2_id == sid
        if not mask.any():
            continue
        cnt = (mask & valid_ex).sum(axis=1)
        ssum = (mask * ex0).sum(axis=1)
        ok_d = cnt >= 3
        idx_s = np.full(T_ext, np.nan, dtype=np.float64)
        idx_s[ok_d] = ssum[ok_d] / cnt[ok_d]
        sw2_idx[:, sid] = idx_s
        # Leave-one-out for members
        cnt_m = np.where(valid_ex, cnt[:, None] - 1, cnt[:, None])
        sum_m = np.where(valid_ex, ssum[:, None] - ex0, ssum[:, None])
        loo_s = np.where((cnt_m >= 2) & mask, sum_m / np.maximum(cnt_m, 1), np.nan)
        sw2_loo = np.where(mask, loo_s, sw2_loo)

    c20 = rolling_corr_shift1(ex_ret, sw2_loo, 20, 15)
    c60 = rolling_corr_shift1(ex_ret, sw2_loo, 60, 20)
    c120 = rolling_corr_shift1(ex_ret, sw2_loo, 120, 30)
    mc20 = rolling_max_shift0(c20, 101)

    # Top-15 surge days in strictly [t-120..t-1]
    top15_ex = np.full((T_ext, N), np.nan, dtype=np.float32)
    top15_zt = np.full((T_ext, N), np.nan, dtype=np.float32)
    for sid in range(S):
        idx_s = sw2_idx[:, sid]
        for t in range(i21, T_ext):
            lo = max(0, t - 120)
            w_s = idx_s[lo:t]
            fin = np.flatnonzero(np.isfinite(w_s))
            if len(fin) < 10:
                continue
            k = min(15, len(fin))
            top_local = fin[np.argpartition(w_s[fin], -k)[-k:]] + lo
            cols = np.flatnonzero(sw2_id[t - 1] == sid)
            if len(cols) == 0:
                continue
            sub_ex = ex_ret[top_local][:, cols]
            sub_zt = zt_mat[top_local][:, cols]
            v_cnt = np.isfinite(sub_ex).sum(axis=0)
            ok_c = v_cnt >= 5
            if ok_c.any():
                c_ok = cols[ok_c]
                top15_ex[t, c_ok] = (np.nanmean(sub_ex[:, ok_c], axis=0) * 100.0).astype(np.float32)
                top15_zt[t, c_ok] = (np.where(np.isfinite(sub_ex[:, ok_c]), sub_zt[:, ok_c], 0.0).sum(axis=0) / v_cnt[ok_c]).astype(np.float32)

    st, sj = ctx["st"], ctx["sj"]
    feats = {
        "sw2_ex_corr_60d": c60[st, sj],
        "sw2_ex_corr_120d": c120[st, sj],
        "sw2_max_20d_corr_120d": mc20[st, sj],
        "sw2_top15_ex_ret_120d": top15_ex[st, sj],
        "sw2_top15_zt_rate_120d": top15_zt[st, sj],
    }
    sw2_internals = {
        "sw2_id": sw2_id, "sw2_names": sw_names, "sw2_idx": sw2_idx,
        "sw2_c20_own": c20, "sw2_c60_own": c60, "all_sw_lookup": all_sw_lookup,
    }
    return feats, sw2_internals


def compute_kpl_tape_and_family_b(
    ctx: dict[str, Any],
    sw2_id: np.ndarray,
    all_sw_lookup: dict[str, list[tuple[str, str, int]]],
    cutoff: str,
) -> dict[str, np.ndarray]:
    """Compute strictly < date KPL tape comovement (Family A2) + KPL history/purity/MAINOP/ZSXQ (Family B)."""
    ext_dates, d2t = ctx["ext_dates"], ctx["d2t"]
    T_ext, N, i21 = ctx["T_ext"], ctx["N"], ctx["i21"]
    c2j, st, sj = ctx["c2j"], ctx["st"], ctx["sj"]
    ex_ret, zt_mat = ctx["ex_ret"], ctx["zt_mat"]

    # 1) Load KPL <= cutoff (from 2018-04-03)
    kpl_raw: dict[str, list[tuple[int, str]]] = {}
    kpl_raw_codes: dict[str, list[tuple[str, str]]] = {}
    all_plates_set: set[str] = set()
    with open(KPL_JSONL, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            dt = str(obj["date"])[:10]
            if dt > cutoff:
                continue
            day_items: list[tuple[int, str]] = []
            day_codes: list[tuple[str, str]] = []
            seen_jp: set[tuple[int, str]] = set()
            seen_cp: set[tuple[str, str]] = set()
            for p in obj.get("plates", []):
                pn = norm_plate(p.get("plate", ""))
                if not pn or pn in STYLE_NOISE_PLATES or len(pn) < 2:
                    continue
                for s_row in p.get("stocks", []):
                    c6 = str(s_row[0]).zfill(6)
                    if (c6, pn) not in seen_cp:
                        seen_cp.add((c6, pn))
                        day_codes.append((c6, pn))
                        all_plates_set.add(pn)
                    j = c2j.get(c6)
                    if j is not None and (j, pn) not in seen_jp:
                        seen_jp.add((j, pn))
                        day_items.append((j, pn))
            if day_items:
                kpl_raw[dt] = day_items
            if day_codes:
                kpl_raw_codes[dt] = day_codes

    plates = sorted(all_plates_set)
    p2id = {p: i for i, p in enumerate(plates)}
    P = len(plates)
    cal_all = sorted(set(kpl_raw_codes.keys()) | set(ext_dates))
    u_map = {d: i for i, d in enumerate(cal_all)}
    U = len(cal_all)
    ext_to_u = np.array([u_map[d] for d in ext_dates], dtype=np.int32)

    # Plate birth strictly causal (earliest u where plate appeared)
    plate_birth_u = np.full(P, U, dtype=np.int32)
    stock_events: list[list[tuple[int, int]]] = [[] for _ in range(N)]
    plate_day_members: dict[tuple[int, int], list[int]] = defaultdict(list)
    plate_u_codes: list[list[tuple[int, str]]] = [[] for _ in range(P)]

    for dt, c_items in kpl_raw_codes.items():
        u = u_map[dt]
        for c6, pn in c_items:
            pid = p2id[pn]
            if u < plate_birth_u[pid]:
                plate_birth_u[pid] = u
            plate_u_codes[pid].append((u, c6))
    for pid in range(P):
        plate_u_codes[pid].sort()

    for dt, items in kpl_raw.items():
        u = u_map[dt]
        for j, pn in items:
            pid = p2id[pn]
            stock_events[j].append((u, pid))
            plate_day_members[(u, pid)].append(j)
    for j in range(N):
        if stock_events[j]:
            stock_events[j].sort()

    # Outputs on (T_ext, N)
    prim_pid = np.full((T_ext, N), -1, dtype=np.int16)
    kpl_on_t1 = np.zeros((T_ext, N), dtype=np.int8)
    cnt_180 = np.zeros((T_ext, N), dtype=np.int16)
    cnt_365 = np.zeros((T_ext, N), dtype=np.int16)
    first_lbl = np.zeros((T_ext, N), dtype=np.int8)
    dist_180 = np.zeros((T_ext, N), dtype=np.int16)
    focus_180 = np.zeros((T_ext, N), dtype=np.float32)
    pioneer = np.zeros((T_ext, N), dtype=np.float32)

    # Fast causal per-stock scan over ext_dates[i21..T_ext-1]
    for j in range(N):
        evs = stock_events[j]
        if not evs:
            continue
        first_u_p: dict[int, int] = {}
        evs_u = [e[0] for e in evs]
        evs_p = [e[1] for e in evs]
        n_ev = len(evs)
        ptr_hi = 0
        for t in range(i21, T_ext):
            u_t = int(ext_to_u[t])
            u_t1 = int(ext_to_u[t - 1])
            while ptr_hi < n_ev and evs_u[ptr_hi] < u_t:
                pid_x = evs_p[ptr_hi]
                if pid_x not in first_u_p:
                    first_u_p[pid_x] = evs_u[ptr_hi]
                ptr_hi += 1
            if ptr_hi == 0 or evs_u[ptr_hi - 1] < u_t - 180:
                continue
            # Scan backwards inside 365d window
            c180: dict[int, int] = defaultdict(int)
            c365: dict[int, int] = defaultdict(int)
            c365_pre1: dict[int, int] = defaultdict(int)
            t1_pids: list[int] = []
            last_pid = -1
            tot_180 = 0
            k = ptr_hi - 1
            while k >= 0 and evs_u[k] >= u_t - 365:
                uk, pk = evs_u[k], evs_p[k]
                c365[pk] += 1
                if uk < u_t1:
                    c365_pre1[pk] += 1
                if uk >= u_t - 180:
                    c180[pk] += 1
                    tot_180 += 1
                    if last_pid == -1:
                        last_pid = pk
                    if uk == u_t1:
                        t1_pids.append(pk)
                k -= 1
            if t1_pids:
                kpl_on_t1[t, j] = 1
                best_p = max(t1_pids, key=lambda p_: c180[p_])
                if c365_pre1[best_p] == 0:
                    first_lbl[t, j] = 1
            else:
                best_p = last_pid
            prim_pid[t, j] = best_p
            cnt_180[t, j] = c180[best_p]
            cnt_365[t, j] = c365[best_p]
            dist_180[t, j] = len(c180)
            focus_180[t, j] = float(c180[best_p] / max(tot_180, 1))
            lag_birth = max(0, first_u_p[best_p] - int(plate_birth_u[best_p]))
            pioneer[t, j] = float(1.0 / (1.0 + np.log1p(lag_birth)))


    # 2) SW2 purity in primary KPL theme + Causal KPL plate tape index (strictly < t)
    # Build causal plate membership over ext_dates: plate_pool[u, pid] = stocks seen in pid in [u-180..u-1]
    sw2_purity = np.full((T_ext, N), np.nan, dtype=np.float32)
    kpl_c20 = np.full((T_ext, N), np.nan, dtype=np.float32)
    kpl_c60 = np.full((T_ext, N), np.nan, dtype=np.float32)
    kpl_c120 = np.full((T_ext, N), np.nan, dtype=np.float32)
    kpl_mc20 = np.full((T_ext, N), np.nan, dtype=np.float32)
    kpl_t15_ex = np.full((T_ext, N), np.nan, dtype=np.float32)
    kpl_t15_zt = np.full((T_ext, N), np.nan, dtype=np.float32)
    kpl_idx_mat = np.full((T_ext, P), np.nan, dtype=np.float64)

    valid_ex = np.isfinite(ex_ret)
    ex0 = np.where(valid_ex, ex_ret, 0.0).astype(np.float64)

    # Pre-index plate appearances on u for fast per-plate build
    plate_u_stocks: list[list[tuple[int, int]]] = [[] for _ in range(P)]
    for (u, pid), js in plate_day_members.items():
        for j in js:
            plate_u_stocks[pid].append((u, j))
    for pid in range(P):
        plate_u_stocks[pid].sort()

    for pid in range(P):
        evs_p = plate_u_stocks[pid]
        if not evs_p:
            continue
        has_pid_mask = prim_pid[i21:] == pid

        # Build causal member matrix M_pool (T_ext, N) for plate pid strictly < ext_t
        pool_mask_ext = np.zeros((T_ext, N), dtype=bool)
        t1_members_by_t: dict[int, list[int]] = {}
        last_seen_j: dict[int, int] = {}
        ep_ptr = 0
        n_ep = len(evs_p)
        for t in range(T_ext):
            u_t = int(ext_to_u[t])
            u_t1 = int(ext_to_u[t - 1]) if t > 0 else -1
            t1_list: list[int] = []
            while ep_ptr < n_ep and evs_p[ep_ptr][0] < u_t:
                ue, je = evs_p[ep_ptr]
                last_seen_j[je] = ue
                if ue == u_t1:
                    t1_list.append(je)
                ep_ptr += 1
            if t >= i21 and len(t1_list) >= 5:
                t1_members_by_t[t] = t1_list
            cutoff_u = u_t - 180
            active_js = [je for je, lu in last_seen_j.items() if lu >= cutoff_u]
            if active_js:
                pool_mask_ext[t, active_js] = True

        # Causal plate index on ext_dates
        cnt_p = (pool_mask_ext & valid_ex).sum(axis=1)
        sum_p = (pool_mask_ext * ex0).sum(axis=1)
        ok_p = cnt_p >= 3
        p_idx = np.full(T_ext, np.nan, dtype=np.float64)
        p_idx[ok_p] = sum_p[ok_p] / cnt_p[ok_p]
        kpl_idx_mat[:, pid] = p_idx

        if not has_pid_mask.any():
            continue
        cand_js = np.flatnonzero(has_pid_mask.any(axis=0))
        K_c = len(cand_js)

        sub_ex = ex_ret[:, cand_js]
        sub_zt = zt_mat[:, cand_js]
        sub_pool = pool_mask_ext[:, cand_js]
        sub_v = np.isfinite(sub_ex)
        cnt_loo = np.where(sub_pool & sub_v, cnt_p[:, None] - 1, cnt_p[:, None])
        sum_loo = np.where(sub_pool & sub_v, sum_p[:, None] - np.where(sub_v, sub_ex, 0.0), sum_p[:, None])
        p_loo = np.where(cnt_loo >= 2, sum_loo / np.maximum(cnt_loo, 1), np.nan)

        rc20 = rolling_corr_shift1(sub_ex, p_loo, 20, 10)
        rc60 = rolling_corr_shift1(sub_ex, p_loo, 60, 15)
        rc120 = rolling_corr_shift1(sub_ex, p_loo, 120, 20)
        rmc20 = rolling_max_shift0(rc20, 101)

        # Track causal all-code pool for SW2 purity (independent of sfc code universe)
        evs_c = plate_u_codes[pid]
        t1_codes_by_t: dict[int, list[str]] = {}
        pool_codes_by_t: dict[int, list[str]] = {}
        last_seen_c: dict[str, int] = {}
        ec_ptr = 0
        n_ec = len(evs_c)
        for t in range(T_ext):
            u_t = int(ext_to_u[t])
            u_t1 = int(ext_to_u[t - 1]) if t > 0 else -1
            t1_c: list[str] = []
            while ec_ptr < n_ec and evs_c[ec_ptr][0] < u_t:
                ue, ce = evs_c[ec_ptr]
                last_seen_c[ce] = ue
                if ue == u_t1:
                    t1_c.append(ce)
                ec_ptr += 1
            if t >= i21 and (prim_pid[t, cand_js] == pid).any():
                if len(t1_c) >= 5:
                    t1_codes_by_t[t] = t1_c
                else:
                    cutoff_u = u_t - 180
                    pool_codes_by_t[t] = [ce for ce, lu in last_seen_c.items() if lu >= cutoff_u]

        def _sw_of(c6_s: str, d_s: str) -> int:
            recs = all_sw_lookup.get(c6_s)
            if not recs:
                return -1
            ans = -1
            for sd, ed, sid in recs:
                if sd <= d_s <= ed:
                    ans = sid
            return ans

        # Assign back where prim_pid[t, cand_js] == pid and compute top15 & sw2_purity
        for t in range(i21, T_ext):
            m_t = prim_pid[t, cand_js] == pid
            if not m_t.any():
                continue
            sel_local = np.flatnonzero(m_t)
            sel_js = cand_js[sel_local]
            kpl_c20[t, sel_js] = rc20[t, sel_local]
            kpl_c60[t, sel_js] = rc60[t, sel_local]
            kpl_c120[t, sel_js] = rc120[t, sel_local]
            kpl_mc20[t, sel_js] = rmc20[t, sel_local]

            # SW2 purity in theme (using all KPL member codes <= cutoff)
            ref_codes = t1_codes_by_t.get(t) or pool_codes_by_t.get(t, [])
            if len(ref_codes) > 0:
                d_prev = ext_dates[t - 1]
                valid_sw = np.array([sw_v for c6_m in ref_codes if (sw_v := _sw_of(c6_m, d_prev)) >= 0], dtype=np.int16)
                if len(valid_sw) > 0:
                    j_sw = sw2_id[t - 1, sel_js]
                    for idx_x, jx in enumerate(sel_js):
                        if j_sw[idx_x] >= 0:
                            sw2_purity[t, jx] = float((valid_sw == j_sw[idx_x]).mean())

            # Top-15 surge days of p_idx in [t-120..t-1]
            lo = max(0, t - 120)
            w_p = p_idx[lo:t]
            fin = np.flatnonzero(np.isfinite(w_p))
            if len(fin) >= 10:
                k_top = min(15, len(fin))
                top_local = fin[np.argpartition(w_p[fin], -k_top)[-k_top:]] + lo
                s_ex_t = ex_ret[top_local][:, sel_js]
                s_zt_t = zt_mat[top_local][:, sel_js]
                vc = np.isfinite(s_ex_t).sum(axis=0)
                ok_c = vc >= 5
                if ok_c.any():
                    js_ok = sel_js[ok_c]
                    kpl_t15_ex[t, js_ok] = (np.nanmean(s_ex_t[:, ok_c], axis=0) * 100.0).astype(np.float32)
                    kpl_t15_zt[t, js_ok] = (np.where(np.isfinite(s_ex_t[:, ok_c]), s_zt_t[:, ok_c], 0.0).sum(axis=0) / vc[ok_c]).astype(np.float32)


    # 3) Compute kpl_market_core_tier & plate names array
    tier = np.full((T_ext, N), -1, dtype=np.int8)
    has_k = prim_pid >= 0
    tier[has_k] = 1
    m0 = has_k & (kpl_mc20 < 0.30) & (kpl_c60 < 0.15) & (kpl_c20 < 0.25)
    m2 = has_k & ((kpl_c120 >= 0.45) | (kpl_mc20 >= 0.60))
    m3 = has_k & ((kpl_c20 >= 0.45) & ((kpl_t15_ex >= 2.5) | (kpl_t15_zt >= 0.20)))
    m4 = has_k & (((kpl_c120 >= 0.45) & (kpl_c20 >= 0.40)) | ((kpl_c60 >= 0.50) & (kpl_c20 >= 0.45)))
    tier[m0] = 0
    tier[m2] = 2
    tier[m3] = 3
    tier[m4] = 4

    # 4) Causal MAINOP & IR_REPORT_CONCEPT_MENTION_PIT matching (strictly pit_avail_date < date)
    cb = pd.read_parquet(
        CB_PQ,
        columns=["record_type", "pit_avail_date", "report_date", "code", "item_name", "revenue_pct", "mainop_type"],
    )
    cb["pdate"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["pdate"] <= cutoff].copy()
    cb["j"] = cb["code"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    cb = cb[cb["j"] >= 0].copy()

    plate_kw_map = {pid: get_plate_keywords(p) for pid, p in enumerate(plates)}
    d_arr = np.array(ext_dates, dtype="<U10")

    # MAINOP_PRODUCT_PIT: use mainop_type == '2' (product breakdown) if available per filing
    mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
    mp = mp[mp["item_name"].notna()].copy()
    mp["rdate"] = mp["report_date"].astype(str).str[:10]
    mp["is_prod"] = (mp["mainop_type"].astype(str) == "2").astype(np.int8)
    mp = mp.sort_values(["j", "pdate", "rdate", "is_prod"], ascending=[True, True, True, False])

    mainop_top1 = np.full((T_ext, N), np.nan, dtype=np.float32)
    mainop_match = np.zeros((T_ext, N), dtype=np.float32)
    mainop_rev_only = np.zeros((T_ext, N), dtype=np.float32)
    mainop_new_match = np.zeros((T_ext, N), dtype=np.int8)

    for j_val, grp in mp.groupby("j", sort=False):
        j_int = int(j_val)
        snaps: list[tuple[int, float, list[tuple[str, float, bool]]]] = []
        prior_prods: set[str] = set()
        for pdt, g2 in grp.groupby("pdate", sort=True):
            t_avail = int(np.searchsorted(d_arr, pdt, side="right"))
            if t_avail >= T_ext:
                continue
            latest_r = g2["rdate"].max()
            g3 = g2[g2["rdate"] == latest_r]
            if (g3["is_prod"] == 1).any():
                g3 = g3[g3["is_prod"] == 1]
            has_prior = len(prior_prods) > 0
            prods = [
                (
                    str(r.item_name),
                    float(r.revenue_pct) if pd.notna(r.revenue_pct) else 0.0,
                    bool(has_prior and str(r.item_name) not in prior_prods),
                )
                for r in g3.itertuples(index=False)
            ]
            for nm, _, _ in prods:
                prior_prods.add(nm)
            prods_valid = [x[1] for x in prods if str(x[0]) not in ("其他", "其他业务", "合计") and x[1] > 0]
            top1_v = max(prods_valid) if prods_valid else (max((x[1] for x in prods), default=np.nan))
            snaps.append((t_avail, float(top1_v) if np.isfinite(top1_v) else np.nan, prods))
        if not snaps:
            continue
        for idx_s, (t0, top1_v, prods) in enumerate(snaps):
            t1 = snaps[idx_s + 1][0] if idx_s + 1 < len(snaps) else T_ext
            lo_t = max(i21, t0)
            if lo_t >= t1:
                continue
            mainop_top1[lo_t:t1, j_int] = top1_v
            pids_slice = prim_pid[lo_t:t1, j_int]
            for pid_u in np.unique(pids_slice):
                if pid_u < 0:
                    continue
                kws = plate_kw_map[int(pid_u)]
                best_m = 0.0
                best_pct = 0.0
                is_new_m = False
                for nm, pct, is_nw in prods:
                    if any(kw in nm for kw in kws):
                        best_m = max(best_m, max(0.05, pct))
                        best_pct = max(best_pct, pct)
                        if is_nw:
                            is_new_m = True
                if best_m > 0.0:
                    mask_u = pids_slice == pid_u
                    mainop_match[lo_t:t1, j_int][mask_u] = min(1.0, best_m)
                    mainop_rev_only[lo_t:t1, j_int][mask_u] = min(1.0, best_pct)
                    if is_new_m:
                        mainop_new_match[lo_t:t1, j_int][mask_u] = 1

    # IR_REPORT_CONCEPT_MENTION_PIT positive boost
    irm = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"].copy()
    irm["t_avail"] = np.searchsorted(d_arr, irm["pdate"].to_numpy("<U10"), side="right")
    irm = irm[irm["t_avail"] < T_ext]
    for j_val, grp in irm.groupby("j", sort=False):
        j_int = int(j_val)
        items_t = sorted(zip(grp["t_avail"].to_numpy(np.int32), grp["item_name"].astype(str)))
        seen_terms: set[str] = set()
        ptr = 0
        for t in range(i21, T_ext):
            while ptr < len(items_t) and items_t[ptr][0] <= t:
                seen_terms.add(items_t[ptr][1])
                ptr += 1
            pid_v = int(prim_pid[t, j_int])
            if pid_v >= 0 and seen_terms:
                kws = plate_kw_map[pid_v]
                if any(kw in term for term in seen_terms for kw in kws):
                    mainop_match[t, j_int] = min(1.0, float(mainop_match[t, j_int]) + 0.15)

    # 5) ZSXQ theme hits 60d (2025-02-14+ ONLY, NaN before 2025-02-14!)
    zsxq_60 = np.full((T_ext, N), np.nan, dtype=np.float32)
    z_start = int(np.searchsorted(d_arr, "2025-02-14", side="left"))
    if z_start < T_ext and ZSXQ_PQ.exists():
        zs = pd.read_parquet(ZSXQ_PQ, columns=["code6", "activation_date"])
        zs["adate"] = zs["activation_date"].astype(str).str[:10]
        zs = zs[zs["adate"] <= cutoff].copy()
        zs["j"] = zs["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
        zs = zs[zs["j"] >= 0].copy()
        # Causal: activation_date < date[t], so available from t_avail = searchsorted(d_arr, adate, 'right')
        zs["ta"] = np.searchsorted(d_arr, zs["adate"].to_numpy("<U10"), side="right")
        zs = zs[zs["ta"] < T_ext]
        z_day = np.zeros((T_ext, N), dtype=np.float32)
        if len(zs):
            np.add.at(z_day, (zs["ta"].to_numpy(np.int32), zs["j"].to_numpy(np.int32)), 1.0)
        z_roll = pd.DataFrame(z_day).rolling(60, min_periods=1).sum().to_numpy(np.float32)
        zsxq_60[z_start:] = z_roll[z_start:]

    p_names_arr = np.array([""] + plates, dtype=object)
    prim_names = p_names_arr[prim_pid[st, sj] + 1]

    return {
        "kpl_ex_corr_20d": kpl_c20[st, sj],
        "kpl_ex_corr_60d": kpl_c60[st, sj],
        "kpl_ex_corr_120d": kpl_c120[st, sj],
        "kpl_max_20d_corr_120d": kpl_mc20[st, sj],
        "kpl_top15_ex_ret_120d": kpl_t15_ex[st, sj],
        "kpl_top15_zt_rate_120d": kpl_t15_zt[st, sj],
        "kpl_market_core_tier": tier[st, sj],
        "kpl_primary_plate": prim_names,
        "kpl_on_t1": kpl_on_t1[st, sj],
        "kpl_theme_cnt_180d": cnt_180[st, sj],
        "kpl_theme_cnt_365d": cnt_365[st, sj],
        "kpl_is_first_label": first_lbl[st, sj],
        "kpl_distinct_plates_180d": dist_180[st, sj],
        "kpl_theme_focus_180d": focus_180[st, sj],
        "kpl_early_pioneer": pioneer[st, sj],
        "sw2_purity_in_theme": sw2_purity[st, sj],
        "mainop_top1_rev_pct": mainop_top1[st, sj],
        "mainop_match_kpl": mainop_match[st, sj],
        "mainop_match_rev_pct": mainop_rev_only[st, sj],
        "mainop_new_match_kpl": mainop_new_match[st, sj],
        "zsxq_theme_hits_60d": zsxq_60[st, sj],
        "prim_pid_mat": prim_pid,
        "plates": plates,
        "kpl_idx_mat": kpl_idx_mat,
        "kpl_c20_own": kpl_c20,
        "kpl_c60_own": kpl_c60,
        "kpl_c120_own": kpl_c120,
        "mainop_match_mat": mainop_match,
        "mainop_rev_only_mat": mainop_rev_only,
        "mainop_new_match_mat": mainop_new_match,
        "sw2_purity_mat": sw2_purity,
    }

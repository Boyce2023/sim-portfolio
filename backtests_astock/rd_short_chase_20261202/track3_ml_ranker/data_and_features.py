#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Track 3: Strictly PIT Dataset & 34-Feature Builder for Short-Term High-Momentum Chase
& Pullback Re-acceleration (2021-01-01 .. 2026-11-30, zero survivorship/lookahead bias).
"""
from __future__ import annotations

import json
import sys
import time
from bisect import bisect_right
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = SIM / "backtests_astock/rd_short_chase_20261202/track3_ml_ranker"
SW_PARQUET = SIM / "backtests_astock/inst_beta_20261127/data_patches/sw_2021_pit_clean.parquet"

MODEL_FEATURES = [
    "ret_1d", "ret_20d", "pos180", "pos180_bell", "brk180_dist",
    "ma5_dist", "ma20_dist", "ma20_ma60_spread", "pb_vol_shrink", "reaccel_vol_ratio",
    "clv_T", "upper_shadow_T", "is_zt_T", "is_20cm", "turn_T",
    "turn_surge_5v20", "amt_rank_pct", "log_float_mv", "volat_20d",
    "intra_sw2_r20_pct", "intra_sw2_r60_pct", "sw2_rk_r5_pct", "sw2_zt_peers",
    "kpl_best_5d_heat", "kpl_peer_zt_cnt", "double_hottest_flag", "abn_headroom_min",
    "mkt_20cm_zt_cnt", "mkt_dt_nuke_cnt", "mkt_prev_zt_prem",
    "open_gap_T1", "fund_hold_qoq", "margin_rz_5d_chg", "s5a_trap_risk",
]


def _xs_rank_norm(mat: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Per-day cross-sectional percentile rank centered to [-0.5, +0.5] (zero lookahead)."""
    out = np.full(mat.shape, np.nan, dtype=np.float32)
    for t in range(mat.shape[0]):
        m = valid_mask[t] & np.isfinite(mat[t])
        cnt = int(m.sum())
        if cnt < 2:
            continue
        vals = mat[t, m].astype(np.float64)
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float64)
        ranks[order] = np.arange(cnt, dtype=np.float64)
        # Average ties cleanly via pandas-free rank
        _, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
        cum = np.cumsum(counts)
        avg_rank = cum - (counts + 1) / 2.0
        out[t, m] = (avg_rank[inv] / max(cnt - 1, 1) - 0.5).astype(np.float32)
    return out


def _load_sw2_matrix(dates: list[str], tickers: list[str]) -> tuple[np.ndarray, int]:
    """Build strictly PIT SW2 industry ID matrix (T, N) using start_date <= date."""
    sw = pd.read_parquet(SW_PARQUET)
    sw21 = sw[sw["is_sw2021"]]
    xwalk = (
        sw21[["industry_code", "sw2"]].dropna().drop_duplicates("industry_code")
        .set_index("industry_code")["sw2"].to_dict()
    )
    sw["sw2_res"] = sw["sw2"].fillna(sw["industry_code"].map(xwalk))
    sw = sw[sw["sw2_res"].notna()].sort_values(["code", "start_date"])
    sw2_names = sorted(sw["sw2_res"].unique())
    s2i = {nm: idx for idx, nm in enumerate(sw2_names)}
    unk_id = len(sw2_names)

    hist: dict[str, tuple[list[str], list[int]]] = {}
    for c6, sd, nm in zip(sw["code"], sw["start_date"], sw["sw2_res"]):
        c6s = str(c6).zfill(6)
        sds = str(sd)[:10]
        if c6s not in hist:
            hist[c6s] = ([], [])
        hist[c6s][0].append(sds)
        hist[c6s][1].append(s2i[nm])

    T, N = len(dates), len(tickers)
    mat = np.full((T, N), unk_id, dtype=np.int16)
    for j, tk in enumerate(tickers):
        c6 = tk[:6]
        if c6 not in hist:
            continue
        sds, ids = hist[c6]
        for t, d in enumerate(dates):
            pos = bisect_right(sds, d) - 1
            if pos >= 0:
                mat[t, j] = ids[pos]
    return mat, unk_id


def _load_kpl_features(
    dates: list[str], tickers: list[str], is_zt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal KPL heat & peer limit-up assists (T, N):
    returns (kpl_best_5d_heat [0..1], kpl_in_top8 [bool], kpl_peer_zt_cnt [float32])."""
    T, N = len(dates), len(tickers)
    d2i = {d: i for i, d in enumerate(dates)}
    c6_to_js: dict[str, list[int]] = {}
    for j, tk in enumerate(tickers):
        c6_to_js.setdefault(tk[:6], []).append(j)

    day_plates: dict[int, list[tuple[str, list[int]]]] = {}
    with open(DATA_DIR / "kpl_plates_2018_2026_merged.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            ti = d2i.get(str(obj["date"])[:10], -1)
            if ti < 0:
                continue
            plist = []
            for p in obj.get("plates", []):
                p_name = str(p.get("plate", "")).strip()
                js = []
                for s in p.get("stocks", []):
                    c6 = str(s[0]).zfill(6)
                    if c6 in c6_to_js:
                        js.extend(c6_to_js[c6])
                if p_name and js:
                    plist.append((p_name, js))
            day_plates[ti] = plist

    kpl_heat = np.zeros((T, N), dtype=np.float32)
    kpl_top8 = np.zeros((T, N), dtype=bool)
    kpl_peer_zt = np.zeros((T, N), dtype=np.float32)
    hist_5d: list[dict[str, int]] = []

    for t in range(T):
        today_list = day_plates.get(t, [])
        today_cnt = {nm: len(js) for nm, js in today_list}
        hist_5d.append(today_cnt)
        if len(hist_5d) > 5:
            hist_5d.pop(0)
        agg: dict[str, int] = {}
        for dc in hist_5d:
            for nm, cnt in dc.items():
                agg[nm] = agg.get(nm, 0) + cnt
        ranked = sorted(agg.items(), key=lambda x: (-x[1], x[0]))
        rk_map = {nm: idx + 1 for idx, (nm, _) in enumerate(ranked)}
        n_pl = max(len(ranked), 1)
        for nm, js in today_list:
            rk = rk_map.get(nm, 999)
            hval = float(max(0.0, 1.0 - (rk - 1) / max(min(n_pl, 20), 1)))
            zt_in_pl = int(sum(1 for jj in js if is_zt[t, jj]))
            for jj in js:
                if hval > kpl_heat[t, jj]:
                    kpl_heat[t, jj] = hval
                if rk <= 8:
                    kpl_top8[t, jj] = True
                peers = zt_in_pl - (1 if is_zt[t, jj] else 0)
                if peers > kpl_peer_zt[t, jj]:
                    kpl_peer_zt[t, jj] = float(peers)
    return kpl_heat, kpl_top8, kpl_peer_zt


def _load_fund_and_margin(
    dates: list[str], tickers: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly PIT fund_hold_qoq and margin_rz_5d_chg matrices (T, N) by pit_avail_date <= date."""
    T, N = len(dates), len(tickers)
    d2i = {d: i for i, d in enumerate(dates)}
    t2j = {t: j for j, t in enumerate(tickers)}

    fnd = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["secucode", "pit_avail_date", "hold_pct_float_qoq"],
    )
    fnd["pit_avail_date"] = pd.to_datetime(fnd["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    fnd = fnd[fnd["secucode"].isin(t2j)].sort_values(["secucode", "pit_avail_date"])
    f_hist: dict[int, tuple[list[str], list[float]]] = {}
    for tk, pdt, qoq in zip(fnd["secucode"], fnd["pit_avail_date"], fnd["hold_pct_float_qoq"]):
        jj = t2j[tk]
        if jj not in f_hist:
            f_hist[jj] = ([], [])
        f_hist[jj][0].append(pdt)
        f_hist[jj][1].append(0.0 if pd.isna(qoq) else float(qoq))
    fund_qoq = np.zeros((T, N), dtype=np.float32)
    for jj, (pds, vals) in f_hist.items():
        for t, d in enumerate(dates):
            pos = bisect_right(pds, d) - 1
            if pos >= 0:
                fund_qoq[t, jj] = vals[pos]

    mgn = pq.read_table(
        DATA_DIR / "a_margin_pit_2015_2026.parquet",
        columns=["secucode", "pit_avail_date", "rzye"],
    ).to_pandas()
    mgn["pit_avail_date"] = pd.to_datetime(mgn["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    mgn = mgn[(mgn["pit_avail_date"] >= "2019-12-01") & mgn["secucode"].isin(t2j)].copy()
    mgn = mgn.sort_values(["secucode", "pit_avail_date"]).drop_duplicates(["secucode", "pit_avail_date"], keep="last")
    # Strict causal 5-row lag on exchange pit_avail_date
    mgn["rz_5d_chg"] = mgn.groupby("secucode")["rzye"].pct_change(5).clip(-0.8, 3.0).fillna(0.0)
    mgn = mgn[mgn["pit_avail_date"].isin(d2i)]
    rz_mat = np.zeros((T, N), dtype=np.float32)
    rz_mat[mgn["pit_avail_date"].map(d2i).to_numpy(), mgn["secucode"].map(t2j).to_numpy()] = mgn["rz_5d_chg"].to_numpy(np.float32)
    return fund_qoq, rz_mat


def _compute_sw2_features(
    sw2: np.ndarray, unk_id: int, r5: np.ndarray, r20: np.ndarray, r60: np.ndarray,
    is_zt: np.ndarray, valid_mkt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute PIT SW2 5d rank pct, intra-SW2 20d/60d lead pct, and SW2 zt peer count."""
    T, N = sw2.shape
    sw2_rk_r5 = np.full((T, N), 0.5, dtype=np.float32)
    intra_r20 = np.full((T, N), 0.5, dtype=np.float32)
    intra_r60 = np.full((T, N), 0.5, dtype=np.float32)
    sw2_zt_peers = np.zeros((T, N), dtype=np.float32)

    for t in range(T):
        vm = valid_mkt[t] & (sw2[t] != unk_id)
        if int(vm.sum()) < 20:
            continue
        sids = sw2[t, vm].astype(np.int32)
        js = np.flatnonzero(vm)
        # Group by sw2 id
        order = np.argsort(sids, kind="mergesort")
        s_sorted = sids[order]
        j_sorted = js[order]
        uniq_s, starts, counts = np.unique(s_sorted, return_index=True, return_counts=True)
        sec_r5 = np.full(len(uniq_s), np.nan, dtype=np.float64)
        for idx_s, (st, cnt) in enumerate(zip(starts, counts)):
            if cnt < 3:
                continue
            grp_j = j_sorted[st : st + cnt]
            v5 = r5[t, grp_j]
            if np.isfinite(v5).sum() >= 3:
                sec_r5[idx_s] = float(np.nanmean(v5))
            zt_c = int(is_zt[t, grp_j].sum())
            sw2_zt_peers[t, grp_j] = np.maximum(0.0, float(zt_c) - is_zt[t, grp_j].astype(np.float32))
            for arr_src, arr_dst in ((r20, intra_r20), (r60, intra_r60)):
                vv = arr_src[t, grp_j]
                fin = np.isfinite(vv)
                if fin.sum() >= 3:
                    sub_j = grp_j[fin]
                    _, inv, c2 = np.unique(vv[fin], return_inverse=True, return_counts=True)
                    avg_rk = np.cumsum(c2) - (c2 + 1) / 2.0
                    arr_dst[t, sub_j] = (avg_rk[inv] / max(fin.sum() - 1, 1)).astype(np.float32)
        fin_sec = np.isfinite(sec_r5)
        if fin_sec.sum() >= 10:
            _, inv_s, cs_s = np.unique(sec_r5[fin_sec], return_inverse=True, return_counts=True)
            rk_s = (np.cumsum(cs_s) - (cs_s + 1) / 2.0)[inv_s] / max(fin_sec.sum() - 1, 1)
            rk_map = np.full(len(uniq_s), 0.5, dtype=np.float32)
            rk_map[fin_sec] = rk_s.astype(np.float32)
            for idx_s, (st, cnt) in enumerate(zip(starts, counts)):
                sw2_rk_r5[t, j_sorted[st : st + cnt]] = rk_map[idx_s]
    return sw2_rk_r5, intra_r20, intra_r60, sw2_zt_peers


def _simulate_exits(
    t: int, j: int, T_exec_limit: int,
    ao: np.ndarray, ac: np.ndarray, cl: np.ndarray, op: np.ndarray, hi: np.ndarray,
    lo: np.ndarray, vol: np.ndarray, zt_px: np.ndarray, dt_px: np.ndarray, is_zt: np.ndarray,
) -> dict:
    """Compute exact buyable T+1 open -> H1(T+2c), H2(T+3c), H3(T+4c), and DynTree exits with limit-down deferral."""
    t1 = t + 1
    if t1 > T_exec_limit or vol[t1, j] <= 0 or not np.isfinite(ao[t1, j]) or ao[t1, j] <= 0:
        return {}
    # Unbuyable one-word limit-up at T+1 open (or open sealed at zt_px)
    if np.isfinite(zt_px[t1, j]) and op[t1, j] >= zt_px[t1, j] - 0.005:
        return {}
    buy_px = float(ao[t1, j])

    def fixed_close_exit(target_offset: int) -> tuple[float, int]:
        d = t + target_offset
        if d > T_exec_limit:
            d = T_exec_limit
        while d < T_exec_limit:
            # Strict close limit-down deferral: if sealed at dt_px at close, cannot sell at close
            if (vol[d, j] > 0) and np.isfinite(ac[d, j]) and (not np.isfinite(dt_px[d, j]) or cl[d, j] > dt_px[d, j] + 0.005):
                break
            d += 1
        px_out = float(ac[d, j]) if np.isfinite(ac[d, j]) else buy_px
        return px_out / buy_px - 1.0, d

    ret_h1, ex_h1 = fixed_close_exit(2)
    ret_h2, ex_h2 = fixed_close_exit(3)
    ret_h3, ex_h3 = fixed_close_exit(4)

    # Dynamic Up-Trend Exit Tree (T+1 hold -> T+2..T+6)
    # Rule: weak T+1 + weak T+2 open (<+0.5%) -> fast cut at T+2 open (0930);
    # limit-up or strong true bull (cl>op & r1>=3% & clv>=0.60) -> ride;
    # first true bull (cl>op & r1>=0%) -> 1-time shield ("免死1次"); else sell close (limit-down deferred).
    shield_used = False
    ex_dyn = min(t + 2, T_exec_limit)
    ex_hhmm_dyn = 1500
    px_dyn = float(ac[ex_dyn, j]) if np.isfinite(ac[ex_dyn, j]) else buy_px
    segs_dyn: list[list[float]] = []

    def day_clv(d: int) -> float:
        rng = float(hi[d, j] - lo[d, j])
        return float((cl[d, j] - lo[d, j]) / rng) if rng > 1e-4 else (1.0 if is_zt[d, j] else 0.5)

    # T+1 segment (buy open -> T+1 close)
    c_t1 = float(ac[t1, j]) if (vol[t1, j] > 0 and np.isfinite(ac[t1, j])) else buy_px
    segs_dyn.append([int(t1), c_t1 / buy_px])
    prev_c = c_t1
    d1_zt = bool(is_zt[t1, j])
    d1_strong = (cl[t1, j] > op[t1, j]) and ((c_t1 / buy_px - 1.0) >= 0.03) and (day_clv(t1) >= 0.65)
    d1_weak = (cl[t1, j] < op[t1, j]) or ((c_t1 / buy_px - 1.0) <= -0.02)
    prev_was_zt = d1_zt
    prev_was_weak = d1_weak and (not d1_zt) and (not d1_strong)

    if T_exec_limit <= t1:
        ex_dyn, px_dyn, ex_hhmm_dyn = t1, c_t1, 1500
    else:
        max_d = min(t + 6, T_exec_limit)
        d = t + 2
        sold = False
        while d <= T_exec_limit:
            if vol[d, j] <= 0 or not np.isfinite(ao[d, j]) or not np.isfinite(ac[d, j]):
                segs_dyn.append([int(d), 1.0])
                d += 1
                continue
            op_d = float(ao[d, j])
            cl_d = float(ac[d, j])
            gap_d = op_d / prev_c - 1.0
            can_sell_open = not (np.isfinite(dt_px[d, j]) and hi[d, j] <= dt_px[d, j] + 0.005)
            can_sell_close = not (np.isfinite(dt_px[d, j]) and cl[d, j] <= dt_px[d, j] + 0.005)

            # Fast cut at open if previous day was weak and open < +0.5%, or non-ZT gap < -2%
            if can_sell_open and ((prev_was_weak and gap_d < 0.005) or ((not prev_was_zt) and gap_d < -0.02)):
                segs_dyn.append([int(d), op_d / prev_c])
                ex_dyn, px_dyn, ex_hhmm_dyn = d, op_d, 930
                sold = True
                break

            segs_dyn.append([int(d), cl_d / prev_c])
            r_d = cl_d / prev_c - 1.0
            is_zt_d = bool(is_zt[d, j])
            is_strong_d = (cl[d, j] > op[d, j]) and (r_d >= 0.03) and (day_clv(d) >= 0.60)
            is_bull_d = (cl[d, j] > op[d, j]) and (r_d >= 0.0)

            if d < max_d:
                if is_zt_d or is_strong_d:
                    prev_was_zt = is_zt_d
                    prev_was_weak = False
                    prev_c = cl_d
                    d += 1
                    continue
                elif (not shield_used) and is_bull_d:
                    shield_used = True
                    prev_was_zt = False
                    prev_was_weak = False
                    prev_c = cl_d
                    d += 1
                    continue

            if can_sell_close:
                ex_dyn, px_dyn, ex_hhmm_dyn = d, cl_d, 1500
                sold = True
                break
            # Limit-down locked at close: defer
            prev_was_zt = False
            prev_was_weak = True
            prev_c = cl_d
            d += 1
        if not sold:
            last_d = min(d, T_exec_limit)
            px_dyn = prev_c
            ex_dyn = last_d
            ex_hhmm_dyn = 1500

    return {
        "ret_h1": float(ret_h1), "ex_h1": int(ex_h1),
        "ret_h2": float(ret_h2), "ex_h2": int(ex_h2),
        "ret_h3": float(ret_h3), "ex_h3": int(ex_h3),
        "ret_dyn": float(px_dyn / buy_px - 1.0), "ex_dyn": int(ex_dyn),
        "ex_hhmm_dyn": int(ex_hhmm_dyn), "segs_dyn_json": json.dumps(segs_dyn),
        "buy_px": buy_px,
    }


def build_pit_dataset(cutoff_date: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build strictly causal PIT candidate DataFrame, daily calendar DataFrame, and execution price context."""
    t0 = time.time()
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    ad_dates = pq.read_table(DATA_DIR / "cn_hk_price_db/a_daily.parquet", columns=["date", "ticker"]).to_pandas()
    dl_dates = pq.read_table(DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", columns=["date", "ticker"]).to_pandas()
    all_d = pd.concat([ad_dates, dl_dates], ignore_index=True)
    all_d["date"] = pd.to_datetime(all_d["date"]).dt.strftime("%Y-%m-%d")
    if cutoff_date:
        all_d = all_d[all_d["date"] <= cutoff_date]
    all_d = all_d.sort_values(["ticker", "date"])
    all_d["days_listed"] = all_d.groupby("ticker").cumcount() + 1
    all_d = all_d[all_d["date"] >= "2020-01-01"]

    ad = pq.read_table(DATA_DIR / "cn_hk_price_db/a_daily.parquet", columns=cols).to_pandas()
    dl = pq.read_table(DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", columns=cols).to_pandas()
    df = pd.concat([ad, dl], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df[df["date"] >= "2020-01-01"]
    if cutoff_date:
        df = df[df["date"] <= cutoff_date]
    df = df.merge(all_d, on=["date", "ticker"], how="left")

    dates = sorted(df["date"].unique())
    tickers = sorted(df["ticker"].unique())
    d2i = {d: i for i, d in enumerate(dates)}
    t2j = {t: j for j, t in enumerate(tickers)}
    T, N = len(dates), len(tickers)

    def to_mat(col: str, fill: float = np.nan) -> np.ndarray:
        arr = np.full((T, N), fill, dtype=np.float32)
        arr[df["date"].map(d2i).to_numpy(), df["ticker"].map(t2j).to_numpy()] = df[col].to_numpy(dtype=np.float32)
        return arr

    op = to_mat("open"); hi = to_mat("high"); lo = to_mat("low"); cl = to_mat("close")
    ac = to_mat("adj_close"); qf = to_mat("qfq_factor"); vol = np.nan_to_num(to_mat("volume", 0.0), nan=0.0)
    amt = np.nan_to_num(to_mat("amount", 0.0), nan=0.0); osh = to_mat("oshare"); trn = np.nan_to_num(to_mat("turn", 0.0), nan=0.0)
    dl_m = to_mat("days_listed", 0.0)
    del df, ad, dl, all_d, ad_dates, dl_dates

    # Load isST strictly <= cutoff_date
    val = pq.read_table(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet", columns=["date", "ticker", "isST"]).to_pandas()
    val["date"] = pd.to_datetime(val["date"]).dt.strftime("%Y-%m-%d")
    val = val[(val["date"] >= "2020-01-01") & val["ticker"].isin(t2j)]
    if cutoff_date:
        val = val[val["date"] <= cutoff_date]
    val = val[val["date"].isin(d2i)]
    isst = np.full((T, N), np.nan, dtype=np.float32)
    isst[val["date"].map(d2i).to_numpy(), val["ticker"].map(t2j).to_numpy()] = val["isST"].to_numpy(dtype=np.float32)
    isst_bool = pd.DataFrame(isst).ffill().fillna(0.0).to_numpy(dtype=np.float32) > 0.5
    del val, isst

    ac_ff = pd.DataFrame(ac).ffill().to_numpy(dtype=np.float32)
    qf_ff = pd.DataFrame(qf).ffill().to_numpy(dtype=np.float32)
    ao = np.where(np.isfinite(op) & np.isfinite(qf_ff) & (qf_ff > 0), op / qf_ff, np.nan).astype(np.float32)
    ah = np.where(np.isfinite(hi) & np.isfinite(qf_ff) & (qf_ff > 0), hi / qf_ff, np.nan).astype(np.float32)
    al = np.where(np.isfinite(lo) & np.isfinite(qf_ff) & (qf_ff > 0), lo / qf_ff, np.nan).astype(np.float32)

    is_20 = np.array([t.startswith(("30", "68")) for t in tickers], dtype=bool)[None, :]
    lim = np.where(is_20, 0.20, 0.10).astype(np.float32)
    prev_ac = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])
    ref_pc = prev_ac * qf_ff
    zt_px = np.floor(ref_pc * (1.0 + lim) * 100.0 + 0.5) / 100.0
    dt_px = np.floor(ref_pc * (1.0 - lim) * 100.0 + 0.5) / 100.0

    has_tr = (vol > 0) & (amt > 0) & np.isfinite(cl) & np.isfinite(ref_pc) & (ref_pc > 0)
    is_zt = has_tr & (cl >= zt_px - 0.005) & ((cl / ref_pc - 1.0) >= np.where(is_20, 0.19, 0.095))
    is_dt = has_tr & (cl <= dt_px + 0.005) & ((cl / ref_pc - 1.0) <= np.where(is_20, -0.19, -0.095))

    def lag(arr: np.ndarray, k: int) -> np.ndarray:
        return np.vstack([np.full((k, N), np.nan, dtype=arr.dtype), arr[:-k]])

    r1 = ac / prev_ac - 1.0
    r5 = ac / lag(ac_ff, 5) - 1.0
    r10 = ac / lag(ac_ff, 10) - 1.0
    r20 = ac / lag(ac_ff, 20) - 1.0
    r30 = ac / lag(ac_ff, 30) - 1.0
    r60 = ac / lag(ac_ff, 60) - 1.0

    ac_df = pd.DataFrame(ac_ff)
    ma5 = ac_df.rolling(5).mean().to_numpy(np.float32)
    ma10 = ac_df.rolling(10).mean().to_numpy(np.float32)
    ma20 = ac_df.rolling(20).mean().to_numpy(np.float32)
    ma60 = ac_df.rolling(60).mean().to_numpy(np.float32)
    hi60 = ac_df.rolling(60).max().to_numpy(np.float32)
    lo60 = ac_df.rolling(60).min().to_numpy(np.float32)
    hi180 = ac_df.rolling(180, min_periods=60).max().to_numpy(np.float32)
    lo180 = ac_df.rolling(180, min_periods=60).min().to_numpy(np.float32)
    pos60 = (ac_ff - lo60) / np.maximum(hi60 - lo60, 1e-6)
    pos180 = np.clip((ac_ff - lo180) / np.maximum(hi180 - lo180, 1e-6), 0.0, 1.0)
    pos180_bell = np.clip(1.0 - np.abs(pos180 - 0.72) / 0.30, -1.0, 1.0)
    brk180_dist = ac / lag(hi180, 1) - 1.0
    dd60_h = ac / hi60 - 1.0

    vol_df = pd.DataFrame(np.where(has_tr, vol, np.nan))
    amt_df = pd.DataFrame(np.where(has_tr, amt, np.nan))
    trn_df = pd.DataFrame(np.where(has_tr, trn, np.nan))
    r1_df = pd.DataFrame(np.where(has_tr, r1, np.nan))
    volat_20d = r1_df.rolling(20, min_periods=10).std().to_numpy(np.float32)
    amt20 = amt_df.rolling(20, min_periods=10).mean().to_numpy(np.float32)
    amtr20 = amt / np.maximum(amt20, 1.0)
    vol_min2_prev = vol_df.rolling(2, min_periods=1).min().shift(1).to_numpy(np.float32)
    vol_max4_prev = vol_df.rolling(4, min_periods=1).max().shift(2).to_numpy(np.float32)
    pb_vol_shrink = np.clip(vol_min2_prev / np.maximum(vol_max4_prev, 1.0), 0.0, 2.5)
    vol_mean5_prev = vol_df.rolling(5, min_periods=3).mean().shift(1).to_numpy(np.float32)
    reaccel_vol_ratio = np.clip(vol / np.maximum(vol_mean5_prev, 1.0), 0.0, 10.0)
    trn5 = trn_df.rolling(5, min_periods=3).mean().to_numpy(np.float32)
    trn20 = trn_df.rolling(20, min_periods=10).mean().to_numpy(np.float32)
    turn_surge_5v20 = np.clip(trn5 / np.maximum(trn20, 1e-6), 0.0, 8.0)

    hl_rng = np.maximum(hi - lo, 1e-4)
    clv_T = np.where(hi > lo, (cl - lo) / hl_rng, np.where(is_zt, 1.0, 0.5)).astype(np.float32)
    upsh_T = np.where(hi > lo, (hi - np.maximum(op, cl)) / hl_rng, 0.0).astype(np.float32)
    float_mv_yi = np.clip(cl * osh / 1e8, 0.1, 50000.0)
    log_float_mv = np.log1p(float_mv_yi).astype(np.float32)

    # Market-level PIT features & CSI 300 alignment
    csi = pd.read_parquet(OUT_DIR / "csi300_2020_2026.parquet")
    csi["date"] = csi["date"].astype(str).str[:10]
    if cutoff_date:
        csi = csi[csi["date"] <= cutoff_date]
    csi = csi.set_index("date").reindex(dates)
    csi_cl = csi["csi300_close"].ffill().to_numpy(np.float64)
    csi_r10 = np.full(T, np.nan, dtype=np.float32)
    csi_r30 = np.full(T, np.nan, dtype=np.float32)
    csi_r5 = np.full(T, np.nan, dtype=np.float32)
    csi_r10[10:] = (csi_cl[10:] / csi_cl[:-10] - 1.0).astype(np.float32)
    csi_r30[30:] = (csi_cl[30:] / csi_cl[:-30] - 1.0).astype(np.float32)
    csi_r5[5:] = (csi_cl[5:] / csi_cl[:-5] - 1.0).astype(np.float32)
    csi_cc = csi["csi300_cc_ret"].fillna(0.0).to_numpy(np.float64)

    abn_10 = 1.0 - (r10 - csi_r10[:, None])
    abn_30 = 2.0 - (r30 - csi_r30[:, None])
    abn_headroom_min = np.clip(np.minimum(abn_10, abn_30), -1.0, 2.0).astype(np.float32)

    mkt_zt_cnt = is_zt.sum(axis=1).astype(np.float32)
    mkt_20cm_zt_cnt = (is_zt & is_20).sum(axis=1).astype(np.float32)
    mkt_dt_nuke_cnt = is_dt.sum(axis=1).astype(np.float32)
    mkt_tot_amt = np.nansum(amt.astype(np.float64), axis=1)
    mkt_amt20 = pd.Series(mkt_tot_amt).rolling(20, min_periods=10).mean().to_numpy(np.float32)
    mkt_amt_ratio20 = np.where(mkt_amt20 > 0, mkt_tot_amt / mkt_amt20, 1.0).astype(np.float32)

    # Yesterday's limit-up stocks' average open gap today T (strictly causal by T open)
    op_gap = np.where(has_tr & (ref_pc > 0), op / ref_pc - 1.0, np.nan).astype(np.float32)
    prev_zt = np.vstack([np.zeros((1, N), dtype=bool), is_zt[:-1]])
    mkt_prev_zt_prem = np.zeros(T, dtype=np.float32)
    for t in range(1, T):
        m_pz = prev_zt[t] & np.isfinite(op_gap[t])
        if m_pz.sum() >= 3:
            mkt_prev_zt_prem[t] = float(np.nanmean(op_gap[t, m_pz]))

    valid_mkt = has_tr & (~isst_bool) & (dl_m >= 20) & (cl >= 2.0)
    sw2_mat, unk_id = _load_sw2_matrix(dates, tickers)
    sw2_rk_r5, intra_r20, intra_r60, sw2_zt_peers = _compute_sw2_features(
        sw2_mat, unk_id, r5, r20, r60, is_zt, valid_mkt,
    )
    kpl_heat, kpl_top8, kpl_peer_zt = _load_kpl_features(dates, tickers, is_zt)
    fund_qoq, rz_5d = _load_fund_and_margin(dates, tickers)

    double_hottest = ((sw2_rk_r5 >= 0.885) & kpl_top8).astype(np.float32)
    amt_rank_pct = _xs_rank_norm(amt, valid_mkt) + 0.5  # [0, 1]

    # Exact s5a_strict / climax trap flag
    r20_prev_max = pd.DataFrame(r20).shift(7).rolling(68, min_periods=10).max().to_numpy(np.float32)
    amt3_lag1 = pd.DataFrame(amt).shift(1).rolling(3, min_periods=2).mean().to_numpy(np.float32)
    reig_amt = amt / np.maximum(amt3_lag1, 1.0)
    prev_hi1 = lag(hi, 1)
    deadcat_s5a = (
        (dd60_h <= -0.03) & (dd60_h >= -0.16) & (ma20 > ma60) & (ac >= ma20)
        & (ac > lag(ah, 1)) & (cl > op) & (r1 >= 0.03) & (reig_amt >= 1.4)
        & (r20_prev_max >= 0.20)
    )
    climax_trap = ((pos180 > 0.92) & (sw2_rk_r5 >= 0.85)) | (
        (pos180 >= 0.70) & (amtr20 >= 2.2) & (upsh_T >= 0.35)
    )
    s5a_trap = (deadcat_s5a | climax_trap).astype(np.float32)

    # Candidate Universe (Type A: Pullback Reaccel; Type B: Strong Trend Breakout)
    base_elig = valid_mkt & (amt >= 8e7) & (amt20 >= 1e8) & (ac > ma20) & (ma20 > ma60)
    prev_r1 = lag(r1, 1)
    prev_cl_lt_op = np.vstack([np.zeros((1, N), dtype=bool), (cl < op)[:-1]])
    prev_vol = lag(vol, 1)
    vol_max4_sh2 = pd.DataFrame(np.where(has_tr, vol, np.nan)).rolling(4, min_periods=1).max().shift(2).to_numpy(np.float32)
    typeA = (
        base_elig & (r20 >= 0.12) & ((prev_r1 < 0) | prev_cl_lt_op)
        & (prev_vol <= 0.90 * vol_max4_sh2) & (cl > op) & (clv_T >= 0.50)
        & (r1 >= np.where(is_20, 0.05, 0.03))
    )
    prev_hi60 = lag(hi60, 1)
    typeB = (
        base_elig & (pos60 >= 0.85) & (ac >= 0.96 * prev_hi60)
        & (cl > op) & (amtr20 >= 1.1) & (r1 >= np.where(is_20, 0.07, 0.05))
    )
    cand_mask = typeA | typeB

    # Precompute cross-sectional rank-normalized versions of continuous stock features across valid_mkt
    raw_mats = {
        "ret_1d": r1, "ret_20d": r20, "pos180": pos180, "pos180_bell": pos180_bell,
        "brk180_dist": brk180_dist, "ma5_dist": ac / ma5 - 1.0, "ma20_dist": ac / ma20 - 1.0,
        "ma20_ma60_spread": ma20 / ma60 - 1.0, "pb_vol_shrink": pb_vol_shrink,
        "reaccel_vol_ratio": reaccel_vol_ratio, "clv_T": clv_T, "upper_shadow_T": upsh_T,
        "turn_T": trn, "turn_surge_5v20": turn_surge_5v20, "log_float_mv": log_float_mv,
        "volat_20d": volat_20d, "abn_headroom_min": abn_headroom_min,
        "fund_hold_qoq": fund_qoq, "margin_rz_5d_chg": rz_5d,
    }
    xs_mats = {k: _xs_rank_norm(v, cand_mask) for k, v in raw_mats.items()}

    T_exec_limit = T - 1
    sig_end = "2026-11-30" if not cutoff_date else min("2026-11-30", cutoff_date)
    rows = []
    for t in range(T):
        ds = dates[t]
        if ds < "2021-01-01" or ds > sig_end or t + 1 > T_exec_limit:
            continue
        js = np.flatnonzero(cand_mask[t])
        for j in js:
            ex = _simulate_exits(t, j, T_exec_limit, ao, ac, cl, op, hi, lo, vol, zt_px, dt_px, is_zt)
            if not ex:
                continue
            gap_t1 = float(op_gap[t + 1, j]) if np.isfinite(op_gap[t + 1, j]) else 0.0
            row = {
                "t": int(t), "j": int(j), "date": ds, "buy_date": dates[t + 1],
                "ticker": tickers[j], "is_20cm": float(is_20[0, j]),
                "cand_type": "AB" if (typeA[t, j] and typeB[t, j]) else ("A_pb" if typeA[t, j] else "B_brk"),
                "amt_rank_pct": float(amt_rank_pct[t, j]),
                "intra_sw2_r20_pct": float(intra_r20[t, j]),
                "intra_sw2_r60_pct": float(intra_r60[t, j]),
                "sw2_rk_r5_pct": float(sw2_rk_r5[t, j]),
                "sw2_zt_peers": float(sw2_zt_peers[t, j]),
                "kpl_best_5d_heat": float(kpl_heat[t, j]),
                "kpl_in_top8": int(kpl_top8[t, j]),
                "kpl_peer_zt_cnt": float(kpl_peer_zt[t, j]),
                "double_hottest_flag": float(double_hottest[t, j]),
                "is_zt_T": float(is_zt[t, j]),
                "mkt_20cm_zt_cnt": float(mkt_20cm_zt_cnt[t]),
                "mkt_zt_cnt": float(mkt_zt_cnt[t]),
                "mkt_dt_nuke_cnt": float(mkt_dt_nuke_cnt[t]),
                "mkt_prev_zt_prem": float(mkt_prev_zt_prem[t]),
                "mkt_amt_ratio20": float(mkt_amt_ratio20[t]),
                "csi300_ret5": float(csi_r5[t]) if np.isfinite(csi_r5[t]) else 0.0,
                "open_gap_T1": gap_t1,
                "s5a_trap_risk": float(s5a_trap[t, j]),
                # Raw physical values for Model 3 integer rules & interpretability
                "raw_pos180": float(pos180[t, j]),
                "raw_ma20_gt_ma60": float(ma20[t, j] > ma60[t, j]),
                "raw_pb_vol_shrink": float(pb_vol_shrink[t, j]),
                "raw_headroom": float(abn_headroom_min[t, j]),
                "raw_upsh": float(upsh_T[t, j]),
                "raw_r1": float(r1[t, j]),
                "raw_amtr20": float(amtr20[t, j]),
                "raw_amt_yi": float(amt[t, j] / 1e8),
                **ex,
            }
            for fn, xm in xs_mats.items():
                row[fn] = float(xm[t, j]) if np.isfinite(xm[t, j]) else 0.0
            rows.append(row)

    cand_df = pd.DataFrame(rows)
    cal_df = pd.DataFrame({
        "t": np.arange(T, dtype=np.int32),
        "date": dates,
        "csi300_close": csi_cl,
        "csi300_cc_ret": csi_cc,
        "mkt_20cm_zt_cnt": mkt_20cm_zt_cnt,
        "mkt_amt_ratio20": mkt_amt_ratio20,
    })
    ctx = {"dates": dates, "ao": ao, "ac": ac, "dt_px": dt_px, "cl": cl, "hi": hi, "vol": vol}
    print(f"[PIT Data] cand_df={cand_df.shape}, elapsed={time.time()-t0:.2f}s")
    return cand_df, cal_df, ctx

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_pit_features.py — Unified V4 snapshot + 100% causal strict-PIT features for 839 SSOT + 3411 near-miss."""
from __future__ import annotations

import bisect, json, os, pickle, sys, time
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

OUT = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SSOT_PKL = SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl"
TPOOL_PKL = SIM / "backtests_astock/rd_task1_mainwave_nearmiss_20261222/_cache/t1_tagged_pools.pkl"
CHIP_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
BIZ_PQ = SIM / "data/a_concept_business_pit.parquet"
FIN_PQ = SIM / "data/a_fundamentals_pit_2015_2026.parquet"
CSRC_CSV = SIM / "data/csrc_industry_pit_clean.csv"
KPL_JSONL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"

sys.path.insert(0, str(OUT))
from _v4_parser import build_v4_stock_table  # noqa: E402


def _load_target_keys() -> tuple[pd.DataFrame, dict]:
    ssot = pickle.load(open(SSOT_PKL, "rb"))
    prev_all = ssot["prev_all"]
    rows = []
    for src, df in [("v2_s62", ssot["v2_s62"]), ("v3_s62", ssot["v3_s62"]), ("t2_m3_s62", ssot["t2_m3_s62"])]:
        for r in df[["buy_date", "sig_date", "code6", "strategy", "sid"]].itertuples(index=False):
            bd = str(r.buy_date)[:10]
            sd = str(r.sig_date)[:10]
            # Strict causality: pit_date strictly < buy_date
            p_prev = str(prev_all.get(bd, sd))[:10]
            pd_dt = sd if sd < bd else p_prev
            rows.append({"src": src, "buy_date": bd, "sig_date": sd, "pit_date": pd_dt, "code6": str(r.code6).zfill(6)})
    tp = pickle.load(open(TPOOL_PKL, "rb"))["tpool"]
    for r in tp[["buy_date", "sig_date", "code6"]].itertuples(index=False):
        bd = str(r.buy_date)[:10]
        sd = str(r.sig_date)[:10]
        p_prev = str(prev_all.get(bd, sd))[:10]
        pd_dt = sd if sd < bd else p_prev
        rows.append({"src": "tpool", "buy_date": bd, "sig_date": sd, "pit_date": pd_dt, "code6": str(r.code6).zfill(6)})
    keys = pd.DataFrame(rows).drop_duplicates(subset=["code6", "pit_date"]).reset_index(drop=True)
    print(f"[keys] unique (code6, pit_date)={len(keys)} | unique codes={keys['code6'].nunique()} | pit_date={keys['pit_date'].min()}..{keys['pit_date'].max()}")
    return keys, prev_all


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 15:
        return np.nan
    xv, yv = x[m], y[m]
    sx, sy = xv.std(), yv.std()
    if sx < 1e-8 or sy < 1e-8:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def _compute_chip_and_corr(keys: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    cols = ["date", "code6", "ret", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi",
            "amt_20d_mean", "ret_20d", "is_st", "fund_cnt_strict_pit", "fund_cnt_qoq",
            "fund_hold_pct_float", "top50_pm_curr_yr_cnt"]
    chip = pq.read_table(CHIP_PQ, columns=cols).to_pandas()
    chip["date"] = chip["date"].astype(str).str[:10]
    chip["code6"] = chip["code6"].astype(str).str.zfill(6)
    print(f"[chip] loaded {len(chip)} rows in {time.time()-t0:.1f}s")

    # 1. Exact point-in-time snapshot on pit_date
    k_codes = set(keys["code6"])
    c_sub = chip[chip["code6"].isin(k_codes)].sort_values(["code6", "date"])
    c_snap = keys.merge(
        c_sub[["date", "code6", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi",
               "amt_20d_mean", "ret_20d", "is_st", "fund_cnt_strict_pit", "fund_cnt_qoq",
               "fund_hold_pct_float", "top50_pm_curr_yr_cnt"]].rename(columns={"date": "pit_date"}),
        on=["code6", "pit_date"], how="left",
    )
    # Fallback strictly <= pit_date for any stock halted/missing on exact pit_date
    miss = c_snap["float_mv_yi"].isna() & c_snap["amt_yi"].isna()
    if miss.any():
        by_c = {c: g.reset_index(drop=True) for c, g in c_sub.groupby("code6", sort=False)}
        by_d = {c: g["date"].tolist() for c, g in by_c.items()}
        for idx in c_snap.index[miss]:
            c, pdt = c_snap.at[idx, "code6"], c_snap.at[idx, "pit_date"]
            if c not in by_d: continue
            pos = bisect.bisect_right(by_d[c], pdt) - 1
            if pos >= 0:
                rr = by_c[c].iloc[pos]
                for cl in ["amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi", "amt_20d_mean",
                           "ret_20d", "is_st", "fund_cnt_strict_pit", "fund_cnt_qoq",
                           "fund_hold_pct_float", "top50_pm_curr_yr_cnt"]:
                    c_snap.at[idx, cl] = rr[cl]
    print(f"[chip] snap matched {(c_snap['real_free_mcap_yi'].notna()).mean()*100:.1f}% real_free_mcap | miss_fallback={int(miss.sum())}")

    # 2. Dense return matrix for strictly causal LOO excess-return correlation
    dates = sorted(chip["date"].unique())
    codes = sorted(chip["code6"].unique())
    d_idx = {d: i for i, d in enumerate(dates)}
    c_idx = {c: i for i, c in enumerate(codes)}
    T, N = len(dates), len(codes)
    R = np.full((T, N), np.nan, dtype=np.float32)
    di = chip["date"].map(d_idx).to_numpy()
    ci = chip["code6"].map(c_idx).to_numpy()
    R[di, ci] = chip["ret"].to_numpy(dtype=np.float32)
    del chip
    mkt_ret = np.nanmean(R, axis=1, keepdims=True).astype(np.float32)
    E = R - mkt_ret  # excess return vs equal-weight market (strictly day t)
    E_ok = np.isfinite(E)
    E_z = np.where(E_ok, E, 0.0).astype(np.float32)

    # 3. CSRC industry peer mapping (PIT interval lookup)
    csrc = pd.read_csv(CSRC_CSV, dtype={"code": str, "sec_code": str})
    csrc["code6"] = csrc["code"].str[-6:].str.zfill(6)
    csrc["start_date"] = csrc["start_date"].astype(str).str[:10]
    csrc["end_date"] = csrc["end_date"].astype(str).str[:10]
    inds = sorted(csrc["industry"].dropna().unique())
    g_map = {g: i for i, g in enumerate(inds)}
    G = len(inds)
    # Build per-code interval list for fast PIT lookup
    csrc_iv: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    for r in csrc[["code6", "start_date", "end_date", "industry"]].itertuples(index=False):
        if pd.notna(r.industry):
            csrc_iv[r.code6].append((r.start_date, r.end_date, g_map[r.industry]))

    def _csrc_at(code6: str, dt: str) -> int:
        for s, e, gi in csrc_iv.get(code6, ()):
            if s <= dt <= e:
                return gi
        return -1

    # Precompute daily CSRC industry sum & count strictly on day t
    # Use industry active on day t (for fast vectorized matrix, build code->ind array per change year/quarter or exact!)
    G_sum = np.zeros((T, G), dtype=np.float32)
    G_cnt = np.zeros((T, G), dtype=np.int32)
    # Exact day-by-day membership via sorted intervals
    for c, ivs in csrc_iv.items():
        j = c_idx.get(c, -1)
        if j < 0: continue
        for s, e, gi in ivs:
            t0_i = bisect.bisect_left(dates, s)
            t1_i = bisect.bisect_right(dates, e)
            if t1_i <= t0_i: continue
            G_sum[t0_i:t1_i, gi] += E_z[t0_i:t1_i, j]
            G_cnt[t0_i:t1_i, gi] += E_ok[t0_i:t1_i, j].astype(np.int32)

    # 4. Load KPL daily plates (100% strictly day-by-day observed PIT!)
    kpl_day_plates: list[tuple[str, list[tuple[str, list[int]]]]] = []
    with open(KPL_JSONL, encoding="utf-8") as f:
        for ln in f:
            obj = json.loads(ln)
            dt = str(obj["date"])[:10]
            if dt < "2020-01-01": continue
            pl = []
            for p in obj.get("plates", []) or []:
                pn = str(p.get("plate", ""))
                stks = [c_idx[str(x[0]).zfill(6)] for x in (p.get("stocks") or []) if str(x[0]).zfill(6) in c_idx]
                if pn and stks:
                    pl.append((pn, stks))
            kpl_day_plates.append((dt, pl))
    kpl_day_plates.sort(key=lambda x: x[0])
    kpl_dates = [x[0] for x in kpl_day_plates]
    print(f"[kpl] loaded {len(kpl_day_plates)} days ({kpl_dates[0]}..{kpl_dates[-1]})")

    # Process keys sorted by pit_date so we maintain a sliding 250-trading-day (~365 cal day) KPL window causally!
    keys_s = keys.sort_values("pit_date").reset_index(drop=True)
    # Use rolling window of past 365 calendar days: pointer L and R
    p_L, p_R = 0, 0
    plate_cnt: dict[str, Counter] = defaultdict(Counter)   # plate -> Counter(code_idx -> days)
    stock_cnt: dict[int, Counter] = defaultdict(Counter)   # code_idx -> Counter(plate -> days)
    stock_cnt60: dict[int, Counter] = defaultdict(Counter) # approx past 90 cal days
    p_L60 = 0

    def _add_kpl(idx_d: int, sign: int, tgt60: bool = False):
        _, pls = kpl_day_plates[idx_d]
        for pn, stks in pls:
            for cj in stks:
                if tgt60:
                    stock_cnt60[cj][pn] += sign
                    if stock_cnt60[cj][pn] <= 0: del stock_cnt60[cj][pn]
                else:
                    plate_cnt[pn][cj] += sign
                    if plate_cnt[pn][cj] <= 0: del plate_cnt[pn][cj]
                    stock_cnt[cj][pn] += sign
                    if stock_cnt[cj][pn] <= 0: del stock_cnt[cj][pn]

    def _minus_cal(dt: str, days: int) -> str:
        return (pd.Timestamp(dt) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")

    out_rows = []
    # Cache per (pit_date, plate) LOO base sum over [t-120..t]
    plate_peer_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, set[int]]] = {}
    last_pdt = ""
    t_corr = time.time()
    for r in keys_s.itertuples(index=False):
        pdt, c6 = r.pit_date, r.code6
        ti = d_idx.get(pdt, bisect.bisect_right(dates, pdt) - 1)
        cj = c_idx.get(c6, -1)
        if pdt != last_pdt:
            cut365 = _minus_cal(pdt, 365)
            cut90 = _minus_cal(pdt, 90)
            while p_R < len(kpl_dates) and kpl_dates[p_R] <= pdt:
                _add_kpl(p_R, +1, False)
                _add_kpl(p_R, +1, True)
                p_R += 1
            while p_L < p_R and kpl_dates[p_L] < cut365:
                _add_kpl(p_L, -1, False)
                p_L += 1
            while p_L60 < p_R and kpl_dates[p_L60] < cut90:
                _add_kpl(p_L60, -1, True)
                p_L60 += 1
            plate_peer_cache.clear()
            last_pdt = pdt

        csrc_20 = csrc_60 = csrc_120 = csrc_raw60 = mkt_c60 = np.nan
        kpl_60 = kpl_max60 = kpl_20 = kpl_120 = np.nan
        kpl_days250 = kpl_days60 = kpl_npl = 0
        kpl_top_plate = ""
        if ti >= 20 and cj >= 0:
            lo120 = max(0, ti - 119)
            xi_120 = E[lo120:ti+1, cj]
            mi_120 = mkt_ret[lo120:ti+1, 0]
            ri_120 = R[lo120:ti+1, cj]
            if len(xi_120) >= 60:
                mkt_c60 = _pearson(ri_120[-60:], mi_120[-60:])
            gi = _csrc_at(c6, pdt)
            if gi >= 0:
                gs = G_sum[lo120:ti+1, gi] - E_z[lo120:ti+1, cj]
                gc = G_cnt[lo120:ti+1, gi] - E_ok[lo120:ti+1, cj].astype(np.int32)
                loo = np.where(gc >= 3, gs / np.maximum(gc, 1), np.nan)
                csrc_20 = _pearson(xi_120[-20:], loo[-20:])
                if len(xi_120) >= 60:
                    csrc_60 = _pearson(xi_120[-60:], loo[-60:])
                    raw_peer60 = loo[-60:] + mi_120[-60:]
                    csrc_raw60 = _pearson(ri_120[-60:], raw_peer60)
                if len(xi_120) >= 120:
                    csrc_120 = _pearson(xi_120, loo)

            sc = stock_cnt.get(cj)
            if sc:
                kpl_npl = len(sc)
                kpl_days250 = int(sum(sc.values()))
                kpl_days60 = int(sum(stock_cnt60.get(cj, {}).values()))
                top3 = sc.most_common(3)
                kpl_top_plate = top3[0][0]
                c60s = []
                for idx_p, (pn, _) in enumerate(top3):
                    ck = (pdt, pn)
                    if ck not in plate_peer_cache:
                        # Constituents strictly observed in plate pn within past 365d
                        mem = {m_j for m_j, cnt in plate_cnt[pn].items() if cnt >= 1}
                        if len(mem) >= 4:
                            arr = np.fromiter(mem, dtype=np.int32)
                            ps = np.sum(E_z[lo120:ti+1, arr], axis=1)
                            pc = np.sum(E_ok[lo120:ti+1, arr], axis=1)
                            plate_peer_cache[ck] = (ps, pc, mem)
                        else:
                            plate_peer_cache[ck] = (np.array([]), np.array([]), set())
                    ps, pc, mem = plate_peer_cache[ck]
                    if len(ps) == 0: continue
                    in_m = cj in mem
                    gs = ps - (E_z[lo120:ti+1, cj] if in_m else 0.0)
                    gc = pc - (E_ok[lo120:ti+1, cj].astype(np.int32) if in_m else 0)
                    loo = np.where(gc >= 3, gs / np.maximum(gc, 1), np.nan)
                    cc60 = _pearson(xi_120[-60:], loo[-60:]) if len(xi_120) >= 60 else np.nan
                    if idx_p == 0:
                        kpl_60 = cc60
                        kpl_20 = _pearson(xi_120[-20:], loo[-20:])
                        kpl_120 = _pearson(xi_120, loo) if len(xi_120) >= 120 else np.nan
                    if np.isfinite(cc60):
                        c60s.append(cc60)
                if c60s:
                    kpl_max60 = float(max(c60s))

        out_rows.append({
            "code6": c6, "pit_date": pdt,
            "pit_csrc_excorr_20d": round(csrc_20, 4) if np.isfinite(csrc_20) else np.nan,
            "pit_csrc_excorr_60d": round(csrc_60, 4) if np.isfinite(csrc_60) else np.nan,
            "pit_csrc_excorr_120d": round(csrc_120, 4) if np.isfinite(csrc_120) else np.nan,
            "pit_csrc_rawcorr_60d": round(csrc_raw60, 4) if np.isfinite(csrc_raw60) else np.nan,
            "pit_mkt_corr_60d": round(mkt_c60, 4) if np.isfinite(mkt_c60) else np.nan,
            "pit_kpl_excorr_20d": round(kpl_20, 4) if np.isfinite(kpl_20) else np.nan,
            "pit_kpl_excorr_60d": round(kpl_60, 4) if np.isfinite(kpl_60) else np.nan,
            "pit_kpl_max_excorr_60d": round(kpl_max60, 4) if np.isfinite(kpl_max60) else np.nan,
            "pit_kpl_excorr_120d": round(kpl_120, 4) if np.isfinite(kpl_120) else np.nan,
            "pit_kpl_days_250d": kpl_days250, "pit_kpl_days_60d": kpl_days60,
            "pit_kpl_n_plates_250d": kpl_npl, "pit_kpl_top_plate": kpl_top_plate,
        })
    print(f"[corr] computed {len(out_rows)} rows in {time.time()-t_corr:.1f}s")
    corr_df = pd.DataFrame(out_rows)
    return c_snap.merge(corr_df, on=["code6", "pit_date"], how="left")


def _compute_biz_pit(keys: pd.DataFrame) -> pd.DataFrame:
    cb = pq.read_table(
        BIZ_PQ,
        columns=["record_type", "pit_avail_date", "report_date", "code", "revenue_pct", "gross_margin", "mainop_type", "is_emerging_year_add"],
    ).to_pandas()
    cb["code6"] = cb["code"].astype(str).str.zfill(6)
    cb["pit_avail_date"] = cb["pit_avail_date"].astype(str).str[:10]
    cb["report_date"] = cb["report_date"].astype(str).str[:10]
    k_codes = set(keys["code6"])
    cb = cb[cb["code6"].isin(k_codes)].copy()

    # Mainop product breakdown
    mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
    mp_grp = {}
    for (c, avail, rpt, mt), g in mp.groupby(["code6", "pit_avail_date", "report_date", "mainop_type"], sort=False):
        rp = pd.to_numeric(g["revenue_pct"], errors="coerce").dropna().to_numpy(float)
        if len(rp) == 0: continue
        rp = np.clip(rp, 0.0, 1.0)
        gm_arr = pd.to_numeric(g["gross_margin"], errors="coerce").to_numpy(float)
        rp_raw = pd.to_numeric(g["revenue_pct"], errors="coerce").fillna(-1).to_numpy(float)
        top_i = int(np.argmax(rp_raw))
        mp_grp.setdefault(c, []).append((avail, rpt, str(mt), float(np.max(rp)), float(np.sum(rp**2)), int(len(rp)), float(gm_arr[top_i]) if np.isfinite(gm_arr[top_i]) else np.nan))
    for c in mp_grp:
        mp_grp[c].sort(key=lambda x: (x[0], x[1], 0 if x[2] == "2" else 1))

    # KPL first add PIT
    ka = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].copy()
    ka_by_c = {}
    for c, g in ka.groupby("code6", sort=False):
        ka_by_c[c] = sorted(zip(g["pit_avail_date"].tolist(), g["is_emerging_year_add"].fillna(False).astype(bool).tolist()))

    rows = []
    for r in keys[["code6", "pit_date"]].itertuples(index=False):
        c, pdt = r.code6, r.pit_date
        top1 = hhi = gm1 = rpt_age = np.nan
        n_it = 0
        cands = [x for x in mp_grp.get(c, ()) if x[0] <= pdt]
        if cands:
            # Latest report_date available <= pdt, prefer mainop_type=='2'
            cands.sort(key=lambda x: (x[1], 1 if x[2] == "2" else 0, x[0]))
            avail, rpt, mt, top1, hhi, n_it, gm1 = cands[-1]
            rpt_age = float((pd.Timestamp(pdt) - pd.Timestamp(rpt)).days)
        cut365 = (pd.Timestamp(pdt) - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
        klist = ka_by_c.get(c, ())
        em_365 = int(any(cut365 <= ad <= pdt and em for ad, em in klist))
        add_365 = int(sum(1 for ad, _ in klist if cut365 <= ad <= pdt))
        add_ever = int(sum(1 for ad, _ in klist if ad <= pdt))
        rows.append({
            "code6": c, "pit_date": pdt,
            "pit_biz_top1_pct": round(top1, 4) if np.isfinite(top1) else np.nan,
            "pit_biz_hhi": round(hhi, 4) if np.isfinite(hhi) else np.nan,
            "pit_biz_n_items": n_it,
            "pit_biz_gm_top1": round(gm1, 4) if np.isfinite(gm1) else np.nan,
            "pit_biz_rpt_age_d": rpt_age,
            "pit_emerging_add_365d": em_365,
            "pit_kpl_first_add_365d": add_365,
            "pit_kpl_first_add_ever": add_ever,
        })
    df = pd.DataFrame(rows)
    print(f"[biz] matched top1_pct={(df['pit_biz_top1_pct'].notna()).mean()*100:.1f}% | em_365={df['pit_emerging_add_365d'].mean()*100:.1f}%")
    return df


def _compute_fin_pit(keys: pd.DataFrame) -> pd.DataFrame:
    # STRICTLY NO PE/PB/PS/BPS valuation multiples!
    fp = pq.read_table(
        FIN_PQ,
        columns=["SECURITY_CODE", "REPORTDATE", "NOTICE_DATE", "TOTAL_OPERATE_INCOME",
                 "YSTZ", "YSHZ", "PARENT_NETPROFIT", "SJLTZ", "SJLHZ", "XSMLL", "notice_date_imputed"],
    ).to_pandas()
    fp["code6"] = fp["SECURITY_CODE"].astype(str).str.zfill(6)
    k_codes = set(keys["code6"])
    fp = fp[fp["code6"].isin(k_codes)].copy()
    fp["rpt"] = pd.to_datetime(fp["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    fp["ntc"] = pd.to_datetime(fp["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fp = fp.sort_values(["code6", "ntc", "rpt"])
    by_c = {c: g.reset_index(drop=True) for c, g in fp.groupby("code6", sort=False)}

    rows = []
    for r in keys[["code6", "pit_date"]].itertuples(index=False):
        c, pdt = r.code6, r.pit_date
        g = by_c.get(c)
        rec = {"code6": c, "pit_date": pdt, "pit_fin_rpt": "", "pit_fin_imputed": np.nan,
               "pit_rev_yi": np.nan, "pit_rev_yoy": np.nan, "pit_rev_qoq": np.nan,
               "pit_rev_accel": np.nan, "pit_rev_accel_yoy": np.nan,
               "pit_np_yi": np.nan, "pit_np_yoy": np.nan, "pit_is_loss": np.nan,
               "pit_np_turnaround": 0, "pit_np_loss_narrow": 0,
               "pit_gm": np.nan, "pit_gm_chg_yoy": np.nan}
        if g is not None:
            av = g[g["ntc"] <= pdt]
            if not av.empty:
                av = av.sort_values(["rpt", "ntc"]).drop_duplicates(subset=["rpt"], keep="last").reset_index(drop=True)
                r0 = av.iloc[-1]
                rec["pit_fin_rpt"] = r0["rpt"]
                rec["pit_fin_imputed"] = float(r0["notice_date_imputed"]) if pd.notna(r0["notice_date_imputed"]) else np.nan
                rec["pit_rev_yi"] = float(r0["TOTAL_OPERATE_INCOME"]) / 1e8 if pd.notna(r0["TOTAL_OPERATE_INCOME"]) else np.nan
                rec["pit_rev_yoy"] = float(r0["YSTZ"]) if pd.notna(r0["YSTZ"]) else np.nan
                rec["pit_rev_qoq"] = float(r0["YSHZ"]) if pd.notna(r0["YSHZ"]) else np.nan
                rec["pit_np_yi"] = float(r0["PARENT_NETPROFIT"]) / 1e8 if pd.notna(r0["PARENT_NETPROFIT"]) else np.nan
                rec["pit_np_yoy"] = float(r0["SJLTZ"]) if pd.notna(r0["SJLTZ"]) else np.nan
                rec["pit_gm"] = float(r0["XSMLL"]) if pd.notna(r0["XSMLL"]) else np.nan
                if pd.notna(r0["PARENT_NETPROFIT"]):
                    rec["pit_is_loss"] = int(float(r0["PARENT_NETPROFIT"]) < 0)
                if len(av) >= 2:
                    r1 = av.iloc[-2]
                    if pd.notna(r0["YSTZ"]) and pd.notna(r1["YSTZ"]):
                        rec["pit_rev_accel"] = float(r0["YSTZ"]) - float(r1["YSTZ"])
                ly_rpt = f"{int(r0['rpt'][:4])-1}{r0['rpt'][4:]}"
                ly = av[av["rpt"] == ly_rpt]
                if not ly.empty:
                    rl = ly.iloc[-1]
                    if pd.notna(r0["YSTZ"]) and pd.notna(rl["YSTZ"]):
                        rec["pit_rev_accel_yoy"] = float(r0["YSTZ"]) - float(rl["YSTZ"])
                    if pd.notna(r0["XSMLL"]) and pd.notna(rl["XSMLL"]):
                        rec["pit_gm_chg_yoy"] = float(r0["XSMLL"]) - float(rl["XSMLL"])
                    if pd.notna(r0["PARENT_NETPROFIT"]) and pd.notna(rl["PARENT_NETPROFIT"]):
                        np0, npl = float(r0["PARENT_NETPROFIT"]), float(rl["PARENT_NETPROFIT"])
                        rec["pit_np_turnaround"] = int(np0 > 0 and npl <= 0)
                        rec["pit_np_loss_narrow"] = int(np0 < 0 and npl < 0 and np0 > npl)
        rows.append(rec)
    df = pd.DataFrame(rows)
    print(f"[fin] matched rev_yoy={(df['pit_rev_yoy'].notna()).mean()*100:.1f}% | is_loss={(df['pit_is_loss']==1).mean()*100:.1f}% | turnaround={(df['pit_np_turnaround']==1).mean()*100:.1f}% | imputed={(df['pit_fin_imputed']==1).mean()*100:.1f}%")
    return df


def main() -> None:
    t0 = time.time()
    v4 = build_v4_stock_table(OUT / "v4_stock_features.csv")
    keys, _ = _load_target_keys()
    chip_corr = _compute_chip_and_corr(keys)
    biz = _compute_biz_pit(keys)
    fin = _compute_fin_pit(keys)
    pit = chip_corr.merge(biz, on=["code6", "pit_date"], how="left").merge(fin, on=["code6", "pit_date"], how="left")
    # Sanity assertions: zero look-ahead date violation & zero PE/PB columns
    assert (pit["pit_date"] < pit["buy_date"]).all(), "LOOK-AHEAD VIOLATION: pit_date >= buy_date"
    bad_cols = [c for c in pit.columns if any(k in c.lower() for k in ("pe_", "pb_", "ps_", "bps", "valuation"))]
    assert not bad_cols, f"FORBIDDEN VALUATION COLS: {bad_cols}"
    pit.to_parquet(OUT / "pit_features_keyed.parquet", index=False)
    print(f"[DONE] v4={len(v4)} | pit={pit.shape} | total={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

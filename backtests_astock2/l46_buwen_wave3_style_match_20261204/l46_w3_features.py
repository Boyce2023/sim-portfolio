#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w3_features.py — Strictly PIT (<= sig_date, <= cutoff) Stock Style x Market Regime feature builder."""
from __future__ import annotations

import bisect
import re
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from l46_w3_common import DATA_DIR, US_DB

RE_TRAD_GARBAGE = re.compile(
    r"(?:生态|园林|百货|纺织|农|牧|城建|商贸|食品|实业|水泥|建设|贸易|地产|酒店|旅游|置业|建工|水务|环保|市政|燃气|供热|港务|高速|物流|包装|纸业|化纤|酒|物业)"
)
EXCL_CORE_SW2 = frozenset({
    "国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ",
    "油气开采Ⅱ", "煤炭开采", "炼化及贸易", "焦炭Ⅱ",
})


def compute_d1_core_leaders(px: dict[str, Any], ctx43: dict[str, Any], top_n: int = 50) -> dict[str, np.ndarray]:
    """D1_CoreLeaderTrend: Top-N 20d avg turnover non-bank/oil-coal leaders' 20d median ret & % above MA20."""
    T, N = int(px["T"]), int(px["N"])
    ht, ac, amt = px["ht"], px["ac_ff"], px["amt_yi"]
    sw2_m, sw2_list = ctx43["stock_sw2"], ctx43["sw2_list"]
    excl_ks = [i for i, s in enumerate(sw2_list) if str(s) in EXCL_CORE_SW2]

    amt20 = pd.DataFrame(np.where(ht, amt, 0.0)).rolling(20, min_periods=5).mean().to_numpy(np.float32)
    ac_clean = np.where(ht & (ac > 0), ac, np.nan)
    ma20 = pd.DataFrame(ac_clean).rolling(20, min_periods=10).mean().to_numpy(np.float32)
    r20 = np.full((T, N), np.nan, dtype=np.float32)
    r20[20:] = ac_clean[20:] / np.maximum(ac_clean[:-20], 1e-6) - 1.0

    t4_mat = ctx43["t4"]
    top3_t4 = np.sort(t4_mat, axis=1)[:, -3:].mean(axis=1)

    med_r20 = np.zeros(T, dtype=np.float32)
    pct_ma20 = np.zeros(T, dtype=np.float32)
    for t in range(20, T):
        sk = sw2_m[t]
        is_ex = np.isin(sk, excl_ks) if excl_ks else np.zeros(N, dtype=bool)
        ok = ht[t] & (~px["is_st"][t]) & (~is_ex) & (amt20[t] > 0) & np.isfinite(r20[t]) & np.isfinite(ma20[t])
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            continue
        sel = idx[np.argpartition(amt20[t, idx], -top_n)[-top_n:]] if len(idx) > top_n else idx
        med_r20[t] = float(np.median(r20[t, sel]))
        pct_ma20[t] = float(np.mean(ac_clean[t, sel] > ma20[t, sel]))

    return {"d1_r20": med_r20, "d1_ma20": pct_ma20, "d1_t4": top3_t4.astype(np.float32)}


def compute_d2_youzi_sentiment(px: dict[str, Any], ctx44: dict[str, Any]) -> dict[str, np.ndarray]:
    """D2_YouziSentiment: Market 5d avg limit-up count, streak height, 20cm activity, and next-day ZT premium."""
    T, N = int(px["T"]), int(px["N"])
    ht, st, is_zt, is_dt, bid = px["ht"], px["is_st"], px["is_zt"], px["is_dt"], px["board_id"]
    ac, pac = px["ac_ff"], px["pac"]
    valid = ht & (~st)
    zt_m = valid & is_zt
    is20 = (bid >= 2)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1 = np.where(valid & (pac > 0) & (ac > 0), ac / pac - 1.0, 0.0)
    zt20_m = zt_m & is20

    streak = np.zeros((T, N), dtype=np.int16)
    streak[0] = zt_m[0].astype(np.int16)
    for t in range(1, T):
        streak[t] = np.where(zt_m[t], streak[t - 1] + 1, 0)

    def _r5(a: np.ndarray) -> np.ndarray:
        return pd.Series(a).rolling(5, min_periods=1).mean().to_numpy(np.float32)

    return {
        "d2_zt5": _r5(zt_m.sum(axis=1).astype(np.float32)),
        "d2_dt5": _r5((valid & is_dt).sum(axis=1).astype(np.float32)),
        "d2_stk5": _r5(streak.max(axis=1).astype(np.float32)),
        "d2_zt20_5": _r5(zt20_m.sum(axis=1).astype(np.float32)),
        "d2_prem5": _r5(ctx44["mkt_prem_all"].astype(np.float32)),
        "d2_nuke5": _r5(ctx44["mkt_nuke_all"].astype(np.float32)),
    }


def compute_d3_us_hardware(cal_dates: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """D3_OverseasHardware: Local us_price_db (QQQ/SOXX/NVDA) strictly <= sig_date - 1d."""
    cal_df = pd.DataFrame({"us_max_ts": pd.to_datetime([str(d) for d in cal_dates if str(d) <= cutoff]) - pd.Timedelta(days=1)})
    out: dict[str, np.ndarray] = {}
    for rel, pfx in [("benchmarks/QQQ.parquet", "qqq"), ("sectors/SOXX.parquet", "soxx"), ("prices/NVDA.parquet", "nvda")]:
        u = pd.read_parquet(US_DB / rel).reset_index()
        dc = "date" if "date" in u.columns else ("Date" if "Date" in u.columns else u.columns[0])
        sdt = pd.to_datetime(u[dc])
        if isinstance(sdt.dtype, pd.DatetimeTZDtype):
            sdt = sdt.dt.tz_localize(None)
        u["us_ts"] = sdt
        u = u[u["us_ts"] <= pd.Timestamp(cutoff)].sort_values("us_ts")
        pxc = "adj_close" if "adj_close" in u.columns else "close"
        ac = u[pxc].astype(float)
        u["r20"] = ac / ac.shift(20) - 1.0
        m = pd.merge_asof(cal_df, u[["us_ts", "r20"]], left_on="us_max_ts", right_on="us_ts", direction="backward")
        out[f"d3_{pfx}"] = m["r20"].fillna(0.0).to_numpy(np.float32)
    return out


def _load_stock_style_pit(b: dict[str, Any], cutoff: str) -> dict[str, np.ndarray]:
    df = b["df"]
    n = len(df)
    m_work = b["sc0"] >= 85.0
    work_idx = np.flatnonzero(m_work)
    ds_all = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    target_c6 = set(c6_all[work_idx])

    # 1) Top50 active PM 4Y PIT roster (prev_year_top50_pit, strictly pit_avail_date < sig_date)
    t50 = pd.read_parquet(
        DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet",
        columns=["pool_type", "report_date", "pit_avail_date", "stock_code", "n_top_pm_hold"],
    )
    t50 = t50[t50["pool_type"] == "prev_year_top50_pit"].copy()
    t50["c6"] = t50["stock_code"].astype(str).str[:6].str.zfill(6)
    t50["rpt"] = pd.to_datetime(t50["report_date"]).dt.strftime("%Y-%m-%d")
    t50["avail"] = pd.to_datetime(t50["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    t50 = t50[(t50["avail"] <= cutoff) & t50["c6"].isin(target_c6)].sort_values(["c6", "rpt", "avail"])
    pm_by_c6 = defaultdict(list)
    for r in t50.itertuples(index=False):
        pm_by_c6[r.c6].append((r.avail, r.rpt, int(r.n_top_pm_hold or 0)))

    # 2) 4Y Fund holdings PIT (strictly pit_avail_date < sig_date)
    fh = pd.read_parquet(DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", columns=["code", "report_date", "pit_avail_date", "fund_cnt"])
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["rpt"] = pd.to_datetime(fh["report_date"]).dt.strftime("%Y-%m-%d")
    fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    fh = fh[(fh["avail"] <= cutoff) & fh["c6"].isin(target_c6)].sort_values(["c6", "rpt", "avail"])
    fh_by_c6 = defaultdict(list)
    for r in fh.itertuples(index=False):
        fh_by_c6[r.c6].append((r.avail, r.rpt, int(r.fund_cnt or 0)))

    # 3) Broker report 180d count (strictly publish_date < sig_date)
    br = pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code"])
    br["c6"] = br["code"].astype(str).str[:6].str.zfill(6)
    br["dt"] = br["publish_date"].astype(str).str[:10]
    br = br[(br["dt"] <= cutoff) & br["c6"].isin(target_c6)].sort_values(["c6", "dt"])
    br_by_c6 = defaultdict(list)
    for c6, dt_s in zip(br["c6"], br["dt"]):
        br_by_c6[c6].append(dt_s)

    # 4) ZSXQ institutional coverage (>= 2025-02-13; empty if cutoff <= 2024-12-31)
    zx = pd.read_parquet(
        DATA_DIR / "feature_store/zsxq_stock_pit_features.parquet",
        columns=["trade_date", "code6", "eod_broker_cnt", "eod_minutes_cnt", "eod_ocr_table_cnt"],
        filters=[("trade_date", "<=", cutoff)],
    )
    zx_map = {}
    if not zx.empty:
        zx = zx[zx["code6"].isin(target_c6)]
        for r in zx.itertuples(index=False):
            zx_map[(str(r.trade_date)[:10], str(r.code6).zfill(6))] = (
                float(r.eod_broker_cnt or 0.0) + float(r.eod_minutes_cnt or 0.0) + 0.5 * float(r.eod_ocr_table_cnt or 0.0)
            )

    # 5) Float MCap & 60d Limit-Up Memory from stock_flow_chip_pit
    fc_df = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "float_mv_yi", "zt_cnt_60d"],
        filters=[("date", "<=", cutoff)],
    )
    fc_df = fc_df[fc_df["code6"].isin(target_c6)].copy()
    m_fc = pd.DataFrame({"date": ds_all[work_idx], "code6": c6_all[work_idx]}).merge(fc_df, on=["date", "code6"], how="left")

    pm4y_ge1 = np.zeros(n, dtype=np.float32)
    pm_latest = np.zeros(n, dtype=np.float32)
    f4y_ge2 = np.zeros(n, dtype=np.float32)
    brk_180d = np.zeros(n, dtype=np.float32)
    zx_inst = np.zeros(n, dtype=np.float32)
    fmv_yi = np.zeros(n, dtype=np.float32)
    zt60 = np.zeros(n, dtype=np.float32)

    fmv_yi[work_idx] = pd.to_numeric(m_fc["float_mv_yi"], errors="coerce").fillna(50.0).to_numpy(np.float32)
    zt60[work_idx] = pd.to_numeric(m_fc["zt_cnt_60d"], errors="coerce").fillna(0.0).to_numpy(np.float32)

    for i in work_idx:
        dt_s, c6 = ds_all[i], c6_all[i]
        yr4 = f"{int(dt_s[:4]) - 4}{dt_s[4:]}"
        recs_pm = pm_by_c6.get(c6)
        if recs_pm:
            lat = {rp: cnt for av, rp, cnt in recs_pm if av < dt_s and rp >= yr4}
            if lat:
                pm4y_ge1[i] = float(sum(1 for v in lat.values() if v >= 1))
                pm_latest[i] = float(lat[max(lat.keys())])
        recs_f = fh_by_c6.get(c6)
        if recs_f:
            lat_f = {rp: cnt for av, rp, cnt in recs_f if av < dt_s and rp >= yr4}
            if lat_f:
                f4y_ge2[i] = float(sum(1 for v in lat_f.values() if v >= 2))
        bdts = br_by_c6.get(c6)
        if bdts:
            dt_lo = (pd.Timestamp(dt_s) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
            brk_180d[i] = float(max(0, bisect.bisect_left(bdts, dt_s) - bisect.bisect_left(bdts, dt_lo)))
        zx_inst[i] = zx_map.get((dt_s, c6), 0.0)

    is_trad = np.array([bool(RE_TRAD_GARBAGE.search(s)) for s in df["name"].astype(str).to_numpy()], dtype=np.float32)
    return {
        "pm4y_ge1": pm4y_ge1, "pm_latest": pm_latest, "f4y_ge2": f4y_ge2,
        "brk_180d": brk_180d, "zx_inst": zx_inst, "fmv_yi": fmv_yi, "zt60": zt60, "is_trad": is_trad,
    }


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def build_wave3_features(b: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly PIT <= sig_date (<= cutoff) Stock Style & 3-Dim Market Regime features."""
    t0 = time.time()
    px, df, ctx43, ctx44 = b["px"], b["df"], b["ctx43"], b["ctx44"]
    T = int(px["T"])
    d1 = compute_d1_core_leaders(px, ctx43, 50)
    d2 = compute_d2_youzi_sentiment(px, ctx44)
    d3 = compute_d3_us_hardware(px["dates"], cutoff)
    st = _load_stock_style_pit(b, cutoff)

    # Daily continuous soft states (T,)
    w1_day = (_sig((d1["d1_r20"] - 0.020) / 0.018) * _sig((d1["d1_ma20"] - 0.52) / 0.06)).astype(np.float32)
    w2_day = (_sig((-0.025 - d1["d1_r20"]) / 0.018) * _sig((0.38 - d1["d1_ma20"]) / 0.06)).astype(np.float32)
    yz_sent = 0.45 * _sig((d2["d2_prem5"] - 0.018) / 0.004) + 0.35 * _sig((d2["d2_zt5"] - 52.0) / 10.0) + 0.20 * _sig((d2["d2_stk5"] - 5.2) / 1.2)
    w3_day = (np.maximum(0.0, 1.0 - np.maximum(w1_day, w2_day)) * yz_sent).astype(np.float32)

    ti = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)
    def _df(col: str, default: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(default))

    fc, rt20, r20, r60 = _df("fund_cnt"), _df("real_turn_20d"), _df("ret_20d"), _df("ret_60d")
    dd20, avm20, us_cid = _df("dd_from_20d_high"), _df("stk_amt_vs_ma20", 1.0), _df("us_cid", -1.0)
    ds = df["date"].astype(str).to_numpy()
    fmv, zt60, trad = st["fmv_yi"], st["zt60"], st["is_trad"]

    inst_pm = 0.5 * np.clip(st["pm4y_ge1"] / 4.0, 0.0, 1.0) + 0.5 * np.clip(st["pm_latest"] / 2.0, 0.0, 1.0)
    inst_fc = 0.6 * np.clip(np.log1p(fc) / np.log1p(100.0), 0.0, 1.0) + 0.4 * np.clip(st["f4y_ge2"] / 10.0, 0.0, 1.0)
    inst_br = np.clip(np.log1p(st["brk_180d"]) / np.log1p(12.0), 0.0, 1.0)
    inst_mv = np.clip((np.log1p(fmv) - np.log1p(30.0)) / (np.log1p(250.0) - np.log1p(30.0)), 0.0, 1.0)
    inst_base = 0.35 * inst_pm + 0.30 * inst_fc + 0.20 * inst_br + 0.15 * inst_mv
    zx_boost = np.where(ds >= "2025-02-13", 0.12 * np.clip(np.log1p(st["zx_inst"]) / np.log1p(4.0), 0.0, 1.0), 0.0)
    inst = np.clip(inst_base + zx_boost * (1.0 - inst_base), 0.0, 1.0).astype(np.float32)

    yz_turn = np.clip((rt20 - 2.5) / 7.5, 0.0, 1.0)
    yz_zt = np.clip(zt60 / 2.0, 0.0, 1.0)
    yz_mcap = np.where((fmv >= 25.0) & (fmv <= 130.0), 1.0, np.where(fmv < 25.0, 0.6, np.maximum(0.0, 1.0 - (fmv - 130.0) / 150.0)))
    youzi = np.clip((0.40 * yz_turn + 0.30 * yz_zt + 0.30 * yz_mcap) * (1.0 - 0.75 * trad), 0.0, 1.0).astype(np.float32)

    wash = np.maximum(np.clip((-dd20 - 0.10) / 0.16, 0.0, 1.0), 0.7 * np.clip((-r60 - 0.10) / 0.25, 0.0, 1.0)).astype(np.float32)
    overheat = (np.clip((r60 - 0.35) / 0.40, 0.0, 1.0) * np.clip((rt20 - 6.0) / 10.0, 0.0, 1.0)).astype(np.float32)
    dead_turn = np.clip((2.0 - rt20) / 1.0, 0.0, 1.0).astype(np.float32)
    light_act = (np.clip((rt20 - 2.2) / 4.0, 0.0, 1.0) * np.clip((avm20 - 1.0) / 0.8, 0.0, 1.0) * (1.0 - overheat)).astype(np.float32)

    print(f"[Wave3Features] Built Style x Regime PIT features in {time.time()-t0:.2f}s (cutoff={cutoff}).")
    return {
        "inst": inst, "youzi": youzi, "wash": wash, "overheat": overheat,
        "dead_turn": dead_turn, "light_act": light_act, "trad": trad,
        "fmv": fmv, "rt20": rt20, "dd20": dd20, "r60": r60, "r20": r20, "fc": fc, "us_cid": us_cid,
        "pm4y": st["pm4y_ge1"], "zt60": zt60, "brk_180d": st["brk_180d"], "zx_inst": st["zx_inst"],
        "w_s1": w1_day[ti], "w_s2": w2_day[ti], "w_s3": w3_day[ti],
        "d1_r20": d1["d1_r20"][ti], "d1_ma20": d1["d1_ma20"][ti], "d1_t4": d1["d1_t4"][ti],
        "d2_zt5": d2["d2_zt5"][ti], "d2_prem5": d2["d2_prem5"][ti], "d2_stk5": d2["d2_stk5"][ti],
        "d3_soxx": d3["d3_soxx"][ti], "d3_nvda": d3["d3_nvda"][ti], "d3_qqq": d3["d3_qqq"][ti],
        "daily_regime": {
            "dates": px["dates"], "w_s1": w1_day, "w_s2": w2_day, "w_s3": w3_day,
            **d1, **d2, **d3,
        },
    }

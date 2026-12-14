#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l48_attention_rules.py — Strictly PIT L4.8 5-branch capital attention module (Zero yfinance, Zero QoQ)."""
from __future__ import annotations

import bisect
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
DATA_DIR = SIM_DIR / "data"
PROD_DIR = SIM_DIR / "backtests_astock" / "v3_long_term_strategy"

ZSXQ_CLEAN_PQ = SIM_DIR / "backtests_astock2" / "zsxq_pit_upgrade_20261204" / "_cleaned_zsxq_pit.parquet"
BROK_PQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
EM_DELTA_PQ = PROD_DIR / "_live_cache" / "em_reports_delta.parquet"
LHB_PQ = DATA_DIR / "clean_lhb_5y.parquet"
SFC_PQ = DATA_DIR / "feature_store" / "stock_flow_chip_pit.parquet"
FH_PQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
PM_CONS_PQ = DATA_DIR / "v3_deps" / "top50_pm_quarterly_consensus_2016_2026.parquet"
HN_PQ = DATA_DIR / "attention_pit" / "holder_num_pit_2021_2026.parquet"
SV_PQ = DATA_DIR / "attention_pit" / "inst_survey_pit_2021_2026.parquet"
BT_PQ = DATA_DIR / "attention_pit" / "block_trade_pit_2021_2026.parquet"
ZSXQ_SILENCE_START = "2025-05-15"


def _to_days(ser: pd.Series) -> np.ndarray:
    s = pd.to_datetime(ser.astype(str).str[:10], errors="coerce")
    ns = s.to_numpy(dtype="datetime64[ns]").view("int64")
    return np.where(s.isna().to_numpy(), -999999, ns // 86_400_000_000_000).astype(np.int32)


def _lag_days(as_of: str, max_dt: str) -> int:
    if not max_dt:
        return 9999
    return int((pd.Timestamp(as_of) - pd.Timestamp(max_dt)).days)


def _load_zsxq_index(cutoff: str) -> dict[str, Any]:
    if not ZSXQ_CLEAN_PQ.exists():
        return {"ok": False, "eod_dates": [], "any_m": {}}
    df = pd.read_parquet(
        ZSXQ_CLEAN_PQ,
        columns=["eod_trade_date", "pit_listed_tickers", "n_pit_tickers", "is_empty_or_ad"],
    )
    df = df[(~df["is_empty_or_ad"].fillna(False)) & df["eod_trade_date"].notna() & (df["n_pit_tickers"] >= 1)].copy()
    df["eod"] = df["eod_trade_date"].astype(str).str[:10]
    df = df[df["eod"].str.match(r"^\d{4}-\d{2}-\d{2}$") & (df["eod"] <= cutoff)]
    eod_dates = sorted(df["eod"].unique().tolist())
    d_ords = {d: pd.Timestamp(d).toordinal() for d in eod_dates}
    any_m: dict[str, list[int]] = defaultdict(list)
    for eod, tks in zip(df["eod"], df["pit_listed_tickers"].astype(str)):
        do = d_ords[eod]
        for c in tks.split(","):
            cs = c.strip().zfill(6)
            if cs:
                any_m[cs].append(do)
    for cs in any_m:
        any_m[cs].sort()
    return {"ok": True, "eod_dates": eod_dates, "any_m": dict(any_m)}


def _query_zsxq_day(z_idx: dict[str, Any], c6_list: list[str], as_of: str) -> tuple[dict[str, tuple[int, int]], dict[str, Any]]:
    eod_dates = z_idx.get("eod_dates") or []
    pos = bisect.bisect_right(eod_dates, as_of)
    max_eod = eod_dates[pos - 1] if pos > 0 else ""
    lag = _lag_days(as_of, max_eod)
    in_win = as_of >= ZSXQ_SILENCE_START
    enabled = bool(z_idx.get("ok") and in_win and max_eod and lag <= 5)
    st = "PRE_WINDOW" if not in_win else ("OK" if enabled else "STALE_DISABLED")
    meta = {"status": st, "max_eod": max_eod, "lag_days": lag, "enabled": enabled, "critical": bool(in_win and not enabled)}
    do = pd.Timestamp(as_of).toordinal()
    any_m = z_idx.get("any_m") or {}
    out: dict[str, tuple[int, int]] = {}
    for cs in c6_list:
        arr = any_m.get(cs)
        idx = bisect.bisect_right(arr, do) if arr else 0
        if idx > 0:
            out[cs] = (do - arr[idx - 1], idx - bisect.bisect_left(arr, do - 30, 0, idx))
        else:
            out[cs] = (9999, 0)
    return out, meta


def _load_brok_index(cutoff: str) -> dict[str, Any]:
    parts: list[pd.DataFrame] = []
    cols = ["publish_date", "code", "org_name", "info_code"]
    if BROK_PQ.exists():
        parts.append(pd.read_parquet(BROK_PQ, columns=cols))
    delta_max = ""
    if EM_DELTA_PQ.exists():
        dl = pd.read_parquet(EM_DELTA_PQ, columns=cols)
        if not dl.empty:
            ds_dl = dl["publish_date"].astype(str).str[:10]
            ds_dl = ds_dl[ds_dl <= cutoff]
            if not ds_dl.empty:
                delta_max = str(ds_dl.max())
        parts.append(dl)
    if not parts:
        return {"ok": False, "dates": [], "delta_max": delta_max, "br_map": {}}
    br = pd.concat(parts, ignore_index=True)
    br["ds"] = br["publish_date"].astype(str).str[:10]
    br = br[br["ds"].str.match(r"^\d{4}-\d{2}-\d{2}$") & (br["ds"] <= cutoff)].copy()
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    br["org"] = br["org_name"].fillna("").astype(str)
    ic = br["info_code"].fillna("").astype(str).str.strip()
    has_ic = ic != ""
    br = pd.concat([
        br[has_ic].drop_duplicates("info_code", keep="last"),
        br[~has_ic].drop_duplicates(["ds", "c6", "org"], keep="last"),
    ], ignore_index=True)
    dates_u = sorted(br["ds"].unique().tolist())
    d_ords = {d: pd.Timestamp(d).toordinal() for d in dates_u}
    br["do"] = br["ds"].map(d_ords).astype(np.int32)
    br = br.sort_values(["c6", "do"], kind="mergesort")
    br_map = {cs: (g["do"].tolist(), g["org"].tolist()) for cs, g in br.groupby("c6", sort=False)}
    return {"ok": True, "dates": dates_u, "delta_max": delta_max, "br_map": br_map}


def _query_brok_day(b_idx: dict[str, Any], c6_list: list[str], as_of: str) -> tuple[dict[str, tuple[int, int, int]], dict[str, Any]]:
    dates_u = b_idx.get("dates") or []
    pos = bisect.bisect_right(dates_u, as_of)
    max_dt = dates_u[pos - 1] if pos > 0 else ""
    lag = _lag_days(as_of, max_dt)
    crit = bool((not b_idx.get("ok")) or (not max_dt) or (lag > 7))
    meta = {"status": "OK" if (not crit) else "STALE", "max_date": max_dt, "delta_max_date": b_idx.get("delta_max", ""), "lag_days": lag, "critical": crit}
    do = pd.Timestamp(as_of).toordinal()
    br_map = b_idx.get("br_map") or {}
    out: dict[str, tuple[int, int, int]] = {}
    for cs in c6_list:
        rec = br_map.get(cs)
        if not rec:
            out[cs] = (9999, 0, 0)
            continue
        dos, orgs = rec
        idx = bisect.bisect_right(dos, do)
        if idx == 0:
            out[cs] = (9999, 0, 0)
            continue
        i90 = bisect.bisect_left(dos, do - 90, 0, idx)
        orgs90 = len({o for o in orgs[i90:idx] if o})
        out[cs] = (do - dos[idx - 1], idx - i90, orgs90)
    return out, meta


def _load_lhb_inst_index(cutoff: str) -> dict[str, Any]:
    pairs: set[tuple[str, str]] = set()
    lhb_hist_max = ""
    if LHB_PQ.exists():
        lhb = pd.read_parquet(LHB_PQ, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME"])
        lhb["ds"] = pd.to_datetime(lhb["TRADE_DATE"]).dt.strftime("%Y-%m-%d")
        if not lhb.empty:
            lhb_hist_max = str(lhb["ds"].max())
        lhb = lhb[(lhb["ds"] <= cutoff) & lhb["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)]
        c6s = lhb["SECURITY_CODE"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
        pairs.update(zip(c6s, lhb["ds"]))
    sfc_max = ""
    if SFC_PQ.exists() and (not lhb_hist_max or cutoff > lhb_hist_max):
        flts = [("date", "<=", cutoff)]
        if lhb_hist_max:
            flts.insert(0, ("date", ">", lhb_hist_max))
        sf = pd.read_parquet(SFC_PQ, columns=["date", "code6", "lhb_inst_net_yi"], filters=flts)
        if not sf.empty:
            sf["ds"] = sf["date"].astype(str).str[:10]
            sfc_max = str(sf["ds"].max())
            vals = pd.to_numeric(sf["lhb_inst_net_yi"], errors="coerce").to_numpy(np.float64)
            ok = np.isfinite(vals) & (vals != 0.0)
            if ok.any():
                pairs.update(zip(sf.loc[ok, "code6"].astype(str).str.zfill(6), sf.loc[ok, "ds"]))
    inst_m: dict[str, list[int]] = defaultdict(list)
    all_ds = sorted({ds for _, ds in pairs})
    d_ords = {d: pd.Timestamp(d).toordinal() for d in all_ds}
    for cs, ds in pairs:
        inst_m[cs].append(d_ords[ds])
    for cs in inst_m:
        inst_m[cs].sort()
    return {"ok": bool(pairs), "dates": all_ds, "hist_max": lhb_hist_max, "sfc_max": sfc_max, "inst_m": dict(inst_m)}


def _query_lhb_inst_day(l_idx: dict[str, Any], c6_list: list[str], as_of: str) -> tuple[dict[str, int], dict[str, Any]]:
    dates_u = l_idx.get("dates") or []
    pos = bisect.bisect_right(dates_u, as_of)
    max_dt = dates_u[pos - 1] if pos > 0 else ""
    crit = bool((not l_idx.get("ok")) or (not max_dt))
    meta = {"status": "OK" if (not crit) else "EMPTY", "max_date": max_dt, "lhb_hist_max": l_idx.get("hist_max", ""), "sfc_max": l_idx.get("sfc_max", ""), "critical": crit}
    do = pd.Timestamp(as_of).toordinal()
    inst_m = l_idx.get("inst_m") or {}
    out: dict[str, int] = {}
    for cs in c6_list:
        arr = inst_m.get(cs)
        idx = bisect.bisect_right(arr, do) if arr else 0
        out[cs] = (idx - bisect.bisect_left(arr, do - 60, 0, idx)) if idx > 0 else 0
    return out, meta


def _load_fund_full_index(cutoff: str) -> dict[str, Any]:
    if not FH_PQ.exists():
        return {"ok": False, "q_avail": [], "q_maps": {}}
    fh = pd.read_parquet(FH_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt"])
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["rd"] = fh["report_date"].astype(str).str[:10]
    fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
    fh = fh[(fh["av"] <= cutoff) & fh["rd"].str[5:7].isin(["06", "12"])].copy()
    if fh.empty:
        return {"ok": False, "q_avail": [], "q_maps": {}}
    q_meta = fh.groupby("rd")["av"].max()
    q_avail = sorted((str(av), str(rd)) for rd, av in q_meta.items())
    q_maps: dict[str, dict[str, float]] = {}
    for rd, g in fh.groupby("rd", sort=False):
        vals = np.nan_to_num(pd.to_numeric(g["fund_cnt"], errors="coerce").to_numpy(np.float64), nan=0.0)
        q_maps[str(rd)] = dict(zip(g["c6"], vals.tolist()))
    return {"ok": True, "q_avail": q_avail, "q_maps": q_maps}


def _query_fund_full_day(f_idx: dict[str, Any], c6_list: list[str], as_of: str) -> tuple[dict[str, float], str]:
    lat_rd = ""
    for av, rd in f_idx.get("q_avail") or []:
        if av <= as_of:
            lat_rd = rd
    mp = (f_idx.get("q_maps") or {}).get(lat_rd, {})
    return {cs: float(mp.get(cs, 0.0)) for cs in c6_list}, lat_rd


def _load_pm_nh_index(cutoff: str) -> dict[str, Any]:
    if not PM_CONS_PQ.exists():
        return {"ok": False, "q_avail": [], "q_maps": {}}
    pm = pd.read_parquet(
        PM_CONS_PQ,
        columns=["pool_type", "report_date", "pit_avail_date", "stock_code", "n_top_pm_new_or_heavy_add"],
    )
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["rd"] = pm["report_date"].astype(str).str[:10]
    pm["av"] = pm["pit_avail_date"].astype(str).str[:10]
    pm["c6"] = pm["stock_code"].astype(str).str[:6].str.zfill(6)
    pm = pm[pm["av"] <= cutoff].copy()
    if pm.empty:
        return {"ok": False, "q_avail": [], "q_maps": {}}
    q_meta = pm.groupby("rd")["av"].max()
    q_avail = sorted((str(av), str(rd)) for rd, av in q_meta.items())
    q_maps: dict[str, dict[str, float]] = {}
    for rd, g in pm.groupby("rd", sort=False):
        vals = np.nan_to_num(pd.to_numeric(g["n_top_pm_new_or_heavy_add"], errors="coerce").to_numpy(np.float64), nan=0.0)
        q_maps[str(rd)] = dict(zip(g["c6"], vals.tolist()))
    return {"ok": True, "q_avail": q_avail, "q_maps": q_maps}


def _query_pm_nh_day(p_idx: dict[str, Any], c6_list: list[str], as_of: str) -> tuple[dict[str, float], str]:
    lat_rd = ""
    for av, rd in p_idx.get("q_avail") or []:
        if av <= as_of:
            lat_rd = rd
    mp = (p_idx.get("q_maps") or {}).get(lat_rd, {})
    return {cs: float(mp.get(cs, 0.0)) for cs in c6_list}, lat_rd


def _load_hn_index(cutoff: str) -> dict[str, Any]:
    if not HN_PQ.exists():
        return {"ok": False, "err": f"MISSING_HN_PQ:{HN_PQ}", "av_dates": [], "ed_by_av": [], "by_c": {}}
    try:
        hn = pd.read_parquet(HN_PQ, columns=["code6", "pit_avail_date", "end_date", "pre_holder_num", "holder_num_chg_pct"])
    except Exception as exc:
        return {"ok": False, "err": f"ERR_HN_READ:{str(exc)[:120]}", "av_dates": [], "ed_by_av": [], "by_c": {}}
    hn["c6"] = hn["code6"].astype(str).str[:6].str.zfill(6)
    hn["av"] = hn["pit_avail_date"].astype(str).str[:10]
    hn["ed"] = hn["end_date"].astype(str).str[:10]
    hn = hn[hn["av"] <= cutoff].sort_values(["c6", "av", "ed"], kind="mergesort")
    av_meta = hn.groupby("av")["ed"].max().sort_index()
    hn["av_d"] = _to_days(hn["av"])
    hn["ed_d"] = _to_days(hn["ed"])
    hn["chg"] = pd.to_numeric(hn["holder_num_chg_pct"], errors="coerce").to_numpy(np.float32)
    hn["pre"] = pd.to_numeric(hn["pre_holder_num"], errors="coerce").to_numpy(np.float32)
    by_c = {
        cs: (g["av_d"].to_numpy(np.int32), g["ed_d"].to_numpy(np.int32), g["chg"].to_numpy(np.float32), g["pre"].to_numpy(np.float32))
        for cs, g in hn.groupby("c6", sort=False)
    }
    return {"ok": True, "av_dates": av_meta.index.tolist(), "ed_by_av": av_meta.tolist(), "by_c": by_c}


def _query_hn_day(hn_idx: dict[str, Any], c6_list: list[str], listed_map: dict[str, float], as_of: str) -> tuple[dict[str, tuple[float | None, float | None, float | None]], dict[str, Any]]:
    av_dates = hn_idx.get("av_dates") or []
    ed_list = hn_idx.get("ed_by_av") or []
    pos = bisect.bisect_right(av_dates, as_of)
    max_av = av_dates[pos - 1] if pos > 0 else ""
    max_ed = max(ed_list[:pos]) if pos > 0 else ""
    lag = _lag_days(as_of, max_av)
    crit = bool((not hn_idx.get("ok")) or (not max_av) or (lag > 7))
    meta = {"status": "OK" if (not crit) else ("ERR_MISSING" if not hn_idx.get("ok") else "STALE"), "max_avail": max_av, "max_end_date": max_ed, "lag_days": lag, "err": hn_idx.get("err", ""), "critical": crit}
    sd = int(_to_days(pd.Series([as_of]))[0])
    by_c = hn_idx.get("by_c") or {}
    out: dict[str, tuple[float | None, float | None, float | None]] = {}
    for cs in c6_list:
        rec = by_c.get(cs)
        if rec is None:
            out[cs] = (None, None, None)
            continue
        av_d, ed_d, chg, pre = rec
        k = int(np.searchsorted(av_d, sd, side="right")) - 1
        if k < 0:
            out[cs] = (None, None, None)
            continue
        sub_ed = ed_d[: k + 1]
        lat_pos = int(np.flatnonzero(sub_ed == int(sub_ed.max()))[-1])
        c0, p0 = float(chg[lat_pos]), float(pre[lat_pos])
        ld = float(listed_map.get(cs, 999.0))
        c0_v = c0 if np.isfinite(c0) else None
        p0_v = p0 if np.isfinite(p0) else None
        hn_clean = c0_v if (c0_v is not None and p0_v is not None and p0_v >= 100.0 and ld >= 120.0) else None
        out[cs] = (hn_clean, c0_v, p0_v)
    return out, meta


def _load_inst_survey_index(cutoff: str) -> dict[str, Any]:
    if not SV_PQ.exists():
        return {"ok": False, "err": f"MISSING_SV_PQ:{SV_PQ}", "av_dates": [], "sd_by_av": [], "by_c": {}}
    try:
        sv = pd.read_parquet(SV_PQ, columns=["code6", "pit_avail_date", "survey_date", "org_cnt"])
    except Exception as exc:
        return {"ok": False, "err": f"ERR_SV_READ:{str(exc)[:120]}", "av_dates": [], "sd_by_av": [], "by_c": {}}
    sv["c6"] = sv["code6"].astype(str).str[:6].str.zfill(6)
    sv["av"] = sv["pit_avail_date"].astype(str).str[:10]
    sv["sd"] = sv["survey_date"].astype(str).str[:10]
    sv = sv[sv["av"] <= cutoff].sort_values(["c6", "av", "sd"], kind="mergesort")
    if sv.empty:
        return {"ok": False, "av_dates": [], "sd_by_av": [], "by_c": {}}
    av_meta = sv.groupby("av")["sd"].max().sort_index()
    sv["av_d"] = _to_days(sv["av"])
    sv["sd_d"] = _to_days(sv["sd"])
    sv["org"] = pd.to_numeric(sv["org_cnt"], errors="coerce").fillna(0).to_numpy(np.int32)
    by_c = {
        cs: (g["av_d"].to_numpy(np.int32), g["sd_d"].to_numpy(np.int32), g["org"].to_numpy(np.int32))
        for cs, g in sv.groupby("c6", sort=False)
    }
    return {"ok": True, "av_dates": av_meta.index.tolist(), "sd_by_av": av_meta.tolist(), "by_c": by_c}


def _query_inst_survey_day(sv_idx: dict[str, Any], c6_list: list[str], as_of: str) -> tuple[dict[str, tuple[int, int]], dict[str, Any]]:
    if not sv_idx.get("ok"):
        st = "ERR_READ" if sv_idx.get("err") else "MISSING_FALLBACK"
        meta = {"status": st, "err": sv_idx.get("err", ""), "max_avail": "", "max_survey_date": "", "lag_days": 9999, "critical": True}
        return {cs: (0, 0) for cs in c6_list}, meta
    av_dates = sv_idx.get("av_dates") or []
    sd_list = sv_idx.get("sd_by_av") or []
    pos = bisect.bisect_right(av_dates, as_of)
    max_av = av_dates[pos - 1] if pos > 0 else ""
    max_sd = max(sd_list[:pos]) if pos > 0 else ""
    lag = _lag_days(as_of, max_av)
    crit = bool((not max_av) or (lag > 7))
    meta = {"status": "OK" if (not crit) else "STALE", "max_avail": max_av, "max_survey_date": max_sd, "lag_days": lag, "critical": crit}
    sd_i = int(_to_days(pd.Series([as_of]))[0])
    by_c = sv_idx.get("by_c") or {}
    out: dict[str, tuple[int, int]] = {}
    for cs in c6_list:
        rec = by_c.get(cs)
        if rec is None:
            out[cs] = (0, 0)
            continue
        av_d, sd_d, org = rec
        hi = int(np.searchsorted(av_d, sd_i, side="right"))
        if hi <= 0:
            out[cs] = (0, 0)
            continue
        lo90 = int(np.searchsorted(av_d[:hi], sd_i - 180, side="left"))
        mw = sd_d[lo90:hi] >= (sd_i - 29)
        if not mw.any():
            out[cs] = (0, 0)
            continue
        out[cs] = (int(mw.sum()), int(org[lo90:hi][mw].sum()))
    return out, meta


def _load_block_trade_index(cutoff: str) -> dict[str, Any]:
    if not BT_PQ.exists():
        return {"ok": False, "err": f"MISSING_BT_PQ:{BT_PQ}", "av_dates": [], "td_by_av": [], "by_c": {}}
    try:
        bt = pd.read_parquet(BT_PQ, columns=["trade_date", "pit_avail_date", "code6", "deal_amt_yuan", "is_inst_buyer"])
    except Exception as exc:
        return {"ok": False, "err": f"ERR_BT_READ:{str(exc)[:120]}", "av_dates": [], "td_by_av": [], "by_c": {}}
    bt["c6"] = bt["code6"].astype(str).str[:6].str.zfill(6)
    bt["av"] = bt["pit_avail_date"].astype(str).str[:10]
    bt["td"] = bt["trade_date"].astype(str).str[:10]
    bt = bt[bt["av"] <= cutoff].sort_values(["c6", "av", "td"], kind="mergesort")
    if bt.empty:
        return {"ok": False, "av_dates": [], "td_by_av": [], "by_c": {}}
    av_meta = bt.groupby("av")["td"].max().sort_index()
    bt["av_d"] = _to_days(bt["av"])
    bt["td_d"] = _to_days(bt["td"])
    bt["amt_yi"] = (pd.to_numeric(bt["deal_amt_yuan"], errors="coerce").fillna(0.0) / 1e8).to_numpy(np.float32)
    bt["ib"] = bt["is_inst_buyer"].fillna(False).to_numpy(bool)
    by_c = {
        cs: (g["av_d"].to_numpy(np.int32), g["td_d"].to_numpy(np.int32), g["amt_yi"].to_numpy(np.float32), g["ib"].to_numpy(bool))
        for cs, g in bt.groupby("c6", sort=False)
    }
    return {"ok": True, "av_dates": av_meta.index.tolist(), "td_by_av": av_meta.tolist(), "by_c": by_c}


def _query_block_trade_day(
    bt_idx: dict[str, Any], c6_list: list[str], rfm_map: dict[str, float], as_of: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    if not bt_idx.get("ok"):
        st = "ERR_READ" if bt_idx.get("err") else "MISSING_FALLBACK"
        meta = {"status": st, "err": bt_idx.get("err", ""), "max_avail": "", "max_trade_date": "", "lag_days": 9999, "critical": True}
        return {cs: 0.0 for cs in c6_list}, meta
    av_dates = bt_idx.get("av_dates") or []
    td_list = bt_idx.get("td_by_av") or []
    pos = bisect.bisect_right(av_dates, as_of)
    max_av = av_dates[pos - 1] if pos > 0 else ""
    max_td = max(td_list[:pos]) if pos > 0 else ""
    lag = _lag_days(as_of, max_av)
    crit = bool((not max_av) or (lag > 7))
    meta = {"status": "OK" if (not crit) else "STALE", "max_avail": max_av, "max_trade_date": max_td, "lag_days": lag, "critical": crit}
    sd_i = int(_to_days(pd.Series([as_of]))[0])
    by_c = bt_idx.get("by_c") or {}
    out: dict[str, float] = {}
    for cs in c6_list:
        rec = by_c.get(cs)
        if rec is None:
            out[cs] = 0.0
            continue
        av_d, td_d, amt_yi, ib = rec
        hi = int(np.searchsorted(av_d, sd_i, side="right"))
        if hi <= 0:
            out[cs] = 0.0
            continue
        lo60 = int(np.searchsorted(av_d[:hi], sd_i - 120, side="left"))
        m_w = td_d[lo60:hi] >= (sd_i - 59)
        if not m_w.any():
            out[cs] = 0.0
            continue
        bi = ib[lo60:hi][m_w]
        if not bi.any():
            out[cs] = 0.0
            continue
        iamt = float(amt_yi[lo60:hi][m_w][bi].sum())
        rfm_v = float(np.float32(rfm_map.get(cs, 50.0)))
        out[cs] = float(np.float32(iamt / rfm_v * 100.0)) if (np.isfinite(rfm_v) and rfm_v >= 1.0) else 0.0
    return out, meta


def build_l48_ctx(cutoff: str) -> dict[str, Any]:
    """Load strictly PIT <= cutoff attention indices once for single or multi-date L4.8/L5.0 scoring."""
    import gc
    ctx = {
        "cutoff": cutoff,
        "zsxq": _load_zsxq_index(cutoff),
        "brok": _load_brok_index(cutoff),
        "lhb": _load_lhb_inst_index(cutoff),
        "fund": _load_fund_full_index(cutoff),
        "pm": _load_pm_nh_index(cutoff),
        "hn": _load_hn_index(cutoff),
        "sv": _load_inst_survey_index(cutoff),
        "bt": _load_block_trade_index(cutoff),
    }
    gc.collect()
    return ctx


def _apply_row_l48(
    br: str, sc0: float, z_en: bool, z_gap: int, z_c30: int,
    b_gap: int, b_c90: int, b_orgs: int, lhb_i60: int,
    fc_v: float, pm_v: float, hn_clean: float | None,
    clamp_95: bool = True,
) -> tuple[float, bool]:
    sc = float(sc0)
    def _upd(val: float) -> float:
        return max(val, 95.01) if clamp_95 else val

    if z_en and (z_gap > 14 or z_c30 < 3):
        sc = _upd(sc - 5.0)
    if br == "POL" and b_c90 == 0:
        sc = _upd(sc - 3.0)
    if br == "SG" and (b_gap <= 30 or b_orgs >= 2):
        sc = _upd(sc + 3.0)
    if br == "PB":
        if lhb_i60 >= 1:
            sc = _upd(sc + 3.0)
        if b_gap <= 30 or b_orgs >= 2:
            sc = _upd(sc + 3.0)
        if b_c90 == 0:
            sc = _upd(sc - 3.0)
    if br == "US":
        if b_gap <= 30 or b_orgs >= 2:
            sc = _upd(sc + 3.0)
        if b_c90 == 0:
            sc = _upd(sc - 3.0)
    if br != "PB" and pm_v == 0.0 and fc_v > 350.0:
        cr_pen = min(max((fc_v - 350.0) / 200.0, 0.0), 1.0)
        sc = _upd(sc - 3.5 * cr_pen)
    if br in ("SG", "PB", "US"):
        pm_bon = 4.0 if pm_v >= 2.0 else (2.5 if pm_v >= 1.0 else 0.0)
        if pm_bon > 0.0:
            sc = _upd(sc + pm_bon)
    if br == "PB" and (hn_clean is not None) and (hn_clean >= 10.0):
        return -1e9, True
    return sc, False


def apply_l48_attention(
    cands: list[dict[str, Any]], as_of: str, feed_status: dict[str, Any] | None = None,
    l48_ctx: dict[str, Any] | None = None, thr: float = 95.0,
) -> dict[str, Any]:
    """Apply L4.8 (S5_HNVETO_NOBT) strictly PIT <= as_of adjustments on passed candidates."""
    ctx = l48_ctx if (l48_ctx is not None and str(l48_ctx.get("cutoff", "")) >= as_of) else build_l48_ctx(as_of)
    pass_rows = [r for r in cands if float(r.get("score", -1e9)) >= thr]
    c6_pass = list(dict.fromkeys(str(r["code"]).zfill(6) for r in pass_rows))
    ld_map = {str(r["code"]).zfill(6): float((r.get("breakdown") or {}).get("listed_days", r.get("listed_days", 999.0))) for r in pass_rows}

    z_map, z_meta = _query_zsxq_day(ctx["zsxq"], c6_pass, as_of)
    b_map, b_meta = _query_brok_day(ctx["brok"], c6_pass, as_of)
    l_map, l_meta = _query_lhb_inst_day(ctx["lhb"], c6_pass, as_of)
    f_map, fh_rd = _query_fund_full_day(ctx["fund"], c6_pass, as_of)
    p_map, pm_rd = _query_pm_nh_day(ctx["pm"], c6_pass, as_of)
    hn_map, hn_meta = _query_hn_day(ctx["hn"], c6_pass, ld_map, as_of)

    if isinstance(feed_status, dict):
        feed_status["zsxq_clean"] = z_meta
        feed_status["broker_reports"] = b_meta
        feed_status["lhb_inst"] = l_meta
        feed_status["fund_holdings_full"] = {"status": "OK" if fh_rd else "EMPTY", "report_date": fh_rd, "critical": bool(not fh_rd)}
        feed_status["top50_pm_consensus"] = {"status": "OK" if pm_rd else "EMPTY", "report_date": pm_rd, "critical": bool(not pm_rd)}
        feed_status["holder_num"] = hn_meta

    n_adj, n_bt_drop, n_hn_veto, n_sil = 0, 0, 0, 0
    vetoed_rows: list[dict[str, Any]] = []
    for r in cands:
        sc_pre = float(r.get("score", -1e9))
        bd = dict(r.get("breakdown") or {})
        if sc_pre < thr:
            r["l48_delta"] = 0.0
            r["l48_detail"] = {}
            bd.update({"sc_l47": round(sc_pre, 6), "l48_delta": 0.0})
            r["breakdown"] = bd
            continue
        cs, br = str(r["code"]).zfill(6), str(r.get("branch") or r.get("strat") or "")
        z_gap, z_c30 = z_map[cs]
        b_gap, b_c90, b_orgs = b_map[cs]
        lhb_i60, fc_v, pm_v = l_map[cs], f_map[cs], p_map[cs]
        hn_clean, hn_raw, _ = hn_map[cs]
        sc_new, vetoed = _apply_row_l48(
            br, sc_pre, bool(z_meta["enabled"]), z_gap, z_c30, b_gap, b_c90, b_orgs, lhb_i60, fc_v, pm_v, hn_clean,
        )
        passed_new = (not vetoed) and (sc_new >= thr)
        delta = (-1e9) if vetoed else round(sc_new - sc_pre, 4)
        detail = {
            "zsxq_gap": int(z_gap), "zsxq_cnt30": int(z_c30), "zsxq_enabled": bool(z_meta["enabled"]),
            "brok_gap": int(b_gap), "brok90": int(b_c90), "orgs": int(b_orgs),
            "lhb_inst60": int(lhb_i60), "fc_full": round(float(fc_v), 1), "pm_nh": round(float(pm_v), 1),
            "hn_chg": (round(float(hn_clean), 2) if hn_clean is not None else None),
            "hn_raw_chg": (round(float(hn_raw), 2) if hn_raw is not None else None),
            "vetoed": bool(vetoed),
        }
        r["score"] = -1e9 if vetoed else round(sc_new, 6)
        r["passed"] = bool(passed_new)
        r["excess"] = round(float(r["score"]) - thr, 4)
        r["l48_delta"] = delta
        r["l48_detail"] = detail
        bd.update({"sc_l47": round(sc_pre, 6), "l48_delta": delta, "l48_detail": detail})
        r["breakdown"] = bd
        if vetoed:
            n_hn_veto += 1
            vetoed_rows.append({"code": cs, "name": r.get("name"), "branch": br, "reason": f"PB_HN_DISP({hn_clean:+.1f}%)"})
        if bool(z_meta["enabled"]) and (z_gap > 14 or z_c30 < 3):
            n_sil += 1
        if abs(delta) > 1e-6:
            n_adj += 1

    return {
        "as_of": as_of, "n_in_passed": len(pass_rows), "n_adjusted": n_adj,
        "n_zsxq_silenced": n_sil, "n_bt_dropped": n_bt_drop, "n_hn_vetoed": n_hn_veto,
        "vetoed": vetoed_rows[:15], "zsxq_meta": z_meta, "brok_meta": b_meta,
        "lhb_meta": l_meta, "hn_meta": hn_meta, "fh_rd": fh_rd, "pm_rd": pm_rd,
    }


def _query_l50_maps(
    ctx: dict[str, Any], q_rows: list[dict[str, Any]], as_of: str, feed_status: dict[str, Any] | None,
) -> dict[str, Any]:
    if "sv" not in ctx:
        ctx["sv"] = _load_inst_survey_index(str(ctx.get("cutoff") or as_of))
    if "bt" not in ctx:
        ctx["bt"] = _load_block_trade_index(str(ctx.get("cutoff") or as_of))
    c6_q = list(dict.fromkeys(str(r["code"]).zfill(6) for r in q_rows))
    ld_map, rfm_map = {}, {}
    for r in q_rows:
        cs = str(r["code"]).zfill(6)
        bd = r.get("breakdown") or {}
        ld_map[cs] = float(bd.get("listed_days", r.get("listed_days", 999.0)))
        rv = float(r.get("float_mv_yi", bd.get("float_mv_yi", 50.0)) or 50.0)
        rfm_map[cs] = rv if (np.isfinite(rv) and rv >= 1.0) else 50.0

    z_map, z_meta = _query_zsxq_day(ctx["zsxq"], c6_q, as_of)
    b_map, b_meta = _query_brok_day(ctx["brok"], c6_q, as_of)
    l_map, l_meta = _query_lhb_inst_day(ctx["lhb"], c6_q, as_of)
    f_map, fh_rd = _query_fund_full_day(ctx["fund"], c6_q, as_of)
    p_map, pm_rd = _query_pm_nh_day(ctx["pm"], c6_q, as_of)
    hn_map, hn_meta = _query_hn_day(ctx["hn"], c6_q, ld_map, as_of)
    sv_map, sv_meta = _query_inst_survey_day(ctx["sv"], c6_q, as_of)
    bt_map, bt_meta = _query_block_trade_day(ctx["bt"], c6_q, rfm_map, as_of)

    if isinstance(feed_status, dict):
        feed_status["zsxq_clean"] = z_meta
        feed_status["broker_reports"] = b_meta
        feed_status["lhb_inst"] = l_meta
        feed_status["fund_holdings_full"] = {"status": "OK" if fh_rd else "EMPTY", "report_date": fh_rd, "critical": bool(not fh_rd)}
        feed_status["top50_pm_consensus"] = {"status": "OK" if pm_rd else "EMPTY", "report_date": pm_rd, "critical": bool(not pm_rd)}
        feed_status["holder_num"] = hn_meta
        feed_status["inst_survey"] = sv_meta
        feed_status["block_trade"] = bt_meta
    return {
        "z": z_map, "z_meta": z_meta, "b": b_map, "b_meta": b_meta, "l": l_map, "l_meta": l_meta,
        "f": f_map, "fh_rd": fh_rd, "p": p_map, "pm_rd": pm_rd, "hn": hn_map, "hn_meta": hn_meta,
        "sv": sv_map, "sv_meta": sv_meta, "bt": bt_map, "bt_meta": bt_meta,
    }


def apply_pb_dma20_band(cands: list[dict[str, Any]], spec: dict[str, Any], thr: float = 95.0) -> None:
    """Replace old 4-knot PB dma20 PWL with L5.2 flat band [-3%, +8%] -> 15pt AFTER L4.8/L5.0 attention (matches stage1_experiments)."""
    if not bool(spec.get("pb_dma20_band_enabled", False)):
        return
    lo_b = float(spec.get("pb_dma20_band_lo", -0.03))
    hi_b = float(spec.get("pb_dma20_band_hi", 0.08))
    pts_b = float(spec.get("pb_dma20_band_pts", 15.0))
    for r in cands:
        if str(r.get("branch") or r.get("strat") or "") != "PB":
            continue
        sc_cur = float(r.get("score", -1e9))
        if sc_cur <= -1e8:
            continue
        dma20_v = r.get("dist_ma20")
        if dma20_v is None or not np.isfinite(float(dma20_v)):
            continue
        dma_f = float(dma20_v)
        old_pb = float(np.interp(dma_f, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0]))
        new_pb = pts_b if (lo_b <= dma_f <= hi_b) else 0.0
        sc_new = sc_cur - old_pb + new_pb
        r["score"] = round(sc_new, 6)
        r["passed"] = bool(sc_new >= thr)
        r["excess"] = round(sc_new - thr, 4)
        bd = r.get("breakdown")
        if isinstance(bd, dict):
            bd["pb_dma20_delta"] = round(new_pb - old_pb, 6)


def apply_l50_attention(
    cands: list[dict[str, Any]], as_of: str, feed_status: dict[str, Any] | None = None,
    l48_ctx: dict[str, Any] | None = None, thr: float = 95.0, pol_min_n: int = 2,
    nonpol_vol1d_veto: bool = False, vol1d_avm_min: float = 1.8, vol1d_prev_avm_max: float = 1.5,
    model_id: str = "L5_CORE_CLEAN", pb_band_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply L5.0 (L5_CORE_CLEAN) strictly PIT <= as_of adjustments & post-adj POL n>=2 gate."""
    ctx = l48_ctx if (l48_ctx is not None and str(l48_ctx.get("cutoff", "")) >= as_of) else build_l48_ctx(as_of)
    pass_rows = [r for r in cands if float(r.get("score", -1e9)) >= thr]
    us_88_rows = [r for r in cands if str(r.get("branch") or r.get("strat") or "") == "US" and 88.0 <= float(r.get("score", -1e9)) < thr]
    sub95_rows = [r for r in cands if str(r.get("branch") or r.get("strat") or "") != "ROT" and 91.0 <= float(r.get("score", -1e9)) < thr]
    qm = _query_l50_maps(ctx, pass_rows + us_88_rows + sub95_rows, as_of, feed_status)
    z_en = bool(qm["z_meta"]["enabled"])

    stats = {"n_adj": 0, "n_sil": 0, "n_hn": 0, "n_kick": 0, "n_gt180": 0, "n_sv30": 0, "n_bt60": 0, "n_z25": 0}
    vetoed_rows, kicked_rows, sv_rows, bt_rows, lone_rows = [], [], [], [], []
    for r in cands:
        sc_pre = float(r.get("score", -1e9))
        bd = dict(r.get("breakdown") or {})
        cs, br = str(r["code"]).zfill(6), str(r.get("branch") or r.get("strat") or "")
        if br == "ROT":
            r.update({"score": -1e9, "passed": False, "excess": -1e9, "l48_delta": 0.0, "l50_delta": 0.0, "blocked_reason": "ROT_DISABLED"})
            continue
        if sc_pre < thr and not (br == "US" and sc_pre >= 88.0):
            r.update({"l48_delta": 0.0, "l50_delta": 0.0, "l48_detail": {}, "l50_detail": {}})
            bd.update({"sc_l47": round(sc_pre, 6), "l48_delta": 0.0, "l50_delta": 0.0})
            r["breakdown"] = bd
            continue

        z_gap, z_c30 = qm["z"][cs]
        b_gap, b_c90, b_orgs = qm["b"][cs]
        lhb_i60, fc_v, pm_v = qm["l"][cs], qm["f"][cs], qm["p"][cs]
        hn_clean, hn_raw, _ = qm["hn"][cs]
        sv_cnt30, sv_org30 = qm["sv"][cs]
        bt_rfm60 = qm["bt"][cs]

        sc_before_hn = None
        if sc_pre >= thr:
            sc, hn_vetoed = _apply_row_l48(br, sc_pre, z_en, z_gap, z_c30, b_gap, b_c90, b_orgs, lhb_i60, fc_v, pm_v, hn_clean, clamp_95=False)
            if hn_vetoed:
                sc_before_hn, _ = _apply_row_l48(br, sc_pre, z_en, z_gap, z_c30, b_gap, b_c90, b_orgs, lhb_i60, fc_v, pm_v, None, clamp_95=False)
        else:
            sc, hn_vetoed = sc_pre, False

        abps = float(r.get("abps", bd.get("abps", 0.0)) or 0.0)
        amt_yi = float(r.get("amt_yi") or 0.0)
        strict_kick = (not hn_vetoed) and (br == "POL") and (abps < 3.5) and (((b_c90 == 0) and (fc_v < 30.0)) or (z_en and (z_gap > 14 or z_c30 < 3)))
        kicked = hn_vetoed or strict_kick
        if strict_kick:
            sc = -1e9

        gt180_pen = -3.0 if ((not kicked) and br == "POL" and sc >= thr and amt_yi > 180.0) else 0.0
        sc = (sc + gt180_pen) if not kicked else -1e9

        sv30_bon = 4.0 if ((not kicked) and br == "US" and sc >= 88.0 and (sv_org30 >= 20 or sv_cnt30 >= 2)) else 0.0
        sc = (sc + sv30_bon) if not kicked else -1e9

        bt60_bon = 3.0 if ((not kicked) and br == "POL" and sc >= thr and bt_rfm60 > 0.5) else 0.0
        sc = (sc + bt60_bon) if not kicked else -1e9

        z25_bon = 2.0 if ((not kicked) and z_en and sc >= thr and z_c30 > 25) else 0.0
        sc = (sc + z25_bon) if not kicked else -1e9

        delta = -1e9 if kicked else round(sc - sc_pre, 4)
        detail = {
            "zsxq_gap": int(z_gap), "zsxq_cnt30": int(z_c30), "zsxq_enabled": z_en,
            "brok_gap": int(b_gap), "brok90": int(b_c90), "orgs": int(b_orgs),
            "lhb_inst60": int(lhb_i60), "fc_full": round(float(fc_v), 1), "pm_nh": round(float(pm_v), 1),
            "hn_chg": (round(float(hn_clean), 2) if hn_clean is not None else None),
            "sv_cnt_30d": int(sv_cnt30), "sv_org_30d": int(sv_org30),
            "bt_inst_rfm_pct_60d": round(float(bt_rfm60), 4),
            "gt180_pen": gt180_pen, "sv30_bon": sv30_bon, "bt60_bon": bt60_bon, "zsxq_hot25_bon": z25_bon,
            "strict_kicked": bool(strict_kick), "vetoed": bool(hn_vetoed),
            "sc_before_hn_veto": (round(float(sc_before_hn), 4) if sc_before_hn is not None else None),
        }
        r["score"] = -1e9 if kicked else round(sc, 6)
        r["passed"] = (not kicked) and (sc >= thr)
        r["excess"] = -1e9 if kicked else round(float(r["score"]) - thr, 4)
        r["l48_delta"] = delta
        r["l50_delta"] = delta
        r["l48_detail"] = detail
        r["l50_detail"] = detail
        if hn_vetoed:
            r["blocked_reason"] = f"PB_HN_DISP({hn_clean:+.1f}%)"
            stats["n_hn"] += 1
            vetoed_rows.append({"code": cs, "name": r.get("name"), "branch": br, "reason": r["blocked_reason"]})
        elif strict_kick:
            r["blocked_reason"] = "POL_MICROCAP_STRICT_KICK"
            stats["n_kick"] += 1
            kicked_rows.append({"code": cs, "name": r.get("name"), "abps": round(abps, 2), "amt_yi": round(amt_yi, 2), "z_c30": int(z_c30), "z_gap": int(z_gap), "brok90": int(b_c90), "fc_full": round(float(fc_v), 1)})
        bd.update({"sc_l47": round(sc_pre, 6), "l48_delta": delta, "l50_delta": delta, "l48_detail": detail, "l50_detail": detail})
        r["breakdown"] = bd
        if z_en and (z_gap > 14 or z_c30 < 3): stats["n_sil"] += 1
        if gt180_pen < 0: stats["n_gt180"] += 1
        if sv30_bon > 0:
            stats["n_sv30"] += 1
            sv_rows.append({"code": cs, "name": r.get("name"), "sc_pre": round(sc_pre, 2), "sc_post": round(sc, 2), "sv_cnt30": int(sv_cnt30), "sv_org30": int(sv_org30)})
        if bt60_bon > 0:
            stats["n_bt60"] += 1
            bt_rows.append({"code": cs, "name": r.get("name"), "bt_rfm60": round(float(bt_rfm60), 3), "sc_post": round(sc, 2)})
        if z25_bon > 0: stats["n_z25"] += 1
        if abs(delta) > 1e-6: stats["n_adj"] += 1

    if pb_band_spec is not None:
        apply_pb_dma20_band(cands, pb_band_spec, thr=thr)

    vol1d_blocked: list[dict[str, Any]] = []
    if nonpol_vol1d_veto:
        for r in cands:
            br_s = str(r.get("branch") or r.get("strat") or "")
            if br_s == "POL" or (not bool(r.get("passed"))) or float(r.get("score", -1e9)) < thr:
                continue
            avm_c = r.get("avm20_l51")
            avm_p = r.get("prev_avm20_l51")
            if (avm_c is not None) and (avm_p is not None) and np.isfinite(avm_c) and np.isfinite(avm_p):
                if float(avm_p) < float(vol1d_prev_avm_max) and float(avm_c) >= float(vol1d_avm_min):
                    vol1d_blocked.append({
                        "code": str(r["code"]).zfill(6), "ticker": r.get("ticker"), "name": r.get("name"),
                        "branch": br_s, "sw2": r.get("sw2"),
                        "score_before_gate": round(float(r["score"]), 4),
                        "avm20": round(float(avm_c), 3), "prev_avm20": round(float(avm_p), 3),
                        "blocked_reason": "NONPOL_VOL1D_FIRST_SPIKE",
                    })
                    r["score"] = -1e9
                    r["passed"] = False
                    r["excess"] = -1e9
                    r["blocked_reason"] = "NONPOL_VOL1D_FIRST_SPIKE"
                    r["breakdown"]["blocked_reason"] = "NONPOL_VOL1D_FIRST_SPIKE"
                    r["breakdown"]["score_before_vol1d"] = round(float(vol1d_blocked[-1]["score_before_gate"]), 4)

    pol_pass = [r for r in cands if str(r.get("branch") or r.get("strat") or "") == "POL" and bool(r.get("passed")) and float(r.get("score", -1e9)) >= thr]
    if 0 < len(pol_pass) < int(pol_min_n):
        for r in pol_pass:
            lone_rows.append({
                "code": str(r["code"]).zfill(6), "ticker": r.get("ticker"), "name": r.get("name"), "sw2": r.get("sw2"),
                "score_before_gate": round(float(r["score"]), 4), "amt_yi": r.get("amt_yi"), "abps": r.get("abps"),
                "blocked_reason": f"POL_LONE_WOLF_N{len(pol_pass)}",
            })
            r["score"] = -1e9
            r["passed"] = False
            r["excess"] = -1e9
            r["blocked_reason"] = f"POL_LONE_WOLF_N{len(pol_pass)}"
            r["breakdown"]["blocked_reason"] = r["blocked_reason"]

    import l51_wideband_helper as wb_h
    wide_cands = wb_h.collect_eod_wide_candidates(
        cands, qm, _apply_row_l48, thr=thr, pol_min_n=pol_min_n,
        vol1d_avm_min=vol1d_avm_min, vol1d_prev_avm_max=vol1d_prev_avm_max,
    )
    return {
        "as_of": as_of, "model_id": model_id, "n_in_passed": len(pass_rows),
        "n_wide_candidates": len(wide_cands), "wide_candidates": wide_cands,
        "n_nonpol_vol1d_blocked": len(vol1d_blocked), "nonpol_vol1d_blocked": vol1d_blocked,
        "n_adjusted": stats["n_adj"], "n_zsxq_silenced": stats["n_sil"], "n_hn_vetoed": stats["n_hn"],
        "n_pol_strict_kicked": stats["n_kick"], "n_pol_gt180_pen": stats["n_gt180"],
        "n_us_sv30_boosted": stats["n_sv30"], "n_pol_bt60_boosted": stats["n_bt60"],
        "n_zsxq_hot25_boosted": stats["n_z25"], "n_pol_lone_wolf_blocked": len(lone_rows),
        "vetoed": vetoed_rows[:15], "pol_strict_kicked": kicked_rows[:15],
        "us_sv30_boosted": sv_rows[:15], "pol_bt60_boosted": bt_rows[:15], "pol_lone_wolf_blocked": lone_rows,
        "zsxq_meta": qm["z_meta"], "brok_meta": qm["b_meta"], "lhb_meta": qm["l_meta"],
        "hn_meta": qm["hn_meta"], "sv_meta": qm["sv_meta"], "bt_meta": qm["bt_meta"],
        "fh_rd": qm["fh_rd"], "pm_rd": qm["pm_rd"],
    }

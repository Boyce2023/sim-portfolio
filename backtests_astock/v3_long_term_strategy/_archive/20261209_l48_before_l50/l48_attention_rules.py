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
    meta = {"status": st, "max_eod": max_eod, "lag_days": lag, "enabled": enabled, "critical": False}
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
    meta = {"status": "OK" if (max_dt and lag <= 7) else "STALE", "max_date": max_dt, "delta_max_date": b_idx.get("delta_max", ""), "lag_days": lag, "critical": False}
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
    meta = {"status": "OK" if max_dt else "EMPTY", "max_date": max_dt, "lhb_hist_max": l_idx.get("hist_max", ""), "sfc_max": l_idx.get("sfc_max", ""), "critical": False}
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
        return {"ok": False, "av_dates": [], "ed_by_av": [], "by_c": {}}
    hn = pd.read_parquet(HN_PQ, columns=["code6", "pit_avail_date", "end_date", "pre_holder_num", "holder_num_chg_pct"])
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
    meta = {"status": "OK" if (max_av and lag <= 7) else "STALE", "max_avail": max_av, "max_end_date": max_ed, "lag_days": lag, "critical": False}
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


def build_l48_ctx(cutoff: str) -> dict[str, Any]:
    """Load strictly PIT <= cutoff attention indices once for single or multi-date L4.8 scoring."""
    import gc
    ctx = {
        "cutoff": cutoff,
        "zsxq": _load_zsxq_index(cutoff),
        "brok": _load_brok_index(cutoff),
        "lhb": _load_lhb_inst_index(cutoff),
        "fund": _load_fund_full_index(cutoff),
        "pm": _load_pm_nh_index(cutoff),
        "hn": _load_hn_index(cutoff),
    }
    gc.collect()
    return ctx


def _apply_row_l48(
    br: str, sc0: float, z_en: bool, z_gap: int, z_c30: int,
    b_gap: int, b_c90: int, b_orgs: int, lhb_i60: int,
    fc_v: float, pm_v: float, hn_clean: float | None,
) -> tuple[float, bool]:
    sc = float(sc0)
    if z_en and (z_gap > 14 or z_c30 < 3):
        sc = max(sc - 5.0, 95.01)
    if br == "POL" and b_c90 == 0:
        sc = max(sc - 3.0, 95.01)
    if br == "SG" and (b_gap <= 30 or b_orgs >= 2):
        sc = max(sc + 3.0, 95.01)
    if br == "PB":
        if lhb_i60 >= 1:
            sc = max(sc + 3.0, 95.01)
        if b_gap <= 30 or b_orgs >= 2:
            sc = max(sc + 3.0, 95.01)
        if b_c90 == 0:
            sc = max(sc - 3.0, 95.01)
    if br == "US":
        if b_gap <= 30 or b_orgs >= 2:
            sc = max(sc + 3.0, 95.01)
        if b_c90 == 0:
            sc = max(sc - 3.0, 95.01)
    if br != "PB" and pm_v == 0.0 and fc_v > 350.0:
        cr_pen = min(max((fc_v - 350.0) / 200.0, 0.0), 1.0)
        sc = max(sc - 3.5 * cr_pen, 95.01)
    if br in ("SG", "PB", "US"):
        pm_bon = 4.0 if pm_v >= 2.0 else (2.5 if pm_v >= 1.0 else 0.0)
        if pm_bon > 0.0:
            sc = max(sc + pm_bon, 95.01)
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
        feed_status["fund_holdings_full"] = {"status": "OK" if fh_rd else "EMPTY", "report_date": fh_rd, "critical": False}
        feed_status["top50_pm_consensus"] = {"status": "OK" if pm_rd else "EMPTY", "report_date": pm_rd, "critical": False}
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

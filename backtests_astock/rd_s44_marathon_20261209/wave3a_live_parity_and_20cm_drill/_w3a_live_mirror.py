#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3a_live_mirror.py — Exact bit-for-bit fast in-memory mirror of live fast_20cm_ranglu_today.py."""
from __future__ import annotations

import bisect
import datetime
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SCRIPTS = SIM / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import fast_20cm_ranglu_today as f20  # noqa: E402
import zsxq_pit_theme_overlay as zov  # noqa: E402

W1_IND_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/zsxq_industry_ts_pit.parquet"
CSI1000_JSON = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/csi1000_daily.json"
HN_PQ = SIM / "data/attention_pit/holder_num_pit_2021_2026.parquet"
BROK_PQ = SIM / "data/a_broker_reports_5y_pit.parquet"


def load_live_stores() -> dict[str, Any]:
    """Preload all PIT tables once in memory with identical schemas to fast_20cm_ranglu_today.py."""
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "close", "pre_close",
        "open_ret", "ret", "ret_20d", "adj_close", "amt_yi", "float_mv_yi", "real_free_mcap_yi", "ret_5d",
        "is_zt", "is_yizi", "streak", "zt_cnt_60d", "seal_ratio", "lhb_inst_net_yi",
        "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    sf = pq.read_table(f20.TABLE1_PQ, columns=cols, filters=[("date", ">=", "2023-11-01"), ("date", "<=", "2026-12-03")]).to_pandas()
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    sf = sf.sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    sf_by_dt = {dt: g.reset_index(drop=True) for dt, g in sf.groupby("date", sort=False)}
    sf_20_by_c6 = {c6: g.sort_values("date").reset_index(drop=True) for c6, g in sf[sf["code6"].str.startswith(("300", "301", "688", "689"))].groupby("code6", sort=False)}
    all_dts = sorted(sf_by_dt.keys())

    # KPL merged records indexed by date (keep raw stock entries so both str(s) bug and s[0] fix can run!)
    kpl_raw: dict[str, list[tuple[str, list[Any]]]] = {}
    with open(f20.KPL_MERGED, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            dt_s = str(obj.get("date", ""))[:10]
            if "2024-06-01" <= dt_s <= "2026-12-03":
                kpl_raw[dt_s] = [(str(p.get("plate") or "").strip(), list(p.get("stocks") or [])) for p in obj.get("plates", []) if str(p.get("plate") or "").strip()]

    # Fund holdings (for 4Y fund>=2 & L4 B2 full_fc)
    fh = pq.read_table(f20.FUND_HOLD_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt"]).to_pandas()
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["rpt"] = pd.to_datetime(fh["report_date"]).dt.strftime("%Y-%m-%d")
    fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    fh_by_c6 = {c6: g.sort_values(["rpt", "avail"]) for c6, g in fh.groupby("c6", sort=False)}
    fh_full = fh[pd.to_datetime(fh["rpt"]).dt.month.isin([6, 12])].sort_values(["c6", "avail", "rpt"])
    fh_full_by_c6 = {c6: g for c6, g in fh_full.groupby("c6", sort=False)}

    t50 = pq.read_table(f20.TOP50_PM_PQ, columns=["pool_type", "report_date", "pit_avail_date", "stock_code", "n_top_pm_hold"]).to_pandas()
    t50 = t50[t50["pool_type"] == "prev_year_top50_pit"].copy()
    t50["c6"] = t50["stock_code"].astype(str).str[:6].str.zfill(6)
    t50["rpt"] = pd.to_datetime(t50["report_date"]).dt.strftime("%Y-%m-%d")
    t50["avail"] = pd.to_datetime(t50["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    t50_by_c6 = {c6: g.sort_values(["rpt", "avail"]) for c6, g in t50.groupby("c6", sort=False)}
    return {
        "sf": sf, "sf_by_dt": sf_by_dt, "sf_20_by_c6": sf_20_by_c6, "all_dts": all_dts,
        "kpl_raw": kpl_raw, "fh_by_c6": fh_by_c6, "fh_full_by_c6": fh_full_by_c6, "t50_by_c6": t50_by_c6,
    }


def load_live_stores_extra(stores: dict[str, Any]) -> dict[str, Any]:
    """Attach ZSXQ, W1 KPL_THEME, US ETFs, CSI1000, Seesaw-Lead, and C2 attention stores."""
    zs = pq.read_table(f20.ZSXQ_STK_PQ, columns=["trade_date", "code6", "eod_indep_cnt", "eod_repeat_ratio"],
                       filters=[("trade_date", ">=", "2025-01-01"), ("trade_date", "<=", "2026-12-03")]).to_pandas()
    zs["dt"] = zs["trade_date"].astype(str).str[:10]
    zs["c6"] = zs["code6"].astype(str).str.zfill(6)
    zs["sol"] = ((zs["eod_indep_cnt"].fillna(0) >= 1) & (zs["eod_repeat_ratio"].fillna(1.0) <= 0.5)).astype(np.int32)
    stores["zs_by_c6"] = {c6: (g["dt"].to_numpy(), g["sol"].to_numpy()) for c6, g in zs.sort_values(["c6", "dt"]).groupby("c6", sort=False)}
    stores["collision_set"] = f20._load_zsxq_collision_set()
    stores["overseas_set"] = f20._load_overseas_chain_set()

    # W1_IND_PQ KPL_THEME (for kpl_zsxq_fixed mode)
    w1 = pd.read_parquet(W1_IND_PQ, columns=["dt", "layer", "industry", "ind_msg_cnt", "ind_money_confirm_5d", "spiral_break_flag"])
    w1 = w1[w1["layer"] == "KPL_THEME"].sort_values(["industry", "dt"]).reset_index(drop=True)
    w1["kpl_msg_20d_sum"] = w1.groupby("industry", sort=False)["ind_msg_cnt"].rolling(20, min_periods=1).sum().reset_index(level=0, drop=True)
    w1_by_dt: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in w1.itertuples(index=False):
        v = float(r.ind_money_confirm_5d) if pd.notna(r.ind_money_confirm_5d) else 0.0
        w1_by_dt[str(r.dt)[:10]][str(r.industry)] = {
            "zsxq_mon_5d": v, "kpl_ind_money_confirm_5d": v,
            "kpl_spiral_break_flag": bool(r.spiral_break_flag) if pd.notna(r.spiral_break_flag) else False,
            "kpl_msg_20d_sum": float(r.kpl_msg_20d_sum or 0.0),
        }
    stores["w1_kpl_by_dt"] = w1_by_dt

    # Precompute daily market-wide L2 seesaw-lead (Top50 amt Q70, HS300 ret, SW2 4d leaders)
    sf = stores["sf"]
    ns = sf[~sf["is_st"].eq(True)]
    tot_amt = ns.groupby("date")["amt_yi"].sum()
    top50_amt = ns.sort_values(["date", "amt_yi"], ascending=[True, False]).groupby("date").head(50).groupby("date")["amt_yi"].sum()
    t50_sh = (top50_amt / tot_amt.replace(0.0, np.nan)).reindex(stores["all_dts"])
    q70 = t50_sh.rolling(120, min_periods=30).quantile(0.70)
    big_vol_map = {d: bool(pd.notna(t50_sh.loc[d]) and pd.notna(q70.loc[d]) and t50_sh.loc[d] >= q70.loc[d]) for d in stores["all_dts"]}

    idx_obj = json.loads(f20.IDX_CACHE.read_text(encoding="utf-8"))
    c3_map = {str(k)[:10]: float(v) for k, v in (idx_obj.get("sh000300") or {}).items() if v is not None}
    sz_pts = sorted((str(k)[:10], float(v)) for k, v in (idx_obj.get("sz399107") or {}).items() if v is not None)
    sz_r3_map = {sz_pts[i][0]: (sz_pts[i][1] / sz_pts[i - 3][1] - 1.0 if sz_pts[i - 3][1] > 0 else 0.0) for i in range(3, len(sz_pts))}

    c1k_raw = json.loads(CSI1000_JSON.read_text(encoding="utf-8"))
    c1k_pts = sorted((str(k)[:10], float(v)) for k, v in c1k_raw.items())
    c1k_below_map = {c1k_pts[i][0]: (c1k_pts[i][1] < sum(x[1] for x in c1k_pts[i - 19 : i + 1]) / 20.0) for i in range(19, len(c1k_pts))}

    tm = pq.read_table(f20.THEME_MASTER_PQ, columns=["code6", "sw2"]).to_pandas()
    sw2_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw2"].astype(str)))

    # US ETFs series
    us_series = {}
    for rel, pfx in (("sectors/SMH.parquet", "smh"), ("benchmarks/QQQ.parquet", "qqq")):
        u = pd.read_parquet(f20.US_DB / rel).sort_index()
        col = "adj_close" if "adj_close" in u.columns else "close"
        s = pd.to_numeric(u[col], errors="coerce").dropna()
        us_series[pfx] = (pd.to_datetime(s.index).strftime("%Y-%m-%d").to_numpy(), s.to_numpy(float))

    # C2 tables: holder_num & broker reports
    hn = pd.read_parquet(HN_PQ, columns=["code6", "pit_avail_date", "end_date", "holder_num_chg_pct"])
    hn["c6"] = hn["code6"].astype(str).str[-6:].str.zfill(6)
    hn["av"] = hn["pit_avail_date"].astype(str).str[:10]
    hn["ed"] = hn["end_date"].astype(str).str[:10]
    hn_by_c6 = {c6: g.sort_values(["ed", "av"]) for c6, g in hn.groupby("c6", sort=False)}

    br = pd.read_parquet(BROK_PQ, columns=["publish_date", "code", "org_name"])
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str[-6:].str.zfill(6)
    br["pd"] = br["publish_date"].astype(str).str[:10]
    br_by_c6 = {c6: (g["pd"].to_numpy(), g["org_name"].astype(str).to_numpy()) for c6, g in br.groupby("c6", sort=False)}

    zov._load_engine()  # warm singleton
    stores.update({
        "big_vol_map": big_vol_map, "c3_map": c3_map, "sz_r3_map": sz_r3_map,
        "c1k_below_map": c1k_below_map, "sw2_map": sw2_map, "us_series": us_series,
        "hn_by_c6": hn_by_c6, "br_by_c6": br_by_c6,
    })
    return stores


def precompute_daily_seesaw(stores: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Precompute strictly T-1 quad1 & sw2_leaders for every date in 2025-01-01..2026-12-03."""
    sf = stores["sf"]
    all_dts = stores["all_dts"]
    d2i = {d: i for i, d in enumerate(all_dts)}
    sw2_map = stores["sw2_map"]
    sf_s = sf.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    sf_s["di"] = sf_s["date"].map(d2i)
    g = sf_s.groupby("code6", sort=False)
    sf_s["di_diff3"] = sf_s["di"] - g["di"].shift(3)
    sf_s["amt4"] = g["amt_yi"].rolling(4).mean().reset_index(level=0, drop=True)
    sf_s["log1p"] = np.log1p(sf_s["ret"].clip(lower=-0.99))
    sf_s["ret4"] = np.expm1(g["log1p"].rolling(4).sum().reset_index(level=0, drop=True))
    sf_s["min_r"] = g["ret"].rolling(4).min().reset_index(level=0, drop=True)
    sf_s["max_stk"] = g["streak"].rolling(4).max().reset_index(level=0, drop=True)
    sf_s["yang_co"] = (sf_s["close"] > sf_s["open"]).astype(np.int8).groupby(sf_s["code6"]).rolling(4).sum().reset_index(level=0, drop=True)

    v = sf_s[(sf_s["di_diff3"] == 3) & (sf_s["date"] >= "2025-01-01")].copy()
    med4 = v.groupby("date")["ret4"].median().rename("med4")
    v = v.join(med4, on="date")
    v["ex4"] = v["ret4"] - v["med4"]
    v["is_lead"] = (
        (~v["is_st"].eq(True)) & (v["float_mv_yi"] >= 60.0) & (v["amt4"] >= 4.0)
        & (v["ret4"] >= 0.06) & (v["ex4"] >= 0.06) & (v["min_r"] > -0.055)
        & (v["max_stk"] <= 2) & (v["yang_co"] >= 3)
    )
    v["sw2"] = v["code6"].map(sw2_map)
    sw_grp = v.dropna(subset=["sw2"]).groupby(["date", "sw2"])["is_lead"].sum().astype(int)
    sw_by_dt: dict[str, dict[str, int]] = defaultdict(dict)
    for (dt_s, sw), cnt in sw_grp.items():
        sw_by_dt[str(dt_s)][str(sw)] = int(cnt)

    c3_map = stores["c3_map"]
    c3_dts = sorted(c3_map.keys())
    c3_ret_map = {}
    for i in range(1, len(c3_dts)):
        if c3_dts[i - 1] < c3_dts[i] and c3_map[c3_dts[i - 1]] > 0:
            c3_ret_map[c3_dts[i]] = c3_map[c3_dts[i]] / c3_map[c3_dts[i - 1]] - 1.0

    out: dict[str, dict[str, Any]] = {}
    for dt_s in all_dts:
        if dt_s < "2025-01-01":
            continue
        c3_r = c3_ret_map.get(dt_s, 0.0)
        bvd = stores["big_vol_map"].get(dt_s, False)
        out[dt_s] = {
            "ok": True, "quad1": bool((c3_r > 0.0) and bvd), "big_vol_dom": bvd,
            "c3_ret": round(c3_r, 5), "sw2_map": sw2_map, "sw2_leaders": sw_by_dt.get(dt_s, {}),
        }
    stores["seesaw_by_dt"] = out
    return out


def _get_us_state_fast(stores: dict[str, Any], buy_date: str) -> dict[str, float]:
    out = {"smh_vs_ma20": 0.0, "smh_dd20": 0.0, "qqq_vs_ma20": 0.0}
    for pfx in ("smh", "qqq"):
        dts, vals = stores["us_series"][pfx]
        hi = bisect.bisect_left(dts, buy_date)
        sub = vals[max(0, hi - 25) : hi]
        if len(sub) >= 10:
            last_px = float(sub[-1])
            ma20 = float(np.mean(sub[-20:]))
            hi20 = float(np.max(sub[-20:]))
            out[f"{pfx}_vs_ma20"] = last_px / ma20 - 1.0 if ma20 > 0 else 0.0
            if pfx == "smh":
                out["smh_dd20"] = last_px / hi20 - 1.0 if hi20 > 0 else 0.0
    return out


def _get_kpl_for_day(stores: dict[str, Any], sig_date: str, fix_kpl_parse: bool) -> tuple[dict[str, str], dict[str, dict[str, Any]], dict[str, int]]:
    cut_dt = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=210)).isoformat()
    by_dt_plate: dict[str, dict[str, int]] = defaultdict(dict)
    by_dt_stk: dict[str, str] = {}
    plate_180_dates: dict[str, int] = defaultdict(int)
    for dt_s, plates in stores["kpl_raw"].items():
        if dt_s < cut_dt or dt_s > sig_date:
            continue
        for pn, stks in plates:
            by_dt_plate[dt_s][pn] = max(by_dt_plate[dt_s].get(pn, 0), len(stks))
            plate_180_dates[pn] += 1
            if dt_s == sig_date:
                for s in stks:
                    raw = (s[0] if isinstance(s, (list, tuple)) else s) if fix_kpl_parse else s
                    c6 = str(raw).strip().split(".")[0].zfill(6)
                    if c6 not in by_dt_stk:
                        by_dt_stk[c6] = pn
    cal = sorted(by_dt_plate.keys())
    last5 = cal[-5:] if len(cal) >= 5 else cal
    all_plates = set().union(*(by_dt_plate[d].keys() for d in cal)) if cal else set()
    plate_stats = {
        pn: {"kpl_active_5d": float(sum(1 for d in last5 if by_dt_plate[d].get(pn, 0) > 0)),
             "kpl_zt_t1": float(by_dt_plate.get(sig_date, {}).get(pn, 0))}
        for pn in all_plates
    }
    return by_dt_stk, plate_stats, plate_180_dates


def _get_c2_att_fast(stores: dict[str, Any], sig_date: str, l2_c6: set[str]) -> dict[str, dict[str, float]]:
    out = {c: {"fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0} for c in l2_c6}
    lo90 = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=90)).isoformat()
    for c6 in l2_c6:
        fh = stores["fh_by_c6"].get(c6)
        if fh is not None:
            sub = fh[fh["avail"] <= sig_date]
            if not sub.empty:
                lat = sub.iloc[-1]
                is_full = lat["rpt"][5:7] in ("06", "12")
                prev = sub[(sub["rpt"].str[5:7].isin(["06", "12"]) == is_full) & (sub["rpt"] < lat["rpt"])]
                if not prev.empty and pd.notna(lat["fund_cnt"]) and pd.notna(prev.iloc[-1]["fund_cnt"]):
                    out[c6]["fund_same_chg"] = float(lat["fund_cnt"]) - float(prev.iloc[-1]["fund_cnt"])
        hn = stores["hn_by_c6"].get(c6)
        if hn is not None:
            sub = hn[hn["av"] <= sig_date]
            if not sub.empty and pd.notna(sub.iloc[-1]["holder_num_chg_pct"]):
                out[c6]["hn_chg_pct"] = float(sub.iloc[-1]["holder_num_chg_pct"])
        br = stores["br_by_c6"].get(c6)
        if br is not None:
            pds, orgs = br
            m = (pds >= lo90) & (pds <= sig_date)
            if m.any():
                out[c6]["brok_orgs90"] = float(len(set(orgs[m])))
    return out


def _get_b1_b2_fast(stores: dict[str, Any], sig_date: str, target_c6: set[str]) -> tuple[dict[str, int], dict[str, float]]:
    b1_map: dict[str, int] = {}
    full_fc_map: dict[str, float] = {}
    cut_b1 = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=420)).isoformat()
    for c6 in target_c6:
        g = stores["sf_20_by_c6"].get(c6)
        if g is not None:
            dts_a = g["date"].to_numpy()
            i0 = int(np.searchsorted(dts_a, cut_b1, side="left"))
            i1 = int(np.searchsorted(dts_a, sig_date, side="right"))
            if i1 - i0 >= 2 and str(dts_a[i1 - 1]) == sig_date:
                ac = pd.to_numeric(g["adj_close"].iloc[i0:i1], errors="coerce").to_numpy(np.float64)
                ret = pd.to_numeric(g["ret"].iloc[i0:i1], errors="coerce").fillna(0.0).to_numpy(np.float64)
                r20_v = pd.to_numeric(g["ret_20d"].iloc[i0:i1], errors="coerce").fillna(0.0).to_numpy(np.float64)
                m = len(ac)
                pac = np.empty(m, dtype=np.float64)
                pac[0] = ac[0] / (1.0 + ret[0]) if (1.0 + ret[0]) > 0 else ac[0]
                pac[1:] = ac[:-1]
                is_zt = g["is_zt"].iloc[i0:i1].fillna(False).to_numpy(bool)
                stk = pd.to_numeric(g["streak"].iloc[i0:i1], errors="coerce").fillna(0).to_numpy(np.int32)
                sp_thr = 0.15 if str(c6).startswith(("30", "688", "689")) else 0.095
                r20_prior = np.zeros(m, dtype=np.float64); r20_prior[1:] = r20_v[:-1]
                iso_sp = (is_zt | (ret >= sp_thr)) & (r20_prior < 0.25) & (stk <= 2)
                pos = m - 1; lo = max(1, pos - 250); c250 = 0; last_s = -999
                for s in np.flatnonzero(iso_sp[lo:pos]) + lo:
                    if s - last_s < 8: continue
                    hi_u = min(pos + 1, s + 11)
                    if hi_u <= s + 1: continue
                    p0, p1 = float(pac[s]), float(ac[s])
                    if p1 <= p0: continue
                    sub_ac = ac[s + 1 : hi_u]
                    if np.any((sub_ac > 0) & (sub_ac <= p0 + 0.30 * (p1 - p0))):
                        c250 += 1; last_s = int(s)
                b1_map[c6] = int(c250)
        fh = stores["fh_full_by_c6"].get(c6)
        if fh is not None:
            sub = fh[fh["avail"] < sig_date]
            if not sub.empty:
                full_fc_map[c6] = float(np.nan_to_num(sub["fund_cnt"].iloc[-1], nan=0.0))
    return b1_map, full_fc_map


def build_ctx_for_day(stores: dict[str, Any], sig_date: str, buy_date: str, mode: str = "on_disk") -> dict[str, Any]:
    """Build exact ctx dict for f20.score_l4_v11/l2_inst/l1_lowopen ('on_disk'|'kpl_fixed'|'kpl_zsxq_fixed')."""
    df_sig = stores["sf_by_dt"][sig_date]
    df_buy = stores["sf_by_dt"][buy_date]
    is_20_sig = df_sig["code6"].str.startswith(("300", "301", "688", "689"))
    non_st_sig = ~df_sig["is_st"].eq(True)
    prev_mkt20_zt = int((is_20_sig & non_st_sig & df_sig["is_zt"].eq(True)).sum())
    prev_mkt10_zt = int(((~is_20_sig) & non_st_sig & df_sig["is_zt"].eq(True)).sum())
    prev_mkt_amt_yi = max(100.0, float(df_sig["amt_yi"].fillna(0.0).sum()))

    fix_kpl = mode in ("kpl_fixed", "kpl_zsxq_fixed")
    stk_plate, plate_stats, plate_180_cnt = _get_kpl_for_day(stores, sig_date, fix_kpl)
    df_20 = df_sig[is_20_sig & non_st_sig].copy()
    df_20["c6"] = df_20["code6"]
    df_20["mcap_pct_20cm"] = df_20["real_free_mcap_yi"].rank(pct=True).fillna(0.5)
    df_20["kpl_plate"] = df_20["c6"].map(stk_plate).fillna("")
    cand_df = df_20[df_20["is_zt"].eq(True) | (df_20["kpl_plate"] != "")].copy().reset_index(drop=True)

    # Trailing 280d metrics only for 20cm stocks in cand_df (for exact parity on every candidate)
    cut_280 = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=280)).isoformat()
    ret3_map, amt20_map, wave250_map = {}, {}, {}
    for c6 in cand_df["c6"].tolist():
        g = stores["sf_20_by_c6"].get(c6)
        if g is None: continue
        dts_a = g["date"].to_numpy()
        i0 = int(np.searchsorted(dts_a, cut_280, side="left"))
        i1 = int(np.searchsorted(dts_a, sig_date, side="right"))
        if i1 <= i0: continue
        cs = g["close"].iloc[i0:i1].to_numpy(float)
        if len(cs) >= 4 and cs[-4] > 0: ret3_map[c6] = float(cs[-1] / cs[-4] - 1.0)
        amt20_map[c6] = float(g["amt_yi"].iloc[max(i0, i1 - 20) : i1].mean())
        lo_c, hi_c = float(np.min(cs)), float(np.max(cs))
        wave250_map[c6] = float(hi_c / lo_c - 1.0) if lo_c > 0 else 0.0

    q_map: dict[str, dict[str, Any]] = {}
    for r in df_buy.itertuples(index=False):
        c6 = str(r.code6); pc = float(r.pre_close or 0.0); op = float(r.open or 0.0)
        is_20 = c6.startswith(("300", "301", "688", "689"))
        zt = round(math.floor(pc * (1.20 if is_20 else 1.10) * 100.0 + 0.5 + 1e-9) / 100.0, 2) if pc > 0 else 0.0
        opct = float(r.open_ret) if pd.notna(r.open_ret) else ((op / pc - 1.0) if pc > 0 else 0.0)
        q_map[c6] = {"pre": pc, "open": op, "raw_open": op, "opct": opct, "is_yizi": bool(zt > 0 and op >= zt - 0.005), "q_dt": "MOCK_LIVE"}

    df_10 = df_sig[(~is_20_sig) & non_st_sig].copy()
    df_10["c6"] = df_10["code6"]
    df_10["kpl_plate"] = df_10["c6"].map(stk_plate).fillna("")
    cb_10_by_plate: dict[str, dict[str, Any]] = {}
    for pn, grp in df_10[df_10["kpl_plate"] != ""].groupby("kpl_plate", sort=False):
        zt_g = grp[grp["is_zt"].eq(True)]
        peers = grp["c6"].tolist()
        ld_c6 = str(zt_g.sort_values("streak", ascending=False)["c6"].iloc[0]) if not zt_g.empty else ""
        ld_q = q_map.get(ld_c6) or {}
        yz09 = sum(1 for pc in peers if (q_map.get(pc) or {}).get("is_yizi") or float((q_map.get(pc) or {}).get("opct") or 0.0) >= 0.095)
        str09 = sum(1 for pc in peers if (q_map.get(pc) or {}).get("is_yizi") or float((q_map.get(pc) or {}).get("opct") or 0.0) >= 0.02)
        cb_10_by_plate[str(pn)] = {
            "t1_10cm_2plus_cnt": float((zt_g["streak"].fillna(0) >= 2).sum()),
            "t1_10cm_seal_mean": float(zt_g["seal_ratio"].fillna(0.0).mean()) if not zt_g.empty else 0.0,
            "d10_max_streak": float(zt_g["streak"].fillna(0).max()) if not zt_g.empty else 0.0,
            "d10_top_ret5d": float(grp.sort_values("ret_5d", ascending=False)["ret_5d"].iloc[0]) if not grp.empty else 0.0,
            "peers": peers, "d10_leader_c6": ld_c6,
            "t0_0925_10cm_yizi_cnt": float(yz09), "plate_0925_strong_cnt_ex": float(str09),
            "d10_open_ret": float(ld_q.get("opct") or 0.0), "d10_yizi_open": 1.0 if ld_q.get("is_yizi") else 0.0,
        }

    mkt20_yz0925 = sum(1 for c6_z in df_20[df_20["is_zt"].eq(True)]["c6"].tolist()
                       if (q_map.get(c6_z) or {}).get("is_yizi") or float((q_map.get(c6_z) or {}).get("opct") or 0.0) >= 0.195)
    target_set = set(cand_df["c6"].tolist())
    l4_target_set = {str(r.c6) for r in cand_df.itertuples(index=False) if bool(r.is_zt) and int(r.streak or 0) == 1 and not bool(r.is_yizi)}
    yr4 = f"{int(buy_date[:4]) - 4}{buy_date[4:]}"
    q_ge2_map, pm_ge1_map = {}, {}
    for c6 in target_set:
        fh = stores["fh_by_c6"].get(c6)
        if fh is not None:
            sub = fh[(fh["avail"] < buy_date) & (fh["rpt"] >= yr4)]
            if not sub.empty: q_ge2_map[c6] = int((sub.drop_duplicates("rpt", keep="last")["fund_cnt"].fillna(0) >= 2).sum())
        t50 = stores["t50_by_c6"].get(c6)
        if t50 is not None:
            sub = t50[(t50["avail"] < buy_date) & (t50["rpt"] >= yr4)]
            if not sub.empty: pm_ge1_map[c6] = int((sub.drop_duplicates("rpt", keep="last")["n_top_pm_hold"].fillna(0) >= 1).sum())

    cut60 = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=95)).isoformat()
    stk_sol60 = {}
    for c6 in target_set:
        if c6 in stores["collision_set"]: stk_sol60[c6] = 0.0; continue
        zr = stores["zs_by_c6"].get(c6)
        if zr is not None:
            dts_z, sols_z = zr
            i0 = int(np.searchsorted(dts_z, cut60, side="left"))
            i1 = int(np.searchsorted(dts_z, sig_date, side="right"))
            if i1 > i0: stk_sol60[c6] = float(np.sum(sols_z[i0:i1]))
    thm_map = stores["w1_kpl_by_dt"].get(sig_date, {}) if mode == "kpl_zsxq_fixed" else {}

    l4_b1_map, l4_full_fc_map = _get_b1_b2_fast(stores, sig_date, l4_target_set)
    plate_zt_cnt: dict[str, int] = defaultdict(int); plate_20_amts: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for r in cand_df.itertuples(index=False):
        if r.kpl_plate:
            if bool(r.is_zt): plate_zt_cnt[str(r.kpl_plate)] += 1
            plate_20_amts[str(r.kpl_plate)].append((float(r.amt_yi or 0.0), str(r.c6)))
    plate_rk_map = {(pn, c6_i): rk_i for pn, items in plate_20_amts.items() for rk_i, (_, c6_i) in enumerate(sorted(items, key=lambda x: (-x[0], x[1])), 1)}
    l2_c6 = {str(r.c6) for r in cand_df.itertuples(index=False) if bool(r.is_zt) and float(r.lhb_inst_net_yi or 0.0) >= float(f20.PARAMS_L2_INST["min_inst_net_yi"])}
    return {
        "ok": True, "sig_date": sig_date, "buy_date": buy_date, "premarket": False,
        "is_monday": datetime.date.fromisoformat(buy_date).weekday() == 0,
        "prev_mkt20_zt": prev_mkt20_zt, "prev_mkt10_zt": prev_mkt10_zt, "halt_ge16": prev_mkt20_zt >= 16,
        "mkt20_yz0925": mkt20_yz0925, "prev_mkt_amt_yi": prev_mkt_amt_yi, "idx_r3_sz399107": stores["sz_r3_map"].get(sig_date, 0.0),
        "cand_df": cand_df, "q_map": q_map, "ret3_map": ret3_map, "amt20_map": amt20_map, "wave250_map": wave250_map,
        "plate_stats": plate_stats, "plate_180_cnt": plate_180_cnt, "cb_10_by_plate": cb_10_by_plate,
        "q_ge2_map": q_ge2_map, "pm_ge1_map": pm_ge1_map, "stk_sol60": stk_sol60, "thm_map": thm_map,
        "us_state": _get_us_state_fast(stores, buy_date), "plate_zt_cnt": plate_zt_cnt, "plate_rk_map": plate_rk_map,
        "l4_b1_map": l4_b1_map, "l4_full_fc_map": l4_full_fc_map, "overseas_chain_set": stores["overseas_set"],
        "csi1000_state": {"below_ma20": stores["c1k_below_map"].get(sig_date, False)},
        "csi1000_lt_ma20": stores["c1k_below_map"].get(sig_date, False),
        "zsxq_overlay_map": zov.evaluate_zsxq_pit_overlay(sig_date, [str(c) for c in cand_df["c6"].unique().tolist()]),
        "l2_seesaw_lead": stores["seesaw_by_dt"].get(sig_date, {"ok": False}), "l2_att_map": _get_c2_att_fast(stores, sig_date, l2_c6),
    }

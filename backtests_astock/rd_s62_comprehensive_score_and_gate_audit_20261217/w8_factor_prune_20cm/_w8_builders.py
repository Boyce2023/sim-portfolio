#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_builders.py — Exact 5Y 20cm atomic feature builders & exit simulator for W8."""
from __future__ import annotations

import datetime
import json
import math
import re
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

import numpy as np
import pandas as pd

from _w8_common import SCRIPTS, SD_L1, SD_L2, SD_L4, SIM, THR_L1, THR_L2, THR_L4, pwl

for _p in (
    SCRIPTS,
    SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204",
    SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204",
    SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fast_20cm_ranglu_today as f20  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import zsxq_pit_theme_overlay as zov  # noqa: E402


def build_kpl_index(stores: dict[str, Any]) -> dict[str, Any]:
    kpl_raw = stores["kpl_raw"]
    cal = sorted(kpl_raw.keys())
    by_dt_stk: dict[str, dict[str, str]] = {}
    by_dt_plate: dict[str, dict[str, int]] = {}
    for dt_s in cal:
        sp: dict[str, str] = {}
        pc: dict[str, int] = {}
        for pn, stks in kpl_raw[dt_s]:
            pc[pn] = max(pc.get(pn, 0), len(stks))
            for s in stks:
                raw_c = s[0] if isinstance(s, (list, tuple)) and s else s
                c6 = str(raw_c or "").strip().split(".")[0].zfill(6)
                if len(c6) == 6 and c6.isdigit() and c6 not in sp:
                    sp[c6] = pn
        by_dt_stk[dt_s] = sp
        by_dt_plate[dt_s] = pc
    return {"cal": cal, "d2i": {d: i for i, d in enumerate(cal)}, "by_dt_stk": by_dt_stk, "by_dt_plate": by_dt_plate}


def get_kpl_for_day(kidx: dict[str, Any], sig_date: str) -> tuple[dict[str, str], dict[str, dict[str, float]], dict[str, int]]:
    cal, d2i = kidx["cal"], kidx["d2i"]
    if sig_date in d2i:
        hi = d2i[sig_date]
    else:
        import bisect
        hi = bisect.bisect_right(cal, sig_date) - 1
    if hi < 0:
        return {}, {}, {}
    cut_dt = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=210)).isoformat()
    lo = hi
    while lo > 0 and cal[lo - 1] >= cut_dt:
        lo -= 1
    win = cal[lo : hi + 1]
    last5 = win[-5:]
    plate_180: dict[str, int] = defaultdict(int)
    for d in win:
        for pn in kidx["by_dt_plate"][d]:
            plate_180[pn] += 1
    plate_stats: dict[str, dict[str, float]] = {}
    for pn in plate_180:
        act5 = sum(1 for d in last5 if kidx["by_dt_plate"][d].get(pn, 0) > 0)
        plate_stats[pn] = {"kpl_active_5d": float(act5), "kpl_zt_t1": float(kidx["by_dt_plate"].get(sig_date, {}).get(pn, 0))}
    return kidx["by_dt_stk"].get(sig_date, {}), plate_stats, dict(plate_180)


def get_sw2_for_day(stores: dict[str, Any], df_sig: pd.DataFrame, sig_date: str, need_c6: set[str] | None = None) -> dict[str, int]:
    by_c6, fb = stores["sw2_by_c6"], stores["sw2_fb"]
    sub = df_sig[(~df_sig["is_st"].eq(True)) & (df_sig["listed_days"] >= 10)]
    if need_c6 is not None:
        sub = sub[(sub["streak"].fillna(0) >= 2) | sub["code6"].isin(need_c6)]
    sw_max: dict[str, int] = defaultdict(int)
    c6_sw: dict[str, str] = {}
    for r in sub.itertuples(index=False):
        c6 = str(r.code6)
        sw = ""
        for sd, ed, nm in by_c6.get(c6, ()):
            if sd <= sig_date <= ed:
                sw = nm
        if not sw:
            sw = fb.get(c6, "")
        if sw:
            c6_sw[c6] = sw
            st = int(r.streak or 0)
            if st > sw_max[sw]:
                sw_max[sw] = st
    return {c6: sw_max[sw] for c6, sw in c6_sw.items()}


def get_b1_b2(stores: dict[str, Any], sig_date: str, target_c6: set[str]) -> tuple[dict[str, int], dict[str, float]]:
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
                r20_prior = np.zeros(m, dtype=np.float64)
                r20_prior[1:] = r20_v[:-1]
                iso_sp = (is_zt | (ret >= 0.15)) & (r20_prior < 0.25) & (stk <= 2)
                pos = m - 1
                lo = max(1, pos - 250)
                c250, last_s = 0, -999
                for s in np.flatnonzero(iso_sp[lo:pos]) + lo:
                    if s - last_s < 8:
                        continue
                    hi_u = min(pos + 1, s + 11)
                    if hi_u <= s + 1:
                        continue
                    p0, p1 = float(pac[s]), float(ac[s])
                    if p1 <= p0:
                        continue
                    sub_ac = ac[s + 1 : hi_u]
                    if np.any((sub_ac > 0) & (sub_ac <= p0 + 0.30 * (p1 - p0))):
                        c250 += 1
                        last_s = int(s)
                b1_map[c6] = int(c250)
        fh = stores["fh_full_by_c6"].get(c6)
        if fh is not None:
            sub = fh[fh["avail"] < sig_date]
            if not sub.empty:
                full_fc_map[c6] = float(np.nan_to_num(sub["fund_cnt"].iloc[-1], nan=0.0))
    return b1_map, full_fc_map


def get_c2_att(stores: dict[str, Any], sig_date: str, c6_set: set[str]) -> dict[str, dict[str, float]]:
    out = {c: {"fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0} for c in c6_set}
    lo90 = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=90)).isoformat()
    for c6 in c6_set:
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


def build_d20_exit_assets(stores: dict[str, Any], target_codes: set[str], max_dt: str = "2026-12-03") -> tuple[dict, dict, dict]:
    sf = stores["sf"]
    sf_m = sf[sf["date"] <= max_dt]
    is20 = sf_m["code6"].str.startswith(("300", "301", "688", "689"))
    ns = ~sf_m["is_st"].eq(True)
    sfc_20 = sf_m[is20 & ns]
    dt20 = np.round(sfc_20["pre_close"].fillna(0).to_numpy(float) * 0.80, 2)
    m20_dt = sfc_20[sfc_20["is_dt"].eq(True) | ((sfc_20["pre_close"] > 0) & (sfc_20["close"] <= dt20 + 1e-6))].groupby("date").size().to_dict()
    sfc_10 = sf_m[(~is20) & ns & sf_m["code6"].str.startswith(("00", "60"))]
    dt10 = np.round(sfc_10["pre_close"].fillna(0).to_numpy(float) * 0.90, 2)
    m10_dt = sfc_10[sfc_10["is_dt"].eq(True) | ((sfc_10["pre_close"] > 0) & (sfc_10["close"] <= dt10 + 1e-6))].groupby("date").size().to_dict()
    mr = {d: ((d >= "2025-02-13") and (m20_dt.get(d, 0) >= 3 or m10_dt.get(d, 0) >= 20)) for d in sf_m["date"].unique()}
    si = {(r.date, r.code6): float(r.lhb_inst_net_yi) for r in sf_m[sf_m["lhb_inst_net_yi"].notna() & (sf_m["date"] >= "2025-02-13")][["date", "code6", "lhb_inst_net_yi"]].itertuples(index=False)}

    d20: dict[str, dict[str, Any]] = {}
    for c6 in target_codes:
        g = stores["sf_20_by_c6"].get(c6)
        if g is None:
            continue
        g = g[g["date"] <= max_dt]
        if g.empty:
            continue
        dts = g["date"].tolist()
        op, hi, lo, cl = g["open"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float), g["close"].to_numpy(float)
        pc_a, qfq = g["pre_close"].to_numpy(float), g["qfq_factor"].to_numpy(float)
        adjf = np.where(qfq > 0, 1.0 / qfq, 1.0)
        ao, ac = op * adjf, cl * adjf
        dtp = np.array([float((Decimal(str(round(float(x), 4))) * Decimal("0.80")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) if x > 0 else 0.0 for x in pc_a])
        is_dt_ex = (dtp > 0) & (cl <= dtp + 1e-6)
        is_yz_dt = (dtp > 0) & (hi <= dtp + 1e-6) & (lo <= dtp + 1e-6)
        ma5 = pd.Series(ac).rolling(5, min_periods=1).mean().to_numpy(float)
        d20[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": op, "high": hi, "low": lo, "close": cl, "adjf": adjf, "ao": ao, "ac": ac, "ma5": ma5,
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool), "is_dt_exact": is_dt_ex, "is_yizi_dt": is_yz_dt,
            "dt_px": dtp, "pre_close": pc_a,
        }
    return d20, mr, si

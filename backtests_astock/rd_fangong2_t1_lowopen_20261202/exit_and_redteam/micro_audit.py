#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
micro_audit.py — Real 1m / 3s / 5m microstructure slippage & miss-rate audit
comparing T+1 low-open [-7%,-1.5%] pullbacks vs high-open >=+2% chases.
Zero yfinance (D12); SQLite opened ?mode=ro.
"""
from __future__ import annotations

import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DATA = SIM / "data"


def _round2(x: float) -> float:
    return math.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0


def _bps_dist(arr: np.ndarray, scale: float = 10000.0) -> dict[str, Any]:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)] * scale
    if len(a) == 0:
        return {"n": 0}
    return {
        "n": int(len(a)),
        "p10": round(float(np.percentile(a, 10)), 1),
        "p25": round(float(np.percentile(a, 25)), 1),
        "med": round(float(np.median(a)), 1),
        "mean": round(float(np.mean(a)), 1),
        "p75": round(float(np.percentile(a, 75)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
    }


def _sim_prebury_m1(grp: pd.DataFrame, op: float, zt: float, cap_pct: float, use_ins_b: bool, ins_b_pct: float, spread_bps: float) -> dict[str, Any]:
    pre_px = min(_round2(op * (1.0 + cap_pct / 100.0)), zt) if np.isfinite(zt) else _round2(op * (1.0 + cap_pct / 100.0))
    max_ok = min(_round2(op * (1.0 + (ins_b_pct if use_ins_b else cap_pct) / 100.0)), zt) if np.isfinite(zt) else _round2(op * (1.0 + (ins_b_pct if use_ins_b else cap_pct) / 100.0))
    b931 = grp[grp["hhmm"] == 931]
    if b931.empty:
        return {"filled": False}
    r1 = b931.iloc[0]
    o1, h1, l1, c1 = float(r1["open"]), float(r1["high"]), float(r1["low"]), float(r1["close"])
    ask_o1 = _round2(o1 * (1.0 + spread_bps / 10000.0))
    if np.isfinite(zt):
        ask_o1 = min(ask_o1, zt)
    # +2% / +0.10 exchange cage reject check
    ins_a = pre_px > _round2(max(ask_o1 * 1.02, ask_o1 + 0.10)) + 1e-9
    if ins_a and ask_o1 <= max_ok + 1e-9:
        return {"filled": True, "px": ask_o1, "slip_bps": (ask_o1 / op - 1.0) * 10000.0, "how": "insA"}
    if (not ins_a) and ask_o1 <= pre_px + 1e-9 and not (np.isfinite(zt) and o1 >= zt - 0.005):
        return {"filled": True, "px": ask_o1, "slip_bps": (ask_o1 / op - 1.0) * 10000.0, "how": "o1_fill"}
    if use_ins_b and ask_o1 <= max_ok + 1e-9 and not (np.isfinite(zt) and ask_o1 >= zt - 0.005):
        chase = min(max_ok, _round2(max(ask_o1, min(h1, 0.5 * (ask_o1 + c1)))))
        return {"filled": True, "px": chase, "slip_bps": (chase / op - 1.0) * 10000.0, "how": "insB"}
    # Later dip fill within session
    lim = max_ok if use_ins_b else pre_px
    sub = grp[grp["hhmm"] >= 931]
    for r in sub.itertuples(index=False):
        if r.low <= lim + 1e-9 and not (np.isfinite(zt) and r.low >= zt - 0.005):
            px = min(lim, float(r.open)) if (r.hhmm == 931 and float(r.open) <= lim) else lim
            return {"filled": True, "px": px, "slip_bps": (px / op - 1.0) * 10000.0, "how": f"dip_{r.hhmm}"}
    return {"filled": False}


def _sweep_cost_vs_open(row: pd.Series, side: str, tgt_yuan: float, open_px: float) -> float:
    rem, tot_sh, tot_yuan = tgt_yuan, 0.0, 0.0
    for lvl in range(1, 6):
        px = float(row[f"{side}{lvl}"])
        v_sh = float(row[f"{side}v{lvl}"]) * 100.0
        if px <= 0 or v_sh <= 0:
            continue
        take = min(rem, px * v_sh)
        tot_sh += take / px
        tot_yuan += take
        rem -= take
        if rem <= 1e-6:
            break
    if rem > 1e-6 or tot_sh <= 0 or open_px <= 0:
        return np.nan
    vwap = tot_yuan / tot_sh
    return ((vwap / open_px - 1.0) if side == "ask" else (1.0 - vwap / open_px)) * 10000.0


def _sim_prebury_3s(gtk: pd.DataFrame, op: float, zt: float, cap_pct: float, use_ins_b: bool, ins_b_pct: float) -> dict[str, Any]:
    pre_px = min(_round2(op * (1.0 + cap_pct / 100.0)), zt) if np.isfinite(zt) else _round2(op * (1.0 + cap_pct / 100.0))
    max_ok = min(_round2(op * (1.0 + (ins_b_pct if use_ins_b else cap_pct) / 100.0)), zt) if np.isfinite(zt) else _round2(op * (1.0 + (ins_b_pct if use_ins_b else cap_pct) / 100.0))
    cont = gtk[gtk["hhmmss_ms"] >= "093000"].reset_index(drop=True)
    if cont.empty:
        return {"filled": False}
    a0 = float(cont.loc[0, "ask1"])
    ins_a = (a0 > 0) and (pre_px > _round2(max(a0 * 1.02, a0 + 0.10)) + 1e-9)
    start_idx = 0
    if ins_a and len(cont) > 1:
        a1_next = float(cont.loc[1, "ask1"])
        if 0 < a1_next <= max_ok + 1e-9:
            return {"filled": True, "px": a1_next, "slip_bps": (a1_next / op - 1.0) * 10000.0, "how": "insA_requote"}
        start_idx = 1
    lim = pre_px
    ins_b = False
    for idx in range(start_idx, len(cont)):
        row = cont.iloc[idx]
        hms = str(row["hhmmss_ms"])[:6]
        a1 = float(row["ask1"])
        if use_ins_b and (not ins_b) and hms >= "093003":
            ins_b = True
            if 0 < a1 <= max_ok + 1e-9:
                return {"filled": True, "px": a1, "slip_bps": (a1 / op - 1.0) * 10000.0, "how": "insB_chase"}
            lim = max_ok
        if 0 < a1 <= lim + 1e-9:
            return {"filled": True, "px": a1, "slip_bps": (a1 / op - 1.0) * 10000.0, "how": "pre_bury" if not ins_b else "insB_pull"}
    return {"filled": False}


def run_microstructure_audit(d: dict[str, Any], pool_ab_pairs: set[tuple[str, str]]) -> dict[str, Any]:
    d2i, c2j = d["d2i"], d["c2j"]
    ao, ac, r1, zt_px, qfq = d["adj_open"], d["adj_close"], d["ret1"], d["zt_px"], d["qfq"]

    def enrich_pairs(pairs_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for r in pairs_df.itertuples(index=False):
            if r.dt not in d2i or r.c6 not in c2j:
                continue
            i1, j = d2i[r.dt], c2j[r.c6]
            if i1 < 1 or not (np.isfinite(ao[i1, j]) and ao[i1, j] > 0 and np.isfinite(ac[i1 - 1, j]) and ac[i1 - 1, j] > 0):
                continue
            gap = float(ao[i1, j] / ac[i1 - 1, j] - 1.0)
            rp = float(r1[i1 - 1, j]) if np.isfinite(r1[i1 - 1, j]) else np.nan
            zt_r = float(zt_px[i1, j]) if np.isfinite(zt_px[i1, j]) else np.nan
            rows.append({"c6": r.c6, "dt": r.dt, "gap": gap, "r_prev": rp, "zt_raw": zt_r, "amt_prev": float(d["amt"][i1 - 1, j])})
        return pd.DataFrame(rows)

    # 1) Empirical 3s ticks (3d archive + 1y open15m)
    tk1 = pd.read_parquet(DATA / "qmt_daily_3s_ticks_archive.parquet")
    tk2 = pd.read_parquet(DATA / "qmt_1y_open15m_ticks_202611.parquet")
    common_cols = ["c6", "dt", "hhmmss_ms", "last", "open", "ask1", "bid1", "askv1", "bidv1"]
    tk_all = pd.concat([tk1[common_cols], tk2[common_cols]], ignore_index=True)
    tk_meta = enrich_pairs(tk_all[["c6", "dt"]].drop_duplicates())
    tk_meta["cohort"] = np.where(
        (tk_meta["gap"] >= -0.07) & (tk_meta["gap"] <= -0.015), "LowOpen_-7_-1.5",
        np.where(tk_meta["gap"] >= 0.02, "HighOpen_>=+2", "MidOpen")
    )
    tk_3d_full = tk1.merge(tk_meta[tk_meta["cohort"].isin(["LowOpen_-7_-1.5", "HighOpen_>=+2"])], on=["c6", "dt"])

    ob_out: dict[str, Any] = {}
    spreads_low, spreads_hi = [], []
    # First continuous tick 09:30:00..02
    t0_rows = tk_all[tk_all["hhmmss_ms"] >= "093000"].sort_values(["c6", "dt", "hhmmss_ms"]).groupby(["c6", "dt"], as_index=False).first()
    t0_m = t0_rows.merge(tk_meta, on=["c6", "dt"])
    for coh in ("LowOpen_-7_-1.5", "HighOpen_>=+2"):
        sub = t0_m[(t0_m["cohort"] == coh) & (t0_m["ask1"] > 0) & (t0_m["bid1"] > 0) & (t0_m["open"] > 0)]
        ask_vs_op = (sub["ask1"] / sub["open"] - 1.0).to_numpy()
        sp_rel = ((sub["ask1"] - sub["bid1"]) / ((sub["ask1"] + sub["bid1"]) / 2.0)).to_numpy()
        ask1_wan = (sub["ask1"] * sub["askv1"] * 100.0 / 1e4).to_numpy()
        # Pre-bury simulation on full 3s tick sequence
        grouped = {k: g.sort_values("hhmmss_ms") for k, g in tk_all.groupby(["c6", "dt"], sort=False)}
        pb_15, pb_15_b35 = [], []
        for r in sub.itertuples(index=False):
            gtk = grouped[(r.c6, r.dt)]
            s1 = _sim_prebury_3s(gtk, float(r.open), float(r.zt_raw), 1.5, False, 1.5)
            s2 = _sim_prebury_3s(gtk, float(r.open), float(r.zt_raw), 1.5, True, 3.5)
            pb_15.append(s1)
            pb_15_b35.append(s2)
        f1 = [x["slip_bps"] for x in pb_15 if x["filled"]]
        f2 = [x["slip_bps"] for x in pb_15_b35 if x["filled"]]
        # 5-level book sweeps (available in qmt_daily_3s)
        t0_3d = tk_3d_full[(tk_3d_full["cohort"] == coh) & (tk_3d_full["hhmmss_ms"] >= "093000") & (tk_3d_full["ask1"] > 0) & (tk_3d_full["bid1"] > 0)]
        t0_3d = t0_3d.sort_values(["c6", "dt", "hhmmss_ms"]).groupby(["c6", "dt"], as_index=False).first()
        sw_res = {}
        for sz in (100_000, 300_000, 500_000, 1_000_000, 3_000_000):
            sb = t0_3d.apply(lambda r: _sweep_cost_vs_open(r, "ask", sz, float(r["open"])), axis=1).to_numpy()
            sw_res[f"buy_{sz//10000}w_bps"] = {**_bps_dist(sb, 1.0), "fill_5lvl_pct": round(float(np.isfinite(sb).mean() * 100.0), 1)}
        # Sell-side 09:30 vs 14:55 bid sweep (30w), requiring ask1>0 & bid1>0 so mid is valid
        t55_3d = tk_3d_full[(tk_3d_full["cohort"] == coh) & (tk_3d_full["hhmmss_ms"] >= "145455") & (tk_3d_full["hhmmss_ms"] <= "145505") & (tk_3d_full["ask1"] > 0) & (tk_3d_full["bid1"] > 0)]
        t55_3d = t55_3d.sort_values(["c6", "dt", "hhmmss_ms"]).groupby(["c6", "dt"], as_index=False).first()
        sell_0930 = t0_3d.apply(lambda r: _sweep_cost_vs_open(r, "bid", 300_000, (float(r["ask1"]) + float(r["bid1"])) / 2.0), axis=1).to_numpy()
        sell_1455 = t55_3d.apply(lambda r: _sweep_cost_vs_open(r, "bid", 300_000, (float(r["ask1"]) + float(r["bid1"])) / 2.0), axis=1).to_numpy() if not t55_3d.empty else np.array([])
        ob_out[coh] = {
            "n_ticks": int(len(sub)),
            "ask1_vs_open_bps": _bps_dist(ask_vs_op),
            "spread_bps": _bps_dist(sp_rel),
            "ask1_depth_wan": _bps_dist(ask1_wan, 1.0),
            "prebury_15_noInsB": {"fill_pct": round(len(f1) / len(sub) * 100.0, 1), "miss_pct": round((1 - len(f1) / len(sub)) * 100.0, 1), "slip_bps": _bps_dist(np.array(f1), 1.0)},
            "prebury_15_insB35": {"fill_pct": round(len(f2) / len(sub) * 100.0, 1), "miss_pct": round((1 - len(f2) / len(sub)) * 100.0, 1), "slip_bps": _bps_dist(np.array(f2), 1.0)},
            "sweeps_5lvl_vs_open": sw_res,
            "sell_30w_0930_vs_mid_bps": _bps_dist(sell_0930, 1.0),
            "sell_30w_1455_vs_mid_bps": _bps_dist(sell_1455, 1.0),
        }

    # 2) QMT 1-Year 1m Bars (2025-12-04 .. 2026-11-20)
    m1 = pd.read_parquet(DATA / "qmt_1y_1m_bars_202512_202611.parquet")
    m1_meta = enrich_pairs(m1[["c6", "dt"]].drop_duplicates())
    m1_piv = m1[m1["hhmm"].isin([930, 931])].pivot(index=["c6", "dt"], columns="hhmm", values=["open", "high", "low", "close"])
    m1_piv.columns = [f"{a}{b}" for a, b in m1_piv.columns]
    m1_j = m1_meta.merge(m1_piv.reset_index(), on=["c6", "dt"])
    m1_grp = {k: g.sort_values("hhmm") for k, g in m1.groupby(["c6", "dt"], sort=False)}
    emp_sp_low = ob_out.get("LowOpen_-7_-1.5", {}).get("spread_bps", {}).get("mean", 25.0) / 2.0
    emp_sp_hi = ob_out.get("HighOpen_>=+2", {}).get("spread_bps", {}).get("mean", 35.0) / 2.0

    m1_out: dict[str, Any] = {}
    for lbl, mask, sp_half in [
        ("LowOpen_Pullback", (m1_j["gap"].between(-0.07, -0.015)) & (m1_j["r_prev"].between(-0.09, -0.01)), emp_sp_low),
        ("LowOpen_All", m1_j["gap"].between(-0.07, -0.015), emp_sp_low),
        ("MidOpen_-1.5_+2", (m1_j["gap"] > -0.015) & (m1_j["gap"] < 0.02), emp_sp_low),
        ("HighOpen_Chase_>=+2", m1_j["gap"] >= 0.02, emp_sp_hi),
    ]:
        sub = m1_j[mask]
        if sub.empty:
            m1_out[lbl] = {"n": 0}
            continue
        o1_slip = (sub["open931"] / sub["open930"] - 1.0).to_numpy()
        c1_slip = (sub["close931"] / sub["open930"] - 1.0).to_numpy()
        pb_cfgs = {}
        for cname, cap_p, ub, ib_p, sp in [
            ("pre05_0sp", 0.5, False, 0.5, 0.0),
            ("pre15_0sp", 1.5, False, 1.5, 0.0),
            ("pre15_halfsp", 1.5, False, 1.5, sp_half),
            ("pre15_insB35_halfsp", 1.5, True, 3.5, sp_half),
        ]:
            fills = [_sim_prebury_m1(m1_grp[(r.c6, r.dt)], float(r.open930), float(r.zt_raw), cap_p, ub, ib_p, sp) for r in sub.itertuples(index=False)]
            slips = [x["slip_bps"] for x in fills if x["filled"]]
            pb_cfgs[cname] = {
                "fill_pct": round(len(slips) / len(sub) * 100.0, 1),
                "miss_pct": round((1 - len(slips) / len(sub)) * 100.0, 1),
                "slip_bps": _bps_dist(np.array(slips), 1.0),
            }
        m1_out[lbl] = {
            "n": int(len(sub)),
            "o931_vs_o930_bps": _bps_dist(o1_slip),
            "c931_vs_o930_bps": _bps_dist(c1_slip),
            "prebury_sim": pb_cfgs,
        }

    # 3) 5Y 5m bars (all_strategies_5m + firstboard_5m): use 09:40 bar low (separate from 09:25 open) & 09:35 close
    m5 = pd.read_parquet(DATA / "all_strategies_5m_complete_pit.parquet", columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"])
    m5_935 = m5[m5["hhmm_int"] == 935].rename(columns={"date": "dt"}).copy()
    m5_940 = m5[m5["hhmm_int"] == 940].rename(columns={"date": "dt", "low": "low940", "close": "c940"})[["c6", "dt", "low940", "c940"]]
    m5_935 = m5_935.merge(m5_940, on=["c6", "dt"], how="left")
    m5_meta = enrich_pairs(m5_935[["c6", "dt"]].drop_duplicates())
    m5_j = m5_meta.merge(m5_935, on=["c6", "dt"])
    m5_j["is_cal_ab"] = [((r.c6, r.dt) in pool_ab_pairs) for r in m5_j.itertuples(index=False)]

    con_fb = sqlite3.connect(f"file:{SIM}/backtests_astock2/data_5y/firstboard_5m_5y_pit.db?mode=ro", uri=True)
    fb35 = pd.read_sql("SELECT substr(bar_time,1,10) as dt, substr(sec_code,1,6) as c6, open, high, low, close FROM firstboard_5m_kline WHERE substr(bar_time,12,5)='09:35'", con_fb)
    fb40 = pd.read_sql("SELECT substr(bar_time,1,10) as dt, substr(sec_code,1,6) as c6, low as low940, close as c940 FROM firstboard_5m_kline WHERE substr(bar_time,12,5)='09:40'", con_fb)
    con_fb.close()
    fb = fb35.merge(fb40, on=["c6", "dt"], how="left")
    fb_meta = enrich_pairs(fb[["c6", "dt"]].drop_duplicates())
    fb_j = fb_meta.merge(fb, on=["c6", "dt"])

    m5_out: dict[str, Any] = {}
    for lbl, sub in [
        ("5m_All_LowOpen_-7_-1.5", m5_j[m5_j["gap"].between(-0.07, -0.015)]),
        ("5m_All_LowOpen_Pullback", m5_j[m5_j["gap"].between(-0.07, -0.015) & m5_j["r_prev"].between(-0.09, -0.01)]),
        ("5m_CalAB_Overlap", m5_j[m5_j["is_cal_ab"]]),
        ("5m_All_HighOpen_>=+2", m5_j[m5_j["gap"] >= 0.02]),
        ("FB5m_LowOpen_-7_-1.5", fb_j[fb_j["gap"].between(-0.07, -0.015)]),
        ("FB5m_HighOpen_>=+2", fb_j[fb_j["gap"] >= 0.02]),
    ]:
        if sub.empty:
            m5_out[lbl] = {"n": 0}
            continue
        low940_vs_o = (sub["low940"] / sub["open"] - 1.0).dropna().to_numpy()
        c_vs_o = (sub["close"] / sub["open"] - 1.0).to_numpy()
        h_vs_o = (sub["high"] / sub["open"] - 1.0).to_numpy()
        m5_out[lbl] = {
            "n": int(len(sub)),
            "c935_le_pre05_pct": round(float((c_vs_o <= 0.005).mean() * 100.0), 1),
            "c935_le_pre15_pct": round(float((c_vs_o <= 0.015).mean() * 100.0), 1),
            "c935_le_pre35_pct": round(float((c_vs_o <= 0.035).mean() * 100.0), 1),
            "bar940_low_le_pre15_pct": round(float((low940_vs_o <= 0.015).mean() * 100.0), 1) if len(low940_vs_o) else None,
            "c935_vs_open_bps": _bps_dist(c_vs_o),
            "h935_vs_open_bps": _bps_dist(h_vs_o),
        }

    return {"orderbook_3s": ob_out, "qmt_1y_1m": m1_out, "bars_5m": m5_out}

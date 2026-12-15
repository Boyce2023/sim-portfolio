#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""lib_5m_sim.py — Exact 5-minute microstructure buy & sell simulator (zero future leak, dt-deferral)."""
from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True


def build_5m_lookup(m5_df: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
    """Build fast dict[(date, code6)] -> arrays + precomputed cumulative VWAP and amt_cum."""
    lu: dict[tuple[str, str], dict[str, Any]] = {}
    df = m5_df.sort_values(["date", "c6", "hhmm_int"], kind="mergesort")
    for (dt, c6), grp in df.groupby(["date", "c6"], sort=False):
        hh = grp["hhmm_int"].to_numpy(np.int64)
        op = grp["open"].to_numpy(np.float64)
        hi = grp["high"].to_numpy(np.float64)
        lo = grp["low"].to_numpy(np.float64)
        cl = grp["close"].to_numpy(np.float64)
        vol = grp["volume"].to_numpy(np.float64)
        amt = grp["amount"].to_numpy(np.float64)
        cum_v = np.cumsum(vol)
        cum_a = np.cumsum(amt)
        vwap = np.where(cum_v > 0.0, cum_a / np.maximum(cum_v, 1e-12), cl)
        h2i = {int(h): i for i, h in enumerate(hh)}
        lu[(str(dt)[:10], str(c6).zfill(6))] = {
            "hh": hh, "op": op, "hi": hi, "lo": lo, "cl": cl,
            "vol": vol, "amt": amt, "cum_a_yi": cum_a / 1e8,
            "vwap": vwap, "h2i": h2i,
        }
    return lu


def _defer_dt_day(row: dict[str, Any], start_k: int) -> tuple[int, float, int]:
    """Find first non-yizi-dt open starting at day index start_k (1..5)."""
    for k in range(start_k, 6):
        dt_k = row.get(f"d{k}_date")
        if dt_k is None or (isinstance(dt_k, float) and np.isnan(dt_k)):
            break
        op = float(row[f"d{k}_open"])
        dtp = float(row[f"d{k}_dt_px"])
        yz = bool(row[f"d{k}_is_yizi"])
        dtf = bool(row[f"d{k}_is_dt"])
        if op > 0.0 and (not (yz and dtf)) and (op > dtp + 0.005):
            return k, op, 925
    # Fallback to last available day close
    for k in range(5, 0, -1):
        dt_k = row.get(f"d{k}_date")
        if dt_k is not None and not (isinstance(dt_k, float) and np.isnan(dt_k)):
            return k, float(row[f"d{k}_close"]), 1500
    return 0, float(row["close"]), 1500


def _exec_sell_at_bar(
    row: dict[str, Any], b5: dict[str, Any], k: int, start_idx: int, dt_p: float
) -> tuple[int, float, int]:
    """Execute sell at bar start_idx open (or wait for non-dt bar / defer to next day)."""
    hh, op = b5["hh"], b5["op"]
    for j in range(start_idx, len(hh)):
        if op[j] > dt_p + 0.005:
            return k, float(op[j]), int(hh[j])
    return _defer_dt_day(row, k + 1)


def _ride_zt_from(
    row: dict[str, Any], lu_5m: dict[tuple[str, str], dict[str, Any]],
    start_k: int, dev_ride: float | None = 0.95,
) -> tuple[int, float, int, str]:
    """Ride limit-up from start_k (e.g. D2 when D1 sealed) until first unseal/1455 or dev_ride trigger."""
    c6 = str(row["code6"]).zfill(6)
    for k in range(start_k, 6):
        dt_k = row.get(f"d{k}_date")
        if dt_k is None or (isinstance(dt_k, float) and np.isnan(dt_k)):
            break
        dt_s = str(dt_k)[:10]
        op, hi, cl = float(row[f"d{k}_open"]), float(row[f"d{k}_high"]), float(row[f"d{k}_close"])
        zt_p, dt_p = float(row[f"d{k}_zt_px"]), float(row[f"d{k}_dt_px"])
        yz, dtf = bool(row[f"d{k}_is_yizi"]), bool(row[f"d{k}_is_dt"])
        if yz and dtf:
            return _defer_dt_day(row, k) + ("zt_dt_defer",)
        # Check causal anomaly limit on D2 if available
        if dev_ride is not None and k == 2:
            tag = int(round(dev_ride * 100))
            px_lim_raw = row.get(f"px_{tag}_d2")
            if px_lim_raw is not None and np.isfinite(px_lim_raw):
                lim = round(float(px_lim_raw) * (float(row[f"d{k}_qfq_factor"]) / float(row["qfq_factor"])), 2)
                if lim <= zt_p + 1e-6:
                    if op >= lim - 1e-6 and op > dt_p + 0.005:
                        return k, op, 925, f"D{k}_PX{tag}_Open"
                    if hi >= lim - 1e-6 and hi > dt_p + 0.005:
                        b5 = lu_5m.get((dt_s, c6))
                        if b5 is not None:
                            for j in range(len(b5["hh"])):
                                if b5["hi"][j] >= lim - 1e-6 and b5["hi"][j] > dt_p + 0.005:
                                    px_f = min(zt_p, max(float(b5["op"][j]), lim))
                                    if px_f > dt_p + 0.005:
                                        return k, px_f, int(b5["hh"][j]), f"D{k}_PX{tag}_Intra"
                        return k, min(zt_p, max(op, lim)), 1400, f"D{k}_PX{tag}_Est"
        if not bool(row[f"d{k}_is_zt"]):
            if dtf:
                return _defer_dt_day(row, k + 1) + ("zt_break_dt_defer",)
            b5 = lu_5m.get((dt_s, c6))
            if b5 is not None and 1455 in b5["h2i"]:
                i55 = b5["h2i"][1455]
                if b5["cl"][i55] < zt_p - 0.005:
                    ek, epx, ehh = _exec_sell_at_bar(row, b5, k, i55 + 1, dt_p)
                    return ek, epx, ehh, f"D{k}_1455_Break"
            return k, cl, 1500, f"D{k}_Close_Break"
    return _defer_dt_day(row, 5) + ("Cap_D5",)


def _d1_time_fallback(
    row: dict[str, Any], b5: dict[str, Any], lu_5m: dict[tuple[str, str], dict[str, Any]],
    fb: str, zt1: float, dt1: float, d1_zt: bool, d1_dt: bool,
) -> tuple[int, float, int, str]:
    """Execute D1 fallback rule after cutoff or if anomaly limit did not trigger."""
    h2i = b5["h2i"]
    if fb == "1455_hard":
        i55 = h2i[1455]
        if b5["cl"][i55] >= zt1 - 0.005:
            return 1, float(row["d1_close"]), 1500, "D1_1500_ZT"
        ek, ep, eh = _exec_sell_at_bar(row, b5, 1, i55 + 1, dt1)
        return ek, ep, eh, "D1_1500_Unseal"
    if fb == "1455_notzt":
        i55 = h2i[1455]
        if b5["cl"][i55] < zt1 - 0.005:
            ek, ep, eh = _exec_sell_at_bar(row, b5, 1, i55 + 1, dt1)
            return ek, ep, eh, "D1_1455_NotZT"
        if d1_zt:
            return _ride_zt_from(row, lu_5m, 2, dev_ride=0.95)
        if d1_dt:
            return _defer_dt_day(row, 2) + ("D1_dt_defer",)
        return 1, float(row["d1_close"]), 1500, "D1_Close_Reopen"
    if fb == "1345_notzt":
        i45 = h2i[1345]
        if b5["cl"][i45] < zt1 - 0.005:
            ek, ep, eh = _exec_sell_at_bar(row, b5, 1, i45 + 1, dt1)
            return ek, ep, eh, "D1_1345_NotZT"
        if d1_zt:
            return _ride_zt_from(row, lu_5m, 2, dev_ride=0.95)
        i55 = h2i[1455]
        if b5["cl"][i55] < zt1 - 0.005:
            ek, ep, eh = _exec_sell_at_bar(row, b5, 1, i55 + 1, dt1)
            return ek, ep, eh, "D1_1455_After1345"
        return (1, float(row["d1_close"]), 1500, "D1_Close") if not d1_dt else (_defer_dt_day(row, 2) + ("D1_dt_defer",))
    if fb == "1030_vwap":
        i30 = h2i[1030]
        if b5["cl"][i30] < b5["vwap"][i30] - 1e-6 and b5["cl"][i30] < zt1 - 0.005:
            ek, ep, eh = _exec_sell_at_bar(row, b5, 1, i30 + 1, dt1)
            return ek, ep, eh, "D1_1030_BelowVWAP"
        i55 = h2i[1455]
        if b5["cl"][i55] < zt1 - 0.005:
            ek, ep, eh = _exec_sell_at_bar(row, b5, 1, i55 + 1, dt1)
            return ek, ep, eh, "D1_1455_AfterVWAP"
        if d1_zt:
            return _ride_zt_from(row, lu_5m, 2, dev_ride=0.95)
        return (1, float(row["d1_close"]), 1500, "D1_Close") if not d1_dt else (_defer_dt_day(row, 2) + ("D1_dt_defer",))
    if fb == "1030_vwap_hard":
        i30 = h2i[1030]
        if b5["cl"][i30] < b5["vwap"][i30] - 1e-6 and b5["cl"][i30] < zt1 - 0.005:
            ek, ep, eh = _exec_sell_at_bar(row, b5, 1, i30 + 1, dt1)
            return ek, ep, eh, "D1_1030_BelowVWAP"
        i55 = h2i[1455]
        if b5["cl"][i55] >= zt1 - 0.005:
            return 1, float(row["d1_close"]), 1500, "D1_1500_ZT"
        ek, ep, eh = _exec_sell_at_bar(row, b5, 1, i55 + 1, dt1)
        return ek, ep, eh, "D1_1500_AfterVWAP"
    raise ValueError(f"Unknown fallback: {fb}")


def sim_sell_rule(
    row: dict[str, Any], lu_5m: dict[tuple[str, str], dict[str, Any]],
    buy_px: float, rule: str, strict_through: bool = False,
) -> dict[str, Any]:
    """Chronological 5m exit simulator with exact limit-down deferral & qfq adjustment."""
    d1_dt = row.get("d1_date")
    if d1_dt is None or (isinstance(d1_dt, float) and np.isnan(d1_dt)) or not np.isfinite(buy_px) or buy_px <= 0.0:
        return {"ok": False, "gross_ret": np.nan, "exit_k": 0, "exit_date": "", "exit_hhmm": 0, "tag": "NO_D1"}
    c6, dt1_s = str(row["code6"]).zfill(6), str(d1_dt)[:10]
    b5_1 = lu_5m.get((dt1_s, c6))
    op1, hi1, cl1 = float(row["d1_open"]), float(row["d1_high"]), float(row["d1_close"])
    zt1, dt1 = float(row["d1_zt_px"]), float(row["d1_dt_px"])
    d1_zt, d1_dtf, d1_yz = bool(row["d1_is_zt"]), bool(row["d1_is_dt"]), bool(row["d1_is_yizi"])
    qf0, qf1 = float(row["qfq_factor"]), float(row["d1_qfq_factor"])

    def _pack(ek: int, epx: float, eh: int, tag: str) -> dict[str, Any]:
        ed_s = str(row[f"d{ek}_date"])[:10]
        qfe = float(row[f"d{ek}_qfq_factor"])
        gr = (epx / qfe) / (buy_px / qf0) - 1.0
        return {"ok": True, "gross_ret": float(gr), "exit_k": ek, "exit_date": ed_s, "exit_hhmm": eh, "tag": tag}

    # Pure D1 09:25
    if rule == "T_D1_0925":
        if d1_yz and d1_dtf or op1 <= dt1 + 0.005:
            ek, ep, eh = _defer_dt_day(row, 2 if (d1_yz and d1_dtf) else 1)
            return _pack(ek, ep, eh, "D1_0925_dt_defer")
        return _pack(1, op1, 925, "D1_0925")

    # Pure D2 09:25 / D2 14:55 (defer if dt-locked)
    if rule == "T_D2_0925":
        ek, ep, eh = _defer_dt_day(row, 2)
        return _pack(ek, ep, eh, "D2_0925")
    if rule == "T_D2_1455":
        d2_dt = row.get("d2_date")
        if d2_dt is None or (isinstance(d2_dt, float) and np.isnan(d2_dt)):
            ek, ep, eh = _defer_dt_day(row, 1)
            return _pack(ek, ep, eh, "D2_miss_D1")
        dt2_s = str(d2_dt)[:10]
        b5_2 = lu_5m.get((dt2_s, c6))
        dt2 = float(row["d2_dt_px"])
        if bool(row["d2_is_yizi"]) and bool(row["d2_is_dt"]):
            ek, ep, eh = _defer_dt_day(row, 3)
            return _pack(ek, ep, eh, "D2_dt_defer")
        if b5_2 is not None and 1455 in b5_2["h2i"]:
            ek, ep, eh = _exec_sell_at_bar(row, b5_2, 2, b5_2["h2i"][1455] + 1, dt2)
            return _pack(ek, ep, eh, "D2_1455")
        if bool(row["d2_is_dt"]):
            ek, ep, eh = _defer_dt_day(row, 3)
            return _pack(ek, ep, eh, "D2_dt_defer")
        return _pack(2, float(row["d2_close"]), 1500, "D2_1500")

    # Handle D1 full-day yizi limit-down before intraday checks
    if (d1_yz and d1_dtf) or b5_1 is None:
        ek, ep, eh = _defer_dt_day(row, 2 if (d1_yz and d1_dtf) else 1)
        return _pack(ek, ep, eh, "D1_yizi_dt_defer")

    # Pure D1 fixed time exits
    if rule in ("T_D1_0945", "T_D1_1000", "T_D1_1030", "T_D1_1345_all"):
        hh_chk = {"T_D1_0945": 945, "T_D1_1000": 1000, "T_D1_1030": 1030, "T_D1_1345_all": 1345}[rule]
        idx = b5_1["h2i"][hh_chk]
        ek, ep, eh = _exec_sell_at_bar(row, b5_1, 1, idx + 1, dt1)
        return _pack(ek, ep, eh, rule)

    if rule in ("T_D1_1030_vwap", "T_D1_1030_vwap_hard", "T_D1_1345_notzt", "T_D1_1455_notzt", "T_D1_1500_hard"):
        fb_m = {"T_D1_1030_vwap": "1030_vwap", "T_D1_1030_vwap_hard": "1030_vwap_hard", "T_D1_1345_notzt": "1345_notzt", "T_D1_1455_notzt": "1455_notzt", "T_D1_1500_hard": "1455_hard"}[rule]
        ek, ep, eh, tag = _d1_time_fallback(row, b5_1, lu_5m, fb_m, zt1, dt1, d1_zt, d1_dtf)
        return _pack(ek, ep, eh, tag)

    # Anomaly-line exits: format "L_px{93|95|97|99}_fb_{1030vwap|1345|1455notzt|1455hard}" or "L10_..."
    if rule.startswith(("L_px", "L10_px")):
        parts = rule.split("_fb_")
        px_col_pfx = "px10_" if rule.startswith("L10_") else "px_"
        dev_tag = parts[0].split("px")[1]
        fb_raw = parts[1]
        fb_m = {"1030vwap": "1030_vwap", "1345": "1345_notzt", "1455notzt": "1455_notzt", "1455hard": "1455_hard"}[fb_raw]

        raw_lim = row.get(f"{px_col_pfx}{dev_tag}_d1")
        lim = np.nan
        if raw_lim is not None and np.isfinite(raw_lim) and float(raw_lim) < 90000.0:
            lim = round(float(raw_lim) * (qf1 / qf0), 2)

        thr_add = 0.01 if strict_through else -1e-6
        if np.isfinite(lim) and lim <= zt1 + 1e-6:
            if op1 >= lim + thr_add and op1 > dt1 + 0.005:
                return _pack(1, op1, 925, f"D1_PX{dev_tag}_Open")

        hh, op, hi, cl, vw = b5_1["hh"], b5_1["op"], b5_1["hi"], b5_1["cl"], b5_1["vwap"]
        for j in range(len(hh)):
            # 1) Check intraday hit of anomaly limit before or during bar j
            if np.isfinite(lim) and lim <= zt1 + 1e-6 and hi[j] >= lim + thr_add:
                px_fill = min(zt1, max(float(op[j]), lim))
                if px_fill > dt1 + 0.005:
                    return _pack(1, px_fill, int(hh[j]), f"D1_PX{dev_tag}_Intra")
            # 2) Chronological fallback triggers at bar close
            hj = int(hh[j])
            if hj == 1030 and fb_m == "1030_vwap":
                if cl[j] < vw[j] - 1e-6 and cl[j] < zt1 - 0.005:
                    ek, ep, eh = _exec_sell_at_bar(row, b5_1, 1, j + 1, dt1)
                    return _pack(ek, ep, eh, f"PX{dev_tag}_FB_1030VWAP")
            elif hj == 1345 and fb_m == "1345_notzt":
                if cl[j] < zt1 - 0.005:
                    ek, ep, eh = _exec_sell_at_bar(row, b5_1, 1, j + 1, dt1)
                    return _pack(ek, ep, eh, f"PX{dev_tag}_FB_1345NotZT")
            elif hj == 1455:
                if fb_m == "1455_hard":
                    if cl[j] >= zt1 - 0.005:
                        return _pack(1, cl1, 1500, f"PX{dev_tag}_FB_1500ZT")
                    ek, ep, eh = _exec_sell_at_bar(row, b5_1, 1, j + 1, dt1)
                    return _pack(ek, ep, eh, f"PX{dev_tag}_FB_1500Unseal")
                else:
                    if cl[j] < zt1 - 0.005:
                        ek, ep, eh = _exec_sell_at_bar(row, b5_1, 1, j + 1, dt1)
                        return _pack(ek, ep, eh, f"PX{dev_tag}_FB_1455NotZT")
                    if d1_zt:
                        ek, ep, eh, tg = _ride_zt_from(row, lu_5m, 2, dev_ride=0.95)
                        return _pack(ek, ep, eh, f"PX{dev_tag}_{tg}")
                    return (_pack(1, cl1, 1500, f"PX{dev_tag}_FB_Reopen") if not d1_dt else _pack(*_defer_dt_day(row, 2), f"PX{dev_tag}_dt_defer"))

        return (_pack(1, cl1, 1500, f"PX{dev_tag}_EOD") if not d1_dt else _pack(*_defer_dt_day(row, 2), f"PX{dev_tag}_dt_defer"))

    raise ValueError(f"Unknown sell rule: {rule}")


def extract_d0_causal_features(row: dict[str, Any], b5_0: dict[str, Any] | None) -> dict[str, Any]:
    """Compute strictly causal D0 intraday features at 09:25, 10:30, 13:30, 14:50, 14:55."""
    pc0 = float(row["pre_close"])
    op0 = float(row["open"])
    zt0 = float(row["zt_px"])
    dt0 = float(row["dt_px"])
    px100 = float(row.get("px_100_d0", 99999.0) or 99999.0)
    px10_100 = float(row.get("px10_100_d0", 99999.0) or 99999.0)
    rf_yi = float(row.get("real_free_mcap_yi") or 0.0)
    out: dict[str, Any] = {
        "exec_0925": op0,
        "room_100_0925": (px100 / op0 - 1.0) if (op0 > 0 and px100 < 90000.0) else 1.0,
        "room10_100_0925": (px10_100 / op0 - 1.0) if (op0 > 0 and px10_100 < 90000.0) else 1.0,
    }
    if b5_0 is None:
        return out
    h2i = b5_0["h2i"]
    for t_lbl, hh_k in (("1030", 1030), ("1330", 1330), ("1450", 1450), ("1455", 1455)):
        idx = h2i.get(hh_k)
        if idx is None or idx + 1 >= len(b5_0["hh"]):
            out[f"buyable_{t_lbl}"] = False
            continue
        px_t = float(b5_0["cl"][idx])
        ex_t = float(b5_0["op"][idx + 1])
        vw_t = float(b5_0["vwap"][idx])
        hi_t = float(np.max(b5_0["hi"][: idx + 1]))
        amt_t = float(b5_0["cum_a_yi"][idx])
        buy_ok = (px_t < zt0 - 0.005) and (px_t > dt0 + 0.005) and (ex_t < zt0 - 0.005) and (ex_t > dt0 + 0.005)
        out[f"px_{t_lbl}"] = px_t
        out[f"exec_{t_lbl}"] = ex_t
        out[f"buyable_{t_lbl}"] = buy_ok
        out[f"pct_{t_lbl}"] = (px_t / pc0 - 1.0) if pc0 > 0 else np.nan
        out[f"above_vwap_{t_lbl}"] = px_t >= vw_t - 1e-6
        out[f"is_yang_{t_lbl}"] = px_t > op0
        out[f"under_px100_{t_lbl}"] = px_t < px100 - 1e-6
        out[f"under_px10_100_{t_lbl}"] = px_t < px10_100 - 1e-6
        out[f"touched_zt_{t_lbl}"] = hi_t >= zt0 - 0.005
        out[f"amt_{t_lbl}_yi"] = amt_t
        out[f"real_turn_{t_lbl}"] = (amt_t / rf_yi * 100.0) if rf_yi > 0 else np.nan
    return out

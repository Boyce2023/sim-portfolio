#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_l2_signals_and_exits.py — Bidirectional 5m rules, 4 paired exits & D15 metrics."""
from __future__ import annotations

import sys
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import _l2_common as lc  # noqa: E402

ENTRY_RULES = [
    "B0_0925_OpenDirect",
    "N1_RedVWAP",
    "N2_Push3_VWAP",
    "N3_MidAM_1040_Break",
    "N4_PM_1345_Reclaim",
    "N5_TailStrong_1435",
    "D1_DropFromOpen_3pct",
    "D2_PanicReversalBar",
    "D3_TailDip_1435",
]
EXIT_RULES = ["X1_T1Open", "X2_T1_1030", "X3_T1Close", "X4_ZTRide_ElseT1Cut"]


def calc_zt_px(pre_close: float, is_20cm: bool) -> float:
    mult = 1.20 if is_20cm else 1.10
    return float(int(pre_close * mult * 100.0 + 0.5) / 100.0)


def calc_dt_px(pre_close: float, is_20cm: bool) -> float:
    mult = 0.80 if is_20cm else 0.90
    return float(np.floor(pre_close * mult * 100.0 + 0.5 + 1e-9) / 100.0)


def eval_entries_causal(arr: np.ndarray, pre_close: float, open_px: float, is_20cm: bool) -> dict[str, dict[str, Any]]:
    """Strictly causal bar[t] trigger -> bar[t+1].open fill with ZT/DT guards."""
    hh = arr[:, 0]
    op, hi, lo, cl, vol, amt = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
    cum_amt = np.cumsum(amt)
    cum_vol = np.cumsum(vol)
    cum_vwap = np.where(cum_vol > 0.0, cum_amt / np.maximum(cum_vol, 1e-12), cl)
    hi_sf = np.maximum.accumulate(hi)
    lo_sf = np.minimum.accumulate(lo)
    zt_cut = calc_zt_px(pre_close, is_20cm) - 0.005
    dt_cut = calc_dt_px(pre_close, is_20cm) + 0.005

    res: dict[str, dict[str, Any]] = {}
    b0_unbuy = (open_px <= 0.0) or (open_px >= zt_cut) or (op[0] == hi[0] == lo[0] >= zt_cut)
    res["B0_0925_OpenDirect"] = {
        "status": "MISS_ZT" if b0_unbuy else "FILL",
        "sig_hhmm": 925, "buy_hhmm": 925, "buy_px": float(open_px),
    }

    def _try_fill(rule: str, t: int, is_dip: bool = False) -> None:
        ct = float(cl[t])
        o1, h1, l1 = float(op[t + 1]), float(hi[t + 1]), float(lo[t + 1])
        bhh = int(hh[t + 1])
        if (ct >= zt_cut) or (o1 <= 0.0) or (o1 >= zt_cut) or (o1 == h1 == l1 >= zt_cut):
            st = "MISS_ZT"
        elif is_dip and (o1 <= dt_cut):
            st = "MISS_DT"
        else:
            st = "FILL"
        res[rule] = {"status": st, "sig_hhmm": int(hh[t]), "buy_hhmm": bhh, "buy_px": o1}

    for t in range(47):
        ht = int(hh[t])
        ct, ot, lt, hit_, at, vt = float(cl[t]), float(op[t]), float(lo[t]), float(hi[t]), float(amt[t]), float(cum_vwap[t])

        if 935 <= ht <= 1015:
            if "N1_RedVWAP" not in res and ct > pre_close and ct > vt:
                _try_fill("N1_RedVWAP", t)
            if "N2_Push3_VWAP" not in res and ct >= open_px * 1.03 and ct > vt:
                _try_fill("N2_Push3_VWAP", t)
        if 1015 <= ht <= 1120:
            if "N3_MidAM_1040_Break" not in res and t >= 1 and ct > float(np.max(hi[:t])) and ct > vt:
                _try_fill("N3_MidAM_1040_Break", t)
        if 1330 <= ht <= 1430:
            if "N4_PM_1345_Reclaim" not in res and t > 24 and ct > vt and ct > pre_close:
                mpm = float(np.mean(amt[24:t]))
                if at > 0.0 and at >= 1.5 * mpm:
                    _try_fill("N4_PM_1345_Reclaim", t)
        if 1430 <= ht <= 1445:
            if "N5_TailStrong_1435" not in res:
                span = float(hi_sf[t] - lo_sf[t])
                clv = (ct - float(lo_sf[t])) / span if span > 1e-9 else 0.5
                if ct > vt and clv >= 0.80 and ct > pre_close and ct < zt_cut:
                    _try_fill("N5_TailStrong_1435", t)

        # Dip-buy track (strictly non-DT locked)
        if 935 <= ht <= 1450:
            if "D1_DropFromOpen_3pct" not in res and ct <= open_px * 0.97 and ct > dt_cut:
                _try_fill("D1_DropFromOpen_3pct", t, is_dip=True)
        if 945 <= ht <= 1450:
            if "D2_PanicReversalBar" not in res and t >= 3 and lo_sf[t] <= open_px * 0.985:
                near_low = min(lt, float(lo[t - 1])) <= float(lo_sf[t]) * 1.002
                bar_span = max(hit_ - lt, 1e-9)
                m_pre = float(np.mean(amt[:t]))
                if near_low and ct > ot and (ct - lt) >= 0.5 * bar_span and ct > dt_cut and at > 0.0 and at >= 1.5 * m_pre:
                    _try_fill("D2_PanicReversalBar", t, is_dip=True)
        if 1430 <= ht <= 1445:
            if "D3_TailDip_1435" not in res:
                if (ct <= open_px * 0.97 or (ct <= pre_close * 0.96 and ct <= open_px)) and ct > dt_cut:
                    _try_fill("D3_TailDip_1435", t, is_dip=True)
    return res


def _is_dt_locked_day(stk: dict[str, Any], j: int, is_20cm: bool) -> bool:
    dp = calc_dt_px(float(stk["pre_close"][j]), is_20cm)
    return (float(stk["open"][j]) <= dp + 0.005) and (float(stk["high"][j]) <= dp + 0.005)


def _resolve_dt_carry(stk: dict[str, Any], k: int, want_open: bool, is_20cm: bool) -> tuple[int, int, float, bool]:
    n = len(stk["dates"])
    k = min(k, n - 1)
    if want_open:
        j = k
        while j < n - 1 and _is_dt_locked_day(stk, j, is_20cm):
            j += 1
        return j, 925, float(stk["open"][j]), (j > k)
    if (not bool(stk["is_dt"][k])) and (not _is_dt_locked_day(stk, k, is_20cm)):
        return k, 1500, float(stk["close"][k]), False
    j = min(k + 1, n - 1)
    while j < n - 1 and _is_dt_locked_day(stk, j, is_20cm):
        j += 1
    hh = 925 if j > k else 1500
    px = float(stk["open"][j]) if j > k else float(stk["close"][j])
    return j, hh, px, True


def sim_4_exits(
    stk_c: dict[str, Any], c6: str, buy_date: str, buy_px: float,
    bars_5m: dict[tuple[str, str], np.ndarray],
) -> dict[str, dict[str, Any]] | None:
    i0 = stk_c["d2i"].get(buy_date)
    n = len(stk_c["dates"])
    if i0 is None or i0 + 1 >= n or buy_px <= 0.0:
        return None
    dts, am, ac, iz = stk_c["dates"], stk_c["adj_mult"], stk_c["adj_close"], stk_c["is_zt"]
    is_20cm = (str(stk_c["mkt"]) == "20cm")
    buy_adj = float(buy_px) * float(am[i0])
    c0_adj = float(ac[i0])

    x1_spec = _resolve_dt_carry(stk_c, i0 + 1, want_open=True, is_20cm=is_20cm)
    x3_spec = _resolve_dt_carry(stk_c, i0 + 1, want_open=False, is_20cm=is_20cm)

    k_zt = i0 + 1
    while k_zt < n - 1 and bool(iz[k_zt]):
        k_zt += 1
    zt_ride_spec = _resolve_dt_carry(stk_c, k_zt, want_open=False, is_20cm=is_20cm)

    t1_dt = str(dts[i0 + 1])
    arr_t1 = bars_5m.get((c6, t1_dt))
    has_t1_5m = (arr_t1 is not None) and (len(arr_t1) == 48) and (int(arr_t1[11, 0]) == 1030) and (int(arr_t1[12, 0]) == 1035)
    t1_dt_lock = _is_dt_locked_day(stk_c, i0 + 1, is_20cm)

    x2_used_5m = False
    if t1_dt_lock:
        x2_spec = x3_spec
    elif has_t1_5m:
        pc_t1 = float(stk_c["pre_close"][i0 + 1])
        zt_c1 = calc_zt_px(pc_t1, is_20cm) - 0.005
        dt_c1 = calc_dt_px(pc_t1, is_20cm) + 0.005
        zt_1030 = (arr_t1[11, 4] >= zt_c1) or (arr_t1[12, 1] >= zt_c1)
        dt_1030 = (arr_t1[11, 4] <= dt_c1) and (arr_t1[12, 1] <= dt_c1)
        if zt_1030:
            x2_spec = zt_ride_spec if bool(iz[i0 + 1]) else x3_spec
            x2_used_5m = True
        elif dt_1030 or arr_t1[12, 5] <= 0.0:
            x2_spec = x3_spec
        else:
            x2_spec = (i0 + 1, 1030, float(arr_t1[12, 1]), False)
            x2_used_5m = True
    else:
        x2_spec = zt_ride_spec if bool(iz[i0 + 1]) else x3_spec

    if bool(iz[i0]):
        x4_spec = zt_ride_spec
    elif t1_dt_lock:
        x4_spec = x3_spec
    elif has_t1_5m:
        pc_t1 = float(stk_c["pre_close"][i0 + 1])
        zt_c1 = calc_zt_px(pc_t1, is_20cm) - 0.005
        dt_c1 = calc_dt_px(pc_t1, is_20cm) + 0.005
        zt_1030 = (arr_t1[11, 4] >= zt_c1) or (arr_t1[12, 1] >= zt_c1)
        dt_1030 = (arr_t1[11, 4] <= dt_c1) and (arr_t1[12, 1] <= dt_c1)
        t1_1030_adj = float(arr_t1[11, 4]) * float(am[i0 + 1])
        if (not zt_1030) and (not dt_1030) and (arr_t1[12, 5] > 0.0) and (c0_adj > 0.0) and (t1_1030_adj < c0_adj * 1.005):
            x4_spec = (i0 + 1, 1030, float(arr_t1[12, 1]), False)
        else:
            x4_spec = x3_spec
    else:
        n1_open = (float(stk_c["open"][i0 + 1]) * float(am[i0 + 1])) / c0_adj - 1.0 if c0_adj > 0 else 0.0
        x4_spec = x1_spec if n1_open < 0.005 else x3_spec

    ex_specs = {"X1_T1Open": x1_spec, "X2_T1_1030": x2_spec, "X3_T1Close": x3_spec, "X4_ZTRide_ElseT1Cut": x4_spec}
    out: dict[str, dict[str, Any]] = {}
    for xname, (ed_i, ex_hh, ex_px, dt_car) in ex_specs.items():
        ex_adj = float(ex_px) * float(am[ed_i])
        r080 = (ex_adj / buy_adj) * (1.0 - 0.0080) - 1.0
        r120 = (ex_adj / buy_adj) * (1.0 - 0.0120) - 1.0
        t0c_ex80 = (ex_adj / c0_adj) * (1.0 - 0.0080) - 1.0 if c0_adj > 0 else 0.0
        segs80 = [[str(dts[i0]), float(c0_adj / buy_adj)]]
        segs120 = [[str(dts[i0]), float(c0_adj / buy_adj)]]
        prev_a = c0_adj
        for k in range(i0 + 1, ed_i):
            ck_a = float(ac[k])
            m = float(ck_a / prev_a)
            segs80.append([str(dts[k]), m]); segs120.append([str(dts[k]), m])
            prev_a = ck_a
        last_m = float(ex_adj / prev_a)
        segs80.append([str(dts[ed_i]), last_m * (1.0 - 0.0080)])
        segs120.append([str(dts[ed_i]), last_m * (1.0 - 0.0120)])
        out[xname] = {
            "exit_date": str(dts[ed_i]), "exit_hhmm": int(ex_hh), "exit_px": float(ex_px),
            "dt_carry": bool(dt_car), "t0_zt": bool(iz[i0]), "t1_5m_used": bool(x2_used_5m if xname == "X2_T1_1030" else has_t1_5m),
            "net_ret_080": float(r080), "net_ret_120": float(r120), "t0_c_to_ex80": float(t0c_ex80),
            "mtm_080": segs80, "mtm_120": segs120,
        }
    return out


def _sim_1slot_slice(df_t: pd.DataFrame, cal_slice: list[str], hs300_map: dict[str, float]) -> dict[str, Any]:
    T = len(cal_slice)
    hs_x = float(np.prod([1.0 + float(hs300_map.get(d, 0.0)) for d in cal_slice])) if T else 1.0
    if T == 0 or df_t.empty:
        return {"slot_n": 0, "slot_80x": 1.0, "slot_120x": 1.0, "mdd80%": 0.0, "hs300_x": round(hs_x, 4), "net_ex300_x": round(1.0 - hs_x, 4), "taken": []}
    d2i = {d: i for i, d in enumerate(cal_slice)}
    lo_d, hi_d = cal_slice[0], cal_slice[-1]
    sub = df_t[(df_t["buy_date"] >= lo_d) & (df_t["buy_date"] <= hi_d)]
    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sub.to_dict("records"):
        by_dt[str(r["buy_date"])].append(r)
    cur_ed, cur_eh = "", 0
    taken: list[dict[str, Any]] = []
    dm80, dm120 = np.ones(T, dtype=np.float64), np.ones(T, dtype=np.float64)
    for dt in cal_slice:
        cands = [r for r in by_dt.get(dt, []) if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
        if not cands:
            continue
        cands.sort(key=lambda x: (int(x["buy_hhmm"]), -float(x.get("score", 0.0)), str(x["code6"])))
        ch = cands[0]
        taken.append(ch)
        cur_ed, cur_eh = str(ch["exit_date"]), int(ch["exit_hhmm"])
        for ds, mv in ch["mtm_080"]:
            idx = d2i.get(str(ds))
            if idx is not None:
                dm80[idx] *= float(mv)
        for ds, mv in ch["mtm_120"]:
            idx = d2i.get(str(ds))
            if idx is not None:
                dm120[idx] *= float(mv)
    nav80, nav120 = np.cumprod(dm80), np.cumprod(dm120)
    peak = np.maximum.accumulate(np.concatenate(([1.0], nav80)))[1:]
    mdd80 = float(np.min(nav80 / peak - 1.0) * 100.0) if T else 0.0
    s80, s120 = float(nav80[-1]), float(nav120[-1])
    return {
        "slot_n": len(taken), "slot_80x": round(s80, 4), "slot_120x": round(s120, 4),
        "mdd80%": round(mdd80, 2), "hs300_x": round(hs_x, 4),
        "net_ex300_x": round(s80 - hs_x, 4), "taken": taken,
    }


def calc_d15_split_metrics(
    df_fills: pd.DataFrame, miss_zt_by_dt: dict[str, int], miss_dt_by_dt: dict[str, int],
    cal_all: list[str], hs300_map: dict[str, float], lo: str, hi: str,
) -> dict[str, Any]:
    cal_sp = [d for d in cal_all if lo <= d <= hi]
    m_zt = sum(v for d, v in miss_zt_by_dt.items() if lo <= d <= hi)
    m_dt = sum(v for d, v in miss_dt_by_dt.items() if lo <= d <= hi)
    sub = df_fills[(df_fills["buy_date"] >= lo) & (df_fills["buy_date"] <= hi)].copy() if not df_fills.empty else pd.DataFrame()
    n = len(sub)
    hs_x = round(float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in cal_sp])) if cal_sp else 1.0, 4)
    if n == 0:
        return {
            "n": 0, "miss_zt": m_zt, "miss_zt%": round(100.0 if m_zt > 0 else 0.0, 1), "miss_dt": m_dt,
            "wr%": np.nan, "avg80%": np.nan, "avg120%": np.nan, "vs_open%": np.nan, "t0c_ex80%": np.nan,
            "plr": np.nan, "bl7%": np.nan, "t1_5m%": np.nan,
            "dew_days": 0, "dew_80x": 1.0, "dew_120x": 1.0, "dew_noTop5C_80x": 1.0,
            "slot_n": 0, "slot_80x": 1.0, "slot_120x": 1.0, "mdd80%": 0.0,
            "hs300_x": hs_x, "net_ex300_x": round(1.0 - hs_x, 4), "stripTop1_80x": 1.0,
        }
    r80, r120 = sub["net_ret_080"].to_numpy(float), sub["net_ret_120"].to_numpy(float)
    wins, losses = r80[r80 > 0], r80[r80 <= 0]
    plr = float(wins.mean() / abs(losses.mean())) if (len(wins) > 0 and len(losses) > 0 and losses.mean() < 0) else (99.9 if len(wins) > 0 else 0.0)
    grp = sub.groupby("buy_date", sort=True).agg(cnt=("code6", "count"), r80=("net_ret_080", "mean"), r120=("net_ret_120", "mean")).reset_index()
    dew80 = float(np.prod(1.0 + grp["r80"].to_numpy(float)))
    dew120 = float(np.prod(1.0 + grp["r120"].to_numpy(float)))
    grp_nt5 = grp.sort_values(["cnt", "r80"], ascending=[False, False]).iloc[5:] if len(grp) > 5 else grp.iloc[0:0]
    dew_nt5 = float(np.prod(1.0 + grp_nt5["r80"].to_numpy(float))) if not grp_nt5.empty else 1.0
    sl = _sim_1slot_slice(sub, cal_sp, hs300_map)
    tk = sl["taken"]
    if len(tk) > 1:
        top1 = max(tk, key=lambda x: float(x["net_ret_080"]))
        m_keep = ~((sub["buy_date"] == str(top1["buy_date"])) & (sub["code6"] == str(top1["code6"])))
        st1 = _sim_1slot_slice(sub[m_keep], cal_sp, hs300_map)["slot_80x"]
    else:
        st1 = 1.0
    return {
        "n": int(n), "miss_zt": int(m_zt), "miss_zt%": round(m_zt / max(1, n + m_zt + m_dt) * 100.0, 1),
        "miss_dt": int(m_dt),
        "wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r80.mean() * 100.0), 2), "avg120%": round(float(r120.mean() * 100.0), 2),
        "vs_open%": round(float(sub["vs_open_pct"].mean() * 100.0), 2),
        "t0c_ex80%": round(float(sub["t0_c_to_ex80"].mean() * 100.0), 2),
        "plr": round(plr, 2), "bl7%": round(float((r80 < -0.07).mean() * 100.0), 1),
        "t1_5m%": round(float(sub["t1_5m_used"].mean() * 100.0), 1),
        "dew_days": int(len(grp)), "dew_80x": round(dew80, 4), "dew_120x": round(dew120, 4),
        "dew_noTop5C_80x": round(dew_nt5, 4),
        "slot_n": sl["slot_n"], "slot_80x": sl["slot_80x"], "slot_120x": sl["slot_120x"],
        "mdd80%": sl["mdd80%"], "hs300_x": sl["hs300_x"], "net_ex300_x": sl["net_ex300_x"],
        "stripTop1_80x": round(st1, 4),
    }

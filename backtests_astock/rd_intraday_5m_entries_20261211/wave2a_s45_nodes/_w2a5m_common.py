#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2a5m_common.py — Zero-lookahead 5m bar store, 3-node signals, paired exits & D15 metrics."""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_intraday_5m_entries_20261211/wave2a_s45_nodes"
MAIN_5M_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
HS300_JSON = SIM / "scripts/s44_index_klines_cache.json"
CACHE_JOINT_PKL = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit/_cache/_cache_joint.pkl"
SUB2_5M_PKL = SIM / "backtests_astock/sandbox_lab/high_dragon_scorecard_20261113/sub2_5m_bars_cache.pkl"
P20_5M_PQ = SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/intraday_5m_20cm_full.parquet"
E54_PQ = SIM / "backtests_astock2/data_5y/cand_3to4_enriched54.parquet"
P20_ENRICHED_PQ = SIM / "backtests_astock/rd_20cm_unified_pwl_20261204/_cache/panel20_enriched.parquet"
P7C_CACHE_PKL = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207/_cache/step7c_pit_cache.pkl"

SPLITS_A = [("21_23_IS", "2021-01-01", "2023-12-31"), ("24_25_VAL", "2024-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-10")]
SPLITS_B = [("21_24", "2021-01-01", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-10")]
NODE_RULES = [
    "N1_RedVWAP", "N1_Push3_VWAP", "N1_Halfway6",
    "N2_BreakAMHigh", "N2_VWAP_Reclaim",
    "N3_PM_BreakHigh", "N3_PM_VolTurn", "N3_TailStrong",
]
EXIT_RULES = ["X1_T1Close", "X2_ZTRide_ElseT1Cut", "X3_Asym_T1OpenCut_T2C"]


def calc_zt_px(pre_close: float, is_20cm: bool) -> float:
    mult = 1.20 if is_20cm else 1.10
    return int(pre_close * mult * 100.0 + 0.5) / 100.0


def load_sfc_and_bench() -> dict[str, Any]:
    cols = [
        "date", "code6", "mkt", "is_st", "open", "high", "low", "close",
        "pre_close", "adj_close", "ret", "open_ret", "is_zt", "is_yizi",
        "is_dt", "streak", "amt_yi", "zdjk_active", "reg_letter_10d", "tox_90d",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc = sfc.sort_values(["code6", "date"]).reset_index(drop=True)
    sfc["adj_mult"] = np.where(sfc["close"] > 0, sfc["adj_close"] / sfc["close"], 1.0)
    cal_all = sorted(sfc["date"].astype(str).unique().tolist())

    stk: dict[str, dict[str, Any]] = {}
    sfc_open_map: dict[tuple[str, str], float] = {}
    sfc_row_map: dict[tuple[str, str], dict[str, Any]] = {}

    c6_arr = sfc["code6"].astype(str).to_numpy()
    dt_arr = sfc["date"].astype(str).to_numpy()
    op_arr = sfc["open"].to_numpy(float)
    hi_arr = sfc["high"].to_numpy(float)
    lo_arr = sfc["low"].to_numpy(float)
    cl_arr = sfc["close"].to_numpy(float)
    pc_arr = sfc["pre_close"].to_numpy(float)
    am_arr = sfc["adj_mult"].to_numpy(float)
    zt_arr = sfc["is_zt"].fillna(False).to_numpy(bool)
    yz_arr = sfc["is_yizi"].fillna(False).to_numpy(bool)
    dtf_arr = sfc["is_dt"].fillna(False).to_numpy(bool)
    st_arr = sfc["is_st"].fillna(False).to_numpy(bool)
    ret_arr = sfc["ret"].to_numpy(float)
    oret_arr = sfc["open_ret"].to_numpy(float)
    strk_arr = sfc["streak"].fillna(0).to_numpy(int)
    amt_arr = sfc["amt_yi"].fillna(0.0).to_numpy(float)
    zd_arr = sfc["zdjk_active"].fillna(False).to_numpy(bool)
    reg_arr = sfc["reg_letter_10d"].fillna(0).to_numpy(int)
    tox_arr = sfc["tox_90d"].fillna(False).to_numpy(bool)
    mkt_arr = sfc["mkt"].astype(str).to_numpy()
    return {
        "sfc_df": sfc, "cal_all": cal_all, "c6_arr": c6_arr, "dt_arr": dt_arr,
        "op_arr": op_arr, "hi_arr": hi_arr, "lo_arr": lo_arr, "cl_arr": cl_arr,
        "pc_arr": pc_arr, "am_arr": am_arr, "zt_arr": zt_arr, "yz_arr": yz_arr,
        "dtf_arr": dtf_arr, "st_arr": st_arr, "ret_arr": ret_arr, "oret_arr": oret_arr,
        "strk_arr": strk_arr, "amt_arr": amt_arr, "zd_arr": zd_arr, "reg_arr": reg_arr,
        "tox_arr": tox_arr, "mkt_arr": mkt_arr,
    }


def build_sfc_index(raw: dict[str, Any]) -> dict[str, Any]:
    """Build per-code vectorized arrays & O(1) lookup maps from SFC + hs300."""
    c6_a, dt_a = raw["c6_arr"], raw["dt_arr"]
    n = len(c6_a)
    bounds = np.flatnonzero(c6_a[1:] != c6_a[:-1]) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [n]))
    stk: dict[str, dict[str, Any]] = {}
    open_map: dict[tuple[str, str], float] = {}
    row_map: dict[tuple[str, str], tuple] = {}
    for s, e in zip(starts, ends):
        c6 = str(c6_a[s]).zfill(6)
        dts = dt_a[s:e]
        d2i = {str(d): int(i) for i, d in enumerate(dts)}
        stk[c6] = {
            "dates": dts, "d2i": d2i,
            "open": raw["op_arr"][s:e], "high": raw["hi_arr"][s:e],
            "low": raw["lo_arr"][s:e], "close": raw["cl_arr"][s:e],
            "pre_close": raw["pc_arr"][s:e], "adj_mult": raw["am_arr"][s:e],
            "is_zt": raw["zt_arr"][s:e], "is_yizi": raw["yz_arr"][s:e],
            "is_dt": raw["dtf_arr"][s:e], "is_st": raw["st_arr"][s:e],
            "zdjk": raw["zd_arr"][s:e], "reg10": raw["reg_arr"][s:e],
            "tox90": raw["tox_arr"][s:e], "mkt": str(raw["mkt_arr"][s]),
        }
    for i in range(n):
        k = (str(c6_a[i]).zfill(6), str(dt_a[i]))
        open_map[k] = float(raw["op_arr"][i])
        row_map[k] = (
            float(raw["pc_arr"][i]), float(raw["op_arr"][i]), bool(raw["zt_arr"][i]),
            bool(raw["st_arr"][i]), bool(raw["zd_arr"][i]), int(raw["reg_arr"][i]),
            bool(raw["tox_arr"][i]), float(raw["oret_arr"][i]), str(raw["mkt_arr"][i]),
        )
    hs_raw = json.loads(HS300_JSON.read_text(encoding="utf-8"))
    hs_d = hs_raw["sh000300"]
    hs_s = pd.Series({str(k)[:10]: float(v) for k, v in hs_d.items()}).sort_index().pct_change().fillna(0.0)
    hs300_map = {str(k): float(v) for k, v in hs_s.items()}
    return {
        "stk": stk, "open_map": open_map, "row_map": row_map,
        "cal_all": raw["cal_all"], "hs300_map": hs300_map,
    }


def _pack_clean_5m(
    df_sub: pd.DataFrame, col_c6: str, col_dt: str, col_hh: str,
    open_map: dict[tuple[str, str], float], out: dict[tuple[str, str], np.ndarray],
) -> tuple[int, int, int]:
    """Validate len==48 and abs(bar0_open - sfc.open)/sfc.open <= 0.02; pack 48x7 float64 arrays."""
    df_s = df_sub.sort_values([col_c6, col_dt, col_hh])
    c6_v = df_s[col_c6].astype(str).str.zfill(6).to_numpy()
    dt_v = df_s[col_dt].astype(str).str[:10].to_numpy()
    mat = df_s[[col_hh, "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
    n = len(c6_v)
    if n == 0:
        return 0, 0, 0
    chg = np.flatnonzero((c6_v[1:] != c6_v[:-1]) | (dt_v[1:] != dt_v[:-1])) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [n]))
    kept, bad_len, bad_op = 0, 0, 0
    for s, e in zip(starts, ends):
        if e - s != 48:
            bad_len += 1
            continue
        k = (str(c6_v[s]), str(dt_v[s]))
        so = open_map.get(k)
        if so is None or so <= 0 or abs(mat[s, 1] - so) / so > 0.02:
            bad_op += 1
            continue
        if k not in out:
            out[k] = mat[s:e]
            kept += 1
    return kept, bad_len, bad_op


def load_5m_store(open_map: dict[tuple[str, str], float], need_c6: set[str] | None = None) -> dict[str, Any]:
    """Load clean MAIN_5M (48 bars + bar0<=2% SFC open) and optional local companion caches."""
    cols = ["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]
    df = pd.read_parquet(MAIN_5M_PQ, columns=cols)
    if need_c6 is not None:
        df = df[df["c6"].astype(str).str.zfill(6).isin(need_c6)].copy()
    main_bars: dict[tuple[str, str], np.ndarray] = {}
    kept_m, bl_m, bo_m = _pack_clean_5m(df, "c6", "date", "hhmm_int", open_map, main_bars)

    sub2_bars: dict[tuple[str, str], np.ndarray] = {}
    if SUB2_5M_PKL.exists():
        sub2_raw = pickle.load(open(SUB2_5M_PKL, "rb"))
        for k_raw, v_df in sub2_raw.items():
            c6, bd = str(k_raw[0]).zfill(6), str(k_raw[2])[:10]
            if (c6, bd) in main_bars or not isinstance(v_df, pd.DataFrame) or v_df.empty:
                continue
            vd = v_df[v_df["date"].astype(str).str[:10] == bd].copy()
            if len(vd) != 48:
                continue
            vd["hhmm_int"] = vd["hhmm"].astype(str).str.replace(":", "", regex=False).astype(int)
            vd["c6"] = c6
            _pack_clean_5m(vd, "c6", "date", "hhmm_int", open_map, sub2_bars)

    p20_bars: dict[tuple[str, str], np.ndarray] = {}
    if P20_5M_PQ.exists():
        p20 = pd.read_parquet(P20_5M_PQ, columns=["c6", "dt", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
        if need_c6 is not None:
            p20 = p20[p20["c6"].astype(str).str.zfill(6).isin(need_c6)].copy()
        _pack_clean_5m(p20, "c6", "dt", "hhmm_int", open_map, p20_bars)

    return {
        "main": main_bars,
        "sub2": sub2_bars,
        "p20": p20_bars,
        "audit": {"main_kept": kept_m, "main_bad_len": bl_m, "main_bad_bar0_open": bo_m, "sub2_added": len(sub2_bars), "p20_loaded": len(p20_bars)},
    }


def eval_3nodes_causal(arr: np.ndarray, pre_close: float, open_px: float, is_20cm: bool) -> dict[str, dict[str, Any]]:
    """Strictly causal bar-by-bar evaluation on bars[0..t] with bar[t+1].open fill & ZT guard."""
    hh = arr[:, 0]
    op, hi, lo, cl, vol, amt = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5], arr[:, 6]
    cum_amt = np.cumsum(amt)
    cum_vol = np.cumsum(vol)
    cum_vwap = np.where(cum_vol > 0.0, cum_amt / np.maximum(cum_vol, 1e-12), cl)
    hi_sf = np.maximum.accumulate(hi)
    lo_sf = np.minimum.accumulate(lo)
    am_high = float(np.max(hi[:24]))
    zt_cut = calc_zt_px(pre_close, is_20cm) - 0.005

    res: dict[str, dict[str, Any]] = {}

    def _try_fill(rule: str, t: int) -> None:
        o1, h1, l1 = float(op[t + 1]), float(hi[t + 1]), float(lo[t + 1])
        bhh = int(hh[t + 1])
        unbuy = (o1 <= 0.0) or (o1 >= zt_cut) or (o1 == h1 == l1 >= zt_cut)
        res[rule] = {
            "status": "MISS_ZT" if unbuy else "FILL",
            "sig_hhmm": int(hh[t]),
            "buy_hhmm": bhh,
            "buy_px": o1,
        }

    for t in range(47):
        ht = int(hh[t])
        ct, lt, at, vt = float(cl[t]), float(lo[t]), float(amt[t]), float(cum_vwap[t])
        # Node 1: 09:35..09:55
        if 935 <= ht <= 955:
            if "N1_RedVWAP" not in res and ct > pre_close and ct > vt and ct >= open_px * 1.02:
                _try_fill("N1_RedVWAP", t)
            if "N1_Push3_VWAP" not in res and ct >= pre_close * 1.03 and ct > vt and lt >= vt * 0.99:
                _try_fill("N1_Push3_VWAP", t)
            m_hw = 1.10 if is_20cm else 1.06
            if "N1_Halfway6" not in res and ct >= pre_close * m_hw and ct > vt:
                _try_fill("N1_Halfway6", t)
        # Node 2: 10:30..11:05
        elif 1030 <= ht <= 1105:
            if "N2_BreakAMHigh" not in res and t >= 6 and ct > float(np.max(hi[:t])) and ct > vt and ct >= pre_close * 1.02:
                m6 = float(np.mean(amt[t - 6:t]))
                if at > 0.0 and at >= 1.5 * m6:
                    _try_fill("N2_BreakAMHigh", t)
            m_rc = 1.05 if is_20cm else 1.03
            if "N2_VWAP_Reclaim" not in res and t >= 1 and float(np.min(lo[:t])) >= pre_close * 0.96 and ct > vt and ct >= pre_close * m_rc:
                _try_fill("N2_VWAP_Reclaim", t)
        # Node 3a: 13:45..14:35
        if 1345 <= ht <= 1435:
            if "N3_PM_BreakHigh" not in res and ct > am_high and ct > vt and ct >= pre_close * 1.03:
                _try_fill("N3_PM_BreakHigh", t)
            if "N3_PM_VolTurn" not in res and t > 24 and ct > vt and ct >= pre_close * 1.02:
                mpm = float(np.mean(amt[24:t]))
                if at > 0.0 and at >= 2.0 * mpm:
                    _try_fill("N3_PM_VolTurn", t)
        # Node 3b: 14:30..14:45
        if 1430 <= ht <= 1445 and "N3_TailStrong" not in res:
            span = float(hi_sf[t] - lo_sf[t])
            clv = (ct - float(lo_sf[t])) / span if span > 1e-9 else 0.5
            ret_sf = ct / pre_close - 1.0
            lo_r, hi_r = (0.05, 0.15) if is_20cm else (0.03, 0.08)
            if ct > vt and clv >= 0.80 and (lo_r <= ret_sf <= hi_r):
                _try_fill("N3_TailStrong", t)
    return res


def _resolve_dt_carry(stk: dict[str, Any], k: int, want_open: bool) -> tuple[int, int, float, bool]:
    n = len(stk["dates"])
    k = min(k, n - 1)
    if want_open:
        j = k
        while j < n - 1 and bool(stk["is_dt"][j]) and bool(stk["is_yizi"][j]):
            j += 1
        return j, 925, float(stk["open"][j]), (j > k)
    if not bool(stk["is_dt"][k]):
        return k, 1500, float(stk["close"][k]), False
    j = min(k + 1, n - 1)
    while j < n - 1 and bool(stk["is_dt"][j]) and bool(stk["is_yizi"][j]):
        j += 1
    hh = 925 if j > k else 1500
    px = float(stk["open"][j]) if j > k else float(stk["close"][j])
    return j, hh, px, True


def sim_paired_exits(stk: dict[str, Any], buy_date: str, buy_px: float) -> dict[str, dict[str, Any]] | None:
    """Simulate X1, X2, X3 on the exact same (buy_date, buy_px) using SFC adj_mult & is_dt carry."""
    i0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if i0 is None or i0 + 1 >= n or buy_px <= 0.0:
        return None
    dts, cl, op, am = stk["dates"], stk["close"], stk["open"], stk["adj_mult"]
    iz, buy_adj = stk["is_zt"], buy_px * float(am[i0])
    c0_adj = float(cl[i0]) * float(am[i0])
    n1_open = (float(op[i0 + 1]) * float(am[i0 + 1])) / c0_adj - 1.0 if c0_adj > 0 else 0.0

    ex_specs: dict[str, tuple[int, int, float, bool]] = {}
    ex_specs["X1_T1Close"] = _resolve_dt_carry(stk, i0 + 1, want_open=False)

    if bool(iz[i0]):
        k = i0 + 1
        while k < n - 1 and bool(iz[k]):
            k += 1
        ex_specs["X2_ZTRide_ElseT1Cut"] = _resolve_dt_carry(stk, k, want_open=False)
    else:
        ex_specs["X2_ZTRide_ElseT1Cut"] = _resolve_dt_carry(stk, i0 + 1, want_open=(n1_open < 0.005))

    if n1_open < -0.01:
        ex_specs["X3_Asym_T1OpenCut_T2C"] = _resolve_dt_carry(stk, i0 + 1, want_open=True)
    else:
        ex_specs["X3_Asym_T1OpenCut_T2C"] = _resolve_dt_carry(stk, min(i0 + 2, n - 1), want_open=False)

    out: dict[str, dict[str, Any]] = {}
    for xname, (ed_i, ex_hh, ex_px, dt_car) in ex_specs.items():
        ex_adj = ex_px * float(am[ed_i])
        r080 = (ex_adj / buy_adj) * (1.0 - 0.0080) - 1.0
        r120 = (ex_adj / buy_adj) * (1.0 - 0.0120) - 1.0
        segs80, segs120 = [[str(dts[i0]), float(c0_adj / buy_adj)]], [[str(dts[i0]), float(c0_adj / buy_adj)]]
        prev_a = c0_adj
        for k in range(i0 + 1, ed_i):
            ck_a = float(cl[k]) * float(am[k])
            m = float(ck_a / prev_a)
            segs80.append([str(dts[k]), m]); segs120.append([str(dts[k]), m])
            prev_a = ck_a
        last_m = float(ex_adj / prev_a)
        segs80.append([str(dts[ed_i]), last_m * (1.0 - 0.0080)])
        segs120.append([str(dts[ed_i]), last_m * (1.0 - 0.0120)])
        out[xname] = {
            "exit_date": str(dts[ed_i]), "exit_hhmm": int(ex_hh), "dt_carry": bool(dt_car),
            "t0_zt": bool(iz[i0]), "net_ret_080": float(r080), "net_ret_120": float(r120),
            "mtm_080": segs80, "mtm_120": segs120,
        }
    return out


def _sim_1slot_slice(df_t: pd.DataFrame, cal_slice: list[str], hs300_map: dict[str, float]) -> dict[str, Any]:
    T = len(cal_slice)
    if T == 0:
        return {"slot_n": 0, "slot_80x": 1.0, "slot_120x": 1.0, "mdd80%": 0.0, "hs300_x": 1.0, "net_ex300_x": 0.0, "geo_ex300_x": 1.0, "taken": []}
    d2i = {d: i for i, d in enumerate(cal_slice)}
    lo_d, hi_d = cal_slice[0], cal_slice[-1]
    sub = df_t[(df_t["buy_date"] >= lo_d) & (df_t["buy_date"] <= hi_d)].copy()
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

    nav80 = np.cumprod(dm80)
    nav120 = np.cumprod(dm120)
    peak = np.maximum.accumulate(np.concatenate(([1.0], nav80)))[1:]
    mdd80 = float(np.min(nav80 / peak - 1.0) * 100.0) if T else 0.0
    hs_x = float(np.prod([1.0 + float(hs300_map.get(d, 0.0)) for d in cal_slice]))
    s80, s120 = float(nav80[-1]), float(nav120[-1])
    return {
        "slot_n": len(taken), "slot_80x": round(s80, 4), "slot_120x": round(s120, 4),
        "mdd80%": round(mdd80, 2), "hs300_x": round(hs_x, 4),
        "net_ex300_x": round(s80 - hs_x, 4), "geo_ex300_x": round(s80 / hs_x if hs_x > 0 else s80, 4),
        "taken": taken,
    }


def calc_d15_split_metrics(
    df_fills: pd.DataFrame, miss_cnt_by_dt: dict[str, int],
    cal_all: list[str], hs300_map: dict[str, float],
    lo: str, hi: str,
) -> dict[str, Any]:
    cal_sp = [d for d in cal_all if lo <= d <= hi]
    miss_n = sum(v for d, v in miss_cnt_by_dt.items() if lo <= d <= hi)
    sub = df_fills[(df_fills["buy_date"] >= lo) & (df_fills["buy_date"] <= hi)].copy() if not df_fills.empty else pd.DataFrame()
    n = len(sub)
    if n == 0:
        return {
            "n": 0, "miss_zt": miss_n, "miss_zt%": round(100.0 if miss_n > 0 else 0.0, 1),
            "wr%": np.nan, "avg80%": np.nan, "plr": np.nan, "bl7%": np.nan,
            "dew_days": 0, "dew_80x": 1.0, "dew_120x": 1.0, "dew_noTop5C_80x": 1.0,
            "slot_n": 0, "slot_80x": 1.0, "slot_120x": 1.0, "mdd80%": 0.0,
            "hs300_x": round(float(np.prod([1.0 + hs300_map.get(d, 0.0) for d in cal_sp])) if cal_sp else 1.0, 4),
            "net_ex300_x": 0.0, "stripTop1_80x": 1.0,
        }
    r80 = sub["net_ret_080"].to_numpy(float)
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
        k_t1 = (str(top1["buy_date"]), str(top1["code6"]))
        m_keep = ~((sub["buy_date"] == k_t1[0]) & (sub["code6"] == k_t1[1]))
        st1 = _sim_1slot_slice(sub[m_keep], cal_sp, hs300_map)["slot_80x"]
    else:
        st1 = 1.0
    return {
        "n": int(n), "miss_zt": int(miss_n), "miss_zt%": round(miss_n / max(1, n + miss_n) * 100.0, 1),
        "wr%": round(float((r80 > 0).mean() * 100.0), 1), "avg80%": round(float(r80.mean() * 100.0), 2),
        "plr": round(plr, 2), "bl7%": round(float((r80 < -0.07).mean() * 100.0), 1),
        "dew_days": int(len(grp)), "dew_80x": round(dew80, 4), "dew_120x": round(dew120, 4),
        "dew_noTop5C_80x": round(dew_nt5, 4),
        "slot_n": sl["slot_n"], "slot_80x": sl["slot_80x"], "slot_120x": sl["slot_120x"],
        "mdd80%": sl["mdd80%"], "hs300_x": sl["hs300_x"], "net_ex300_x": sl["net_ex300_x"],
        "stripTop1_80x": round(st1, 4),
    }

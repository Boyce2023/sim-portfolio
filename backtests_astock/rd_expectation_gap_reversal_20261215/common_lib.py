#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""common_lib.py — Strict-PIT helpers, causal 4-index abnormal space, Simple2/D1-D3 sim & D15 eval."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
FEE_RT = 0.0080


def load_indices_and_csi300() -> tuple[dict[str, dict[str, float]], dict[str, str], dict[str, float]]:
    """Load 4 benchmark indices + CSI300 from s44_index_klines_cache.json."""
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    bench_map = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}
    bms = {p2: {str(d)[:10]: float(v) for d, v in raw[sym].items()} for p2, sym in bench_map.items()}
    c3 = {str(d)[:10]: float(v) for d, v in raw["sh000300"].items()}
    dts = sorted(c3.keys())
    d2prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    c3_ret = {dts[i]: (c3[dts[i]] / c3[dts[i - 1]] - 1.0) for i in range(1, len(dts)) if c3[dts[i - 1]] > 0}
    bms["sh000300"] = c3
    return bms, d2prev, c3_ret


def calc_zt_dt_px_arr(pre_close: np.ndarray, is_20cm: np.ndarray, is_st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Decimal ROUND_HALF_UP equivalent for positive A-share prices."""
    pc = np.round(pre_close.astype(np.float64), 4)
    up = np.where(is_st, 105.0, np.where(is_20cm, 120.0, 110.0))
    dn = np.where(is_st, 95.0, np.where(is_20cm, 80.0, 90.0))
    zt = np.floor(pc * up + 0.5000001) / 100.0
    dt = np.floor(pc * dn + 0.5000001) / 100.0
    return zt, dt


def calc_causal_abn_series(
    ac: np.ndarray,
    ld: np.ndarray,
    mi: np.ndarray,
    imap_arr: np.ndarray,
    calc_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact replica of s44_rules_engine._calc_abn_and_px93_from_arrays over every bar t."""
    n = len(ac)
    sp10_arr = np.full(n, np.nan, dtype=np.float64)
    sp30_arr = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return sp10_arr, sp30_arr
    chain = np.ones(n, dtype=np.float64)
    for t in range(1, n):
        vc, vp = imap_arr[mi[t]], imap_arr[mi[t] - 1]
        chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]
    f10 = f30 = 0
    for t in range(1, n):
        at = float(ac[t])
        if ld[t] <= 5.0 or at <= 0.0 or ac[t - 1] <= 0.0:
            f10 = f30 = t
            continue
        if mi[t] - mi[t - 1] > 1:
            if t - 1 > f10:
                f10 = t - 1
            if t - 1 > f30:
                f30 = t - 1
        ct = float(chain[t])
        need_sp = bool(calc_mask[t])

        lo10 = f10 if f10 > t - 10 else t - 10
        trig10_t = False
        sp10 = 100.0
        if lo10 <= t - 1:
            if need_sp or at >= 1.45 * float(np.min(ac[lo10:t])):
                v10 = max((at / float(ac[b]) - ct / float(chain[b])) * 100.0 for b in range(lo10, t))
                if v10 >= 100.0:
                    trig10_t = True
                    sp10 = 100.0 - v10
                elif need_sp:
                    ln10 = f10 if f10 > t - 9 else t - 9
                    sp10 = min((float(ac[b]) / at * (1.0 + ct / float(chain[b])) - 1.0) * 100.0 for b in range(ln10, t + 1))
        if trig10_t:
            f10 = t
        if need_sp:
            sp10_arr[t] = sp10

        lo30 = f30 if f30 > t - 30 else t - 30
        trig30_t = False
        sp30 = 200.0
        if lo30 <= t - 1:
            if need_sp or at >= 2.25 * float(np.min(ac[lo30:t])):
                v30 = max((at / float(ac[b]) - ct / float(chain[b])) * 100.0 for b in range(lo30, t))
                if v30 >= 200.0:
                    trig30_t = True
                    sp30 = 200.0 - v30
                elif need_sp:
                    ln30 = f30 if f30 > t - 29 else t - 29
                    sp30 = min((float(ac[b]) / at * (2.0 + ct / float(chain[b])) - 1.0) * 100.0 for b in range(ln30, t + 1))
        if trig30_t:
            f30 = t
        if need_sp:
            sp30_arr[t] = sp30
    return sp10_arr, sp30_arr


def _defer_sell_close(
    k: int, n: int, amt: np.ndarray, op: np.ndarray, cl: np.ndarray,
    dt_px: np.ndarray, is_dt: np.ndarray, is_yz: np.ndarray, ao: np.ndarray, ac: np.ndarray,
) -> tuple[int, float, int]:
    """Sell at close[k] if sellable; if limit-down or yizi-dt or invalid, defer to next sellable open."""
    k = min(max(0, k), n - 1)
    if (not bool(is_yz[k] and is_dt[k])) and (not bool(is_dt[k])) and amt[k] > 0 and cl[k] > dt_px[k] + 0.005:
        return k, float(ac[k]), 1500
    if k >= n - 1:
        return n - 1, float(ac[n - 1]), 1500
    kd = k + 1 if (bool(is_dt[k]) and not bool(is_yz[k] and is_dt[k])) else k
    while kd < n - 1 and (bool(is_yz[kd] and is_dt[kd]) or amt[kd] <= 0 or op[kd] <= dt_px[kd] + 0.005):
        kd += 1
    if not bool(is_yz[kd] and is_dt[kd]) and amt[kd] > 0 and op[kd] > dt_px[kd] + 0.005:
        return kd, float(ao[kd]), 925
    return kd, float(ac[kd]), 1500


def _defer_sell_open(
    k: int, n: int, amt: np.ndarray, op: np.ndarray, dt_px: np.ndarray,
    is_dt: np.ndarray, is_yz: np.ndarray, ao: np.ndarray, ac: np.ndarray,
) -> tuple[int, float]:
    """Sell at open[k] if open > dt_px + 0.005 and not yizi-dt; else defer to next sellable open."""
    kd = min(max(0, k), n - 1)
    while kd < n - 1 and (bool(is_yz[kd] and is_dt[kd]) or amt[kd] <= 0 or op[kd] <= dt_px[kd] + 0.005):
        kd += 1
    px = float(ao[kd]) if ao[kd] > 0 else float(ac[kd])
    return kd, px


def sim_trade_paths(
    i: int, n: int, dts: list[str], amt: np.ndarray, op: np.ndarray, cl: np.ndarray,
    dt_px: np.ndarray, is_zt: np.ndarray, is_dt: np.ndarray, is_yz: np.ndarray,
    ao: np.ndarray, ac: np.ndarray, fee_rt: float = FEE_RT,
) -> dict[str, Any]:
    """Compute Simple2 (80bps), D1/D2/D3 (80bps), and held-from-T-1 exit paths."""
    buy_adj = float(ao[i])
    # Simple2: if T0 closes ZT, ride consecutive ZT chain; else T0+1 close (all with DT deferral)
    if bool(is_zt[i]):
        k = i + 1
        while k < n - 1 and bool(is_zt[k]) and not bool(is_yz[k] and is_dt[k]):
            k += 1
        ex_k, ex_adj, ex_hh = _defer_sell_close(k, n, amt, op, cl, dt_px, is_dt, is_yz, ao, ac)
    else:
        ex_k, ex_adj, ex_hh = _defer_sell_close(min(i + 1, n - 1), n, amt, op, cl, dt_px, is_dt, is_yz, ao, ac)
    s2_ret = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0

    # D1, D2, D3 cumulative net returns from T0 open (80bps, DT deferred)
    _, d1_adj, _ = _defer_sell_close(i + 1, n, amt, op, cl, dt_px, is_dt, is_yz, ao, ac)
    d1_ret = (d1_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    if i + 2 < n:
        _, d2_adj, _ = _defer_sell_close(i + 2, n, amt, op, cl, dt_px, is_dt, is_yz, ao, ac)
        d2_ret = (d2_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    else:
        d2_ret = np.nan
    if i + 3 < n:
        _, d3_adj, _ = _defer_sell_close(i + 3, n, amt, op, cl, dt_px, is_dt, is_yz, ao, ac)
        d3_ret = (d3_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    else:
        d3_ret = np.nan

    # Held-from-T-1 sell comparison (anchor = ac[i-1], gross move from T-1 close)
    prev_ac = float(ac[i - 1])
    _, cut0925_adj = _defer_sell_open(i, n, amt, op, dt_px, is_dt, is_yz, ao, ac)
    _, hold_t0c_adj, _ = _defer_sell_close(i, n, amt, op, cl, dt_px, is_dt, is_yz, ao, ac)
    hold_s2_adj = ex_adj  # ride ZT if T0 seals, else T0 close? Wait: compute BOTH T0_close and T0_ZT_ride!
    if bool(is_zt[i]):
        k_r = i + 1
        while k_r < n - 1 and bool(is_zt[k_r]) and not bool(is_yz[k_r] and is_dt[k_r]):
            k_r += 1
        _, hold_ride_adj, _ = _defer_sell_close(k_r, n, amt, op, cl, dt_px, is_dt, is_yz, ao, ac)
    else:
        hold_ride_adj = hold_t0c_adj

    return {
        "exit_date": dts[ex_k], "exit_hhmm": ex_hh,
        "s2_ret": float(s2_ret), "d1_ret": float(d1_ret), "d2_ret": float(d2_ret), "d3_ret": float(d3_ret),
        "held_cut0925_ret": float(cut0925_adj / prev_ac - 1.0) if prev_ac > 0 else np.nan,
        "held_t0c_ret": float(hold_t0c_adj / prev_ac - 1.0) if prev_ac > 0 else np.nan,
        "held_ride_ret": float(hold_ride_adj / prev_ac - 1.0) if prev_ac > 0 else np.nan,
        "t0_can_sell_0925": bool((not bool(is_yz[i] and is_dt[i])) and op[i] > dt_px[i] + 0.005),
    }


def d15_eval_slice(
    df: pd.DataFrame, c300: dict[str, float], d2prev: dict[str, str],
    lo_dt: str, hi_dt: str, ret_col: str = "s2_ret", rank_col: str = "t1_amt_yi",
) -> dict[str, Any]:
    """Full D15 four checks + D0 CSI300 strip + top-5 crowding strip."""
    if df.empty:
        return {"n_raw": 0, "days": 0}
    r_raw = df[ret_col].to_numpy(np.float64) * 100.0
    g_day = df.groupby("buy_date")[ret_col].mean() * 100.0
    top1 = df.sort_values(["buy_date", rank_col], ascending=[True, False]).drop_duplicates("buy_date", keep="first")
    taken, cur_ed = [], ""
    for r in top1.itertuples(index=False):
        if not cur_ed or r.buy_date > cur_ed:
            taken.append(r)
            cur_ed = str(r.exit_date)[:10]
    tdf = pd.DataFrame(taken)
    rs = tdf[ret_col].to_numpy(np.float64) * 100.0
    nav = float(np.prod(1.0 + rs / 100.0))
    dts = sorted(d for d in c300 if lo_dt <= d <= hi_dt)
    p0 = d2prev.get(dts[0], dts[0]) if dts else ""
    c3 = (c300[dts[-1]] / c300[p0]) if (len(dts) >= 2 and p0 in c300 and c300[p0] > 0) else 1.0
    w, l = r_raw[r_raw > 0], r_raw[r_raw <= 0]
    plr_raw = float(w.mean() / abs(l.mean())) if len(w) and len(l) else (99.0 if len(w) else 0.0)
    ws, ls = rs[rs > 0], rs[rs <= 0]
    plr_slot = float(ws.mean() / abs(ls.mean())) if len(ws) and len(ls) else (99.0 if len(ws) else 0.0)
    eq = np.cumprod(1.0 + rs / 100.0)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0) if len(eq) else 0.0

    # Crash strip (T-1 CSI300 > -1.5%) and Top-5 crowding strip
    sub_ind = df[df["t1_c3_ret"] > -0.015]
    ind_dew = float(sub_ind.groupby("buy_date")[ret_col].mean().mean() * 100.0) if not sub_ind.empty else np.nan
    sub_t0_ind = df[df["t0_c3_ret"] > -0.015]
    t0_ind_dew = float(sub_t0_ind.groupby("buy_date")[ret_col].mean().mean() * 100.0) if not sub_t0_ind.empty else np.nan
    top5_dts = set(df["buy_date"].value_counts().head(5).index)
    sub_x5 = df[~df["buy_date"].isin(top5_dts)]
    x5_dew = float(sub_x5.groupby("buy_date")[ret_col].mean().mean() * 100.0) if not sub_x5.empty else np.nan

    return {
        "n_raw": int(len(df)), "days": int(len(g_day)),
        "raw_avg%": round(float(r_raw.mean()), 2),
        "raw_wr%": round(float((r_raw > 0).mean() * 100.0), 1),
        "raw_plr": round(plr_raw, 2),
        "dew_avg%": round(float(g_day.mean()), 2),
        "dew_wr%": round(float((g_day > 0).mean() * 100.0), 1),
        "bl7%": round(float((r_raw <= -7.0).mean() * 100.0), 1),
        "seal_t0%": round(float(df["t0_is_zt"].mean() * 100.0), 1),
        "intra_t0%": round(float(df["t0_intra_ret"].mean() * 100.0), 2),
        "intra_wr%": round(float((df["t0_intra_ret"] > 0).mean() * 100.0), 1),
        "d1_avg%": round(float(np.nanmean(df["d1_ret"])) * 100.0, 2) if df["d1_ret"].notna().any() else np.nan,
        "d2_avg%": round(float(np.nanmean(df["d2_ret"])) * 100.0, 2) if df["d2_ret"].notna().any() else np.nan,
        "d3_avg%": round(float(np.nanmean(df["d3_ret"])) * 100.0, 2) if df["d3_ret"].notna().any() else np.nan,
        "indep_dew%": round(ind_dew, 2) if np.isfinite(ind_dew) else np.nan,
        "t0_indep_dew%": round(t0_ind_dew, 2) if np.isfinite(t0_ind_dew) else np.nan,
        "ex_top5_dew%": round(x5_dew, 2) if np.isfinite(x5_dew) else np.nan,
        "n_slot": int(len(tdf)),
        "slot_wr%": round(float((rs > 0).mean() * 100.0), 1),
        "slot_plr": round(plr_slot, 2),
        "slot_avg%": round(float(rs.mean()), 2),
        "nav80x": round(nav, 3), "mdd80%": round(mdd, 2),
        "c300x": round(c3, 3), "ex300x": round(nav / max(c3, 1e-6), 3),
        "ex300_pp": round((nav - c3) * 100.0, 2),
    }

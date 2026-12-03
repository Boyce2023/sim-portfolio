#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_fangong2_pk.py
《反攻 2 号》（大爆发后首分歧 -> 次日 T+1 09:25 早盘低开进场）
10年双盲验证 + 7大标的池对照 + Top1/Top3 + V23.0占仓审计 + Pos6B与替代PK实测。

仅写入专属目录：sim-portfolio/backtests_astock/rd_fangong2_t1_lowopen_20261202/
永久禁令：零 yfinance（D12），只读上游数据，SQLite 强制 ?mode=ro，零未来函数。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance is permanently forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_fangong2_t1_lowopen_20261202"
V23_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"
TRACKA_DIR = SIM / "backtests_astock/rd_burst_div_tclose_20261202/trackA_tclose_engine"
FANGONG_DIR = SIM / "backtests_astock/v22_fangong_scorecard_20261201"
DMP_PARQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet"
TRD_DAYS_YEAR = 242.0

for _p in (str(TRACKA_DIR), str(FANGONG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pit_10y_loader as p10  # noqa: E402
import _v22_fangong_bridge as br  # noqa: E402

PERIODS_10Y = [
    ("ALL_10Y", "2016-01-01", "2026-12-01", False),
    ("PRE_16_20", "2016-01-01", "2020-12-31", False),
    ("IS_21_23", "2021-01-01", "2023-12-31", False),
    ("OOS_FULL", "2024-01-01", "2026-12-01", False),
    ("OOS_ex924", "2024-01-01", "2026-12-01", True),
    ("REC_25_26", "2025-01-01", "2026-12-01", False),
]


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def detect_burst_div(ew_ret: np.ndarray, up_r: np.ndarray, zt: np.ndarray, dt_tot: np.ndarray,
                     ew_idx: np.ndarray, ew_ma10: np.ndarray, dates: np.ndarray,
                     b_ew: float, b_up: float, b_zt: int, d_up: float = 0.42,
                     max_lag: int = 3, cooldown: int = 3) -> list[tuple[int, int]]:
    T = len(dates)
    b_m = (ew_ret >= b_ew) & (up_r >= b_up) & (zt >= b_zt)
    d_m = (up_r < d_up) & (ew_ret < 0.0)
    clean = (ew_idx > ew_ma10) & (dt_tot < 20)
    evs: list[tuple[int, int]] = []
    i, last_d = 0, -999
    while i < T:
        if b_m[i]:
            j, found = i, None
            while j < T:
                adv = False
                for k in range(1, max_lag + 1):
                    if j + k >= T:
                        break
                    if b_m[j + k]:
                        j = j + k
                        adv = True
                        break
                    if d_m[j + k]:
                        found = j + k
                        break
                if found is not None or not adv:
                    break
            if found is not None and (found - last_d >= cooldown):
                if clean[found] and "2016-01-01" <= str(dates[found]) <= "2026-12-01":
                    evs.append((j, found))
                last_d = found
                i = found + 1
                continue
        i += 1
    return evs


def build_targeted_veto_t1(d: dict[str, Any], target_tis: list[int]) -> np.ndarray:
    """Strictly causal PIT CNINFO + reg/tox veto known <= T+1 09:25:00."""
    T, N, dates = d["T"], d["N"], d["dates"]
    veto = np.zeros((T, N), dtype=bool)
    valid_tis = sorted({int(t) for t in target_tis if t + 1 < T and str(dates[t + 1]) >= "2020-09-12"})
    if not valid_tis:
        return veto
    d_m90 = {str(dates[t + 1]): (pd.Timestamp(str(dates[t + 1])) - pd.Timedelta(days=90)).strftime("%Y-%m-%d") for t in valid_tis}
    d_m10 = {str(dates[t + 1]): (pd.Timestamp(str(dates[t + 1])) - pd.Timedelta(days=10)).strftime("%Y-%m-%d") for t in valid_tis}
    for j, c6 in enumerate(d["codes"]):
        for mp, win_d in ((d["tox_dt_by_code"], d_m90), (d["reg_dt_by_code"], d_m10)):
            if c6 in mp:
                arr = mp[c6]
                for ti_t in valid_tis:
                    ds_curr = str(dates[ti_t + 1])
                    if np.searchsorted(arr, ds_curr + " 09:25:00", side="right") > np.searchsorted(arr, win_d[ds_curr], side="left"):
                        veto[ti_t, j] = True
    return veto


def sim_t1_open_exit(d: dict[str, Any], ti: int, j: int, emode: str) -> tuple[float, int, str]:
    """T+1 09:25 buy (adj_open[T+1]); strict T+1 settlement (sell >= T+2) + 0.30% TP buffer + limit-down defer."""
    T = d["T"]
    t1 = ti + 1
    if t1 + 1 >= T:
        return np.nan, -1, "NO_T2"
    ao, ah, ac = d["adj_open"], d["adj_high"], d["adj_close"]
    oraw, dt_px = d["open_raw"], d["dt_px"]
    ht, is_zt, is_ldt = d["has_trade"], d["is_zt"], d["is_locked_dt"]
    ma5 = d["ma5"]
    p_in = float(ao[t1, j])
    if not (p_in > 0 and np.isfinite(p_in)):
        return np.nan, -1, "BAD_IN"

    def _first_sell_close(start_off: int, tag: str) -> tuple[float, int, str]:
        for r in range(start_off, 25):
            tr = ti + r
            if tr >= T:
                break
            if ht[tr, j] and (not is_ldt[tr, j]) and np.isfinite(ac[tr, j]) and ac[tr, j] > 0:
                rs = tag if r == start_off else f"{tag}_DT_DEFER_T{r}"
                return float(ac[tr, j] / p_in - 1.0), tr, rs
        return np.nan, -1, "SUSP_END"

    if emode == "E1_T2_OPEN":
        for r in range(2, 25):
            tr = ti + r
            if tr >= T:
                break
            if ht[tr, j] and np.isfinite(ao[tr, j]) and ao[tr, j] > 0 and np.isfinite(dt_px[tr, j]) and (oraw[tr, j] > dt_px[tr, j] + 0.005):
                return float(ao[tr, j] / p_in - 1.0), tr, ("E1_T2_OPEN" if r == 2 else f"E1_DEFER_T{r}")
        return np.nan, -1, "SUSP_END"
    if emode == "E2_T2_CLOSE":
        return _first_sell_close(2, "E2_T2_CLOSE")
    if emode.startswith("E3_TP"):
        tp = float(emode.split("_")[1][2:]) / 100.0
        t2 = ti + 2
        tgt = p_in * (1.0 + tp)
        if t2 < T and ht[t2, j]:
            if is_zt[t2, j]:
                for r in range(2, 25):
                    tr = ti + r
                    if tr >= T:
                        break
                    if ht[tr, j] and (not is_zt[tr, j]) and (not is_ldt[tr, j]) and np.isfinite(ac[tr, j]):
                        return float(ac[tr, j] / p_in - 1.0), tr, f"E3_ZT_RIDE_T{r}"
            elif np.isfinite(ao[t2, j]) and ao[t2, j] >= tgt * 1.003:
                return float(ao[t2, j] / p_in - 1.0), t2, f"E3_TP{int(tp*100)}_GAP"
            elif np.isfinite(ah[t2, j]) and ah[t2, j] >= tgt * 1.003:
                return tp, t2, f"E3_TP{int(tp*100)}_INTRA"
        return _first_sell_close(2, "E3_T2_CLOSE_FALLBACK")
    if emode == "E4_H2_T3C":
        return _first_sell_close(3, "E4_H2_T3C")
    if emode == "E4_H3_T4C":
        return _first_sell_close(4, "E4_H3_T4C")
    if emode == "E4_H5_T6C":
        return _first_sell_close(6, "E4_H5_T6C")
    if emode == "E4_MA5":
        for r in range(2, 7):
            tr = ti + r
            if tr >= T:
                break
            if ht[tr, j] and np.isfinite(ma5[tr, j]) and ac[tr, j] < ma5[tr, j] and (not is_ldt[tr, j]):
                return float(ac[tr, j] / p_in - 1.0), tr, f"E4_MA5_BREAK_T{r}"
        return _first_sell_close(6, "E4_MA5_H5_CAP")
    raise ValueError(f"Unknown exit mode: {emode}")


def _calc_mdd(rets: np.ndarray) -> float:
    if len(rets) == 0:
        return 0.0
    r = np.clip(rets, -0.99, 10.0)
    cv = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    return float(np.max((pk - cv) / pk) * 100.0)


def _calc_top2_dd(dr: np.ndarray) -> tuple[float, float]:
    if len(dr) == 0:
        return 0.0, 0.0
    cv = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    dd = (pk - cv) / pk
    eps, i = [], 0
    while i < len(dd):
        if dd[i] > 1e-12:
            j = i
            while j < len(dd) and dd[j] > 1e-12:
                j += 1
            eps.append(float(np.max(dd[i:j]) * 100.0))
            i = j
        else:
            i += 1
    eps.sort(reverse=True)
    return round(eps[0], 2) if eps else 0.0, round(eps[1], 2) if len(eps) > 1 else 0.0


def eval_d15_10y(df: pd.DataFrame, d: dict[str, Any], bps: int = 30, topk: int = 3) -> dict[str, Any]:
    dates, csi300_c, T = d["dates"], d["csi300_c"], d["T"]
    d_ret_csi = np.zeros(T, dtype=np.float64)
    d_ret_csi[1:] = csi300_c[1:] / np.maximum(csi300_c[:-1], 1e-6) - 1.0
    cost = bps / 10000.0
    out: dict[str, Any] = {}

    for pn, lo, hi, ex924 in PERIODS_10Y:
        pm_d = (dates >= lo) & (dates <= hi)
        if ex924:
            pm_d &= ~((dates >= "2024-09-24") & (dates <= "2024-11-15"))
        csi_m = float(np.prod(1.0 + d_ret_csi[pm_d])) if pm_d.any() else 1.0
        if df.empty:
            out[pn] = {"days": 0, "csi300_mult": round(csi_m, 4)}
            continue
        sub = df[(df["t_date"] >= lo) & (df["t_date"] <= hi)].copy()
        if ex924:
            sub = sub[~((sub["t_date"] >= "2024-09-24") & (sub["t_date"] <= "2024-11-15"))]
        if sub.empty:
            out[pn] = {"days": 0, "csi300_mult": round(csi_m, 4)}
            continue

        sub = sub.sort_values(["ti", "rk"], ascending=[True, False]).groupby("ti").head(topk).copy()
        sub["net"] = (1.0 + sub["gross"]) * (1.0 - cost) - 1.0

        # Date-EW and 1-Slot Sequential (Top-K basket & Top-1 single stock)
        ew_g = sub.groupby("ti")["gross"].mean().sort_index().to_numpy(float)
        ew_n = sub.groupby("ti")["net"].mean().sort_index().to_numpy(float)
        s1_n, b1_n = [], []
        free_s1, free_b1 = -1, -1
        for ti_d, grp in sub.groupby("ti", sort=True):
            t1_entry = int(ti_d) + 1
            if t1_entry >= free_s1:
                s1_n.append(float(grp.iloc[0]["net"]))
                free_s1 = int(grp.iloc[0]["ex_ti"]) + 1
            if t1_entry >= free_b1:
                b1_n.append(float(grp["net"].mean()))
                free_b1 = int(grp["ex_ti"].max()) + 1

        s1_a = np.asarray(s1_n, dtype=float)
        b1_a = np.asarray(b1_n, dtype=float)
        tr_n = sub["net"].to_numpy(float)

        def _plr(a: np.ndarray) -> float:
            w = a > 0
            aw = float(a[w].mean()) if w.any() else 0.0
            al = float(-a[~w].mean()) if (~w).any() else 0.0
            return round(aw / al, 2) if al > 1e-9 else (99.0 if aw > 0 else 0.0)

        ew_mult = float(np.prod(1.0 + ew_n))
        ew_ex3 = float(np.prod(1.0 + np.sort(ew_n)[:-3])) if len(ew_n) > 3 else 1.0
        b1_mult = float(np.prod(1.0 + b1_a))
        b1_ex3 = float(np.prod(1.0 + np.sort(b1_a)[:-3])) if len(b1_a) > 3 else 1.0
        s1_mult = float(np.prod(1.0 + s1_a))
        s1_ex3 = float(np.prod(1.0 + np.sort(s1_a)[:-3])) if len(s1_a) > 3 else 1.0

        out[pn] = {
            "days": int(len(ew_n)),
            "trades": int(len(tr_n)),
            "gross_mean_pct": round(float(ew_g.mean()) * 100.0, 2),
            "net_mean_pct": round(float(ew_n.mean()) * 100.0, 2),
            "trade_net_mean_pct": round(float(tr_n.mean()) * 100.0, 2),
            "day_wr_pct": round(float((ew_n > 0).mean()) * 100.0, 1),
            "trade_wr_pct": round(float((tr_n > 0).mean()) * 100.0, 1),
            "day_plr": _plr(ew_n),
            "ew_mult": round(ew_mult, 4),
            "ew_ex3_mult": round(ew_ex3, 4),
            "ew_mdd_pct": round(_calc_mdd(ew_n), 2),
            "ew_excess_csi300_pp": round((ew_mult - csi_m) * 100.0, 2),
            "b1_days": int(len(b1_a)),
            "b1_mult": round(b1_mult, 4),
            "b1_ex3_mult": round(b1_ex3, 4),
            "b1_mdd_pct": round(_calc_mdd(b1_a), 2),
            "s1_n": int(len(s1_a)),
            "s1_mult": round(s1_mult, 4),
            "s1_ex3_mult": round(s1_ex3, 4),
            "s1_excess_csi300_pp": round((s1_mult - csi_m) * 100.0, 2),
            "csi300_mult": round(csi_m, 4),
        }
    return out


def collect_pool_candidates(
    d: dict[str, Any],
    evs: list[tuple[int, int]],
    veto_t1: np.ndarray,
    pool_name: str,
    emode: str = "E3_TP7_ZTR",
    gap_lo: float = -0.07,
    gap_hi: float = -0.015,
    use_scorecard: bool = True,
    min_sc: int = 3,
    fmv_thr: float = 45.0,
    bm5_thr: float = 0.015,
    gap_sc: float = -0.025,
    clv_thr: float = 0.45,
) -> pd.DataFrame:
    dates, T, N = d["dates"], d["T"], d["N"]
    ht, is_st, dl = d["has_trade"], d["is_st"], d["days_listed"]
    cr, oraw, ao, ac = d["close_raw"], d["open_raw"], d["adj_open"], d["adj_close"]
    amt, r1, is_zt, is_dt, is_ow_zt = d["amt"], d["ret1"], d["is_zt"], d["is_dt"], d["is_one_word_zt"]
    is_20, pos60, ma5, clv, fmv = d["is_20_mat"], d["pos60"], d["ma5"], d["clv"], d["float_mv"]
    dt_px, r3 = d["dt_px"], d["r3"]

    zt_123 = (
        np.vstack([np.zeros((1, N), dtype=bool), is_zt[:-1]])
        | np.vstack([np.zeros((2, N), dtype=bool), is_zt[:-2]])
        | np.vstack([np.zeros((3, N), dtype=bool), is_zt[:-3]])
    )
    ow_123 = (
        np.vstack([np.zeros((1, N), dtype=bool), is_ow_zt[:-1]])
        | np.vstack([np.zeros((2, N), dtype=bool), is_ow_zt[:-2]])
        | np.vstack([np.zeros((3, N), dtype=bool), is_ow_zt[:-3]])
    )
    r3_pre = np.vstack([np.full((1, N), np.nan, dtype=np.float32), r3[:-1]])

    rows = []
    for bi, ti in evs:
        t1 = ti + 1
        if t1 + 1 >= T:
            continue
        t_ds, t1_ds = str(dates[ti]), str(dates[t1])
        base_t = ht[ti] & (~is_st[ti]) & (dl[ti] >= 20) & (cr[ti] >= 2.0) & (~is_dt[ti]) & (~veto_t1[ti])
        gap = ao[t1] / ac[ti] - 1.0
        not_one_dt = np.isfinite(dt_px[t1]) & (oraw[t1] > dt_px[t1] + 0.005)
        buy_t1 = ht[t1] & (~is_st[t1]) & (~is_ow_zt[t1]) & not_one_dt & np.isfinite(ao[t1]) & (ao[t1] > 0) & (gap >= gap_lo) & (gap <= gap_hi)
        pb_t = (r1[ti] >= -0.09) & (r1[ti] <= -0.01)

        if pool_name == "P1_10cm_ZT":
            pm = (~is_20[ti]) & zt_123[ti] & (~ow_123[ti]) & pb_t
        elif pool_name == "P2_20cm_ZT":
            pm = is_20[ti] & zt_123[ti] & (~ow_123[ti]) & pb_t
        elif pool_name == "P3_Big5e":
            pm = (amt[ti] >= 5e8) & (zt_123[ti] | (r3_pre[ti] >= 0.08)) & pb_t
        elif pool_name == "P4_StrongMix":
            pm = (zt_123[ti] | (r3_pre[ti] >= 0.08)) & (~ow_123[ti]) & pb_t & (amt[ti] >= 5e7)
        elif pool_name == "P5_MidNoZT_5_15":
            pm = (~zt_123[ti]) & (r3_pre[ti] >= 0.05) & (r3_pre[ti] <= 0.15) & pb_t & (amt[ti] >= 5e7)
        elif pool_name == "P6_MildNoZT_1_5":
            pm = (~zt_123[ti]) & (r3_pre[ti] >= 0.01) & (r3_pre[ti] < 0.05) & pb_t & (amt[ti] >= 5e7)
        elif pool_name == "P7_LowLag_pos40":
            pm = (pos60[ti] < 0.40) & (r3_pre[ti] < 0.05) & pb_t & (amt[ti] >= 5e7)
        else:
            raise ValueError(pool_name)

        for j in np.flatnonzero(base_t & buy_t1 & pm):
            bm5 = float(ac[ti, j] / ma5[ti, j] - 1.0) if (np.isfinite(ma5[ti, j]) and ma5[ti, j] > 0) else -1.0
            sc = (
                (2 if fmv[ti, j] <= fmv_thr else 0)
                + (2 if bm5 >= bm5_thr else (1 if bm5 >= 0.0 else 0))
                + (1 if gap[j] <= gap_sc else 0)
                + (1 if clv[ti, j] < clv_thr else 0)
            )
            if use_scorecard and sc < min_sc:
                continue
            g, ex_ti, ex_rs = sim_t1_open_exit(d, ti, int(j), emode)
            if not np.isfinite(g) or ex_ti < 0:
                continue
            tie = -0.001 * min(50.0, float(amt[ti, j] / 1e8)) - 0.0001 * float(gap[j])
            rows.append({
                "b_date": str(dates[bi]), "t_date": t_ds, "buy_date": t1_ds, "exit_date": str(dates[ex_ti]),
                "ti": int(ti), "bi_entry": int(t1), "ex_ti": int(ex_ti), "j": int(j),
                "code": str(d["codes"][j]), "ticker": str(d["tickers"][j]),
                "is_20": int(is_20[ti, j]), "score": int(sc), "rk": float(sc + tie) if use_scorecard else float(tie),
                "fmv_yi": round(float(fmv[ti, j]), 2), "amt_yi": round(float(amt[ti, j] / 1e8), 2),
                "r3_pre_pct": round(float(r3_pre[ti, j]) * 100.0, 2) if np.isfinite(r3_pre[ti, j]) else None,
                "ret_t_pct": round(float(r1[ti, j]) * 100.0, 2),
                "gap_t1_pct": round(float(gap[j]) * 100.0, 2),
                "bm5_pct": round(bm5 * 100.0, 2), "clv_t": round(float(clv[ti, j]), 3),
                "gross": float(g), "exit_reason": ex_rs,
            })
    return pd.DataFrame(rows)


def audit_v23_t1_0925_occupancy(d: dict[str, Any], evs: list[tuple[int, int]], v23_tr: pd.DataFrame,
                                cal5: list[str], d2i5: dict[str, int], intra_set: set[str],
                                waits_set: set[str]) -> dict[str, Any]:
    dates = d["dates"]
    evs_5y = [(b, t) for b, t in evs if "2021-11-16" <= str(dates[t]) < "2026-11-16"]
    trades_list = v23_tr.to_dict("records")
    counts = {"A_PURE_CASH": 0, "A_ROLL_0925": 0, "B_NEW_0925": 0, "B_NEW_INTRA": 0, "C_HOLDING": 0}
    trackb_t1455_busy = 0
    rows, b_conflicts = [], []
    for b_i, t_i in evs_5y:
        t_dt, t1_dt = str(dates[t_i]), str(dates[t_i + 1])
        i_t, i_1 = d2i5[t_dt], d2i5[t1_dt]
        # Track B T 14:55 busy comparison
        if any((tr["bi"] < i_t < tr["ei"]) or (tr["bi"] == i_t and tr["ei"] > i_t) or (tr["ei"] == i_t and tr["exit_hhmm"] >= 1455) for tr in trades_list):
            trackb_t1455_busy += 1
        hold_cross = [tr for tr in trades_list if tr["bi"] < i_1 and (tr["ei"] > i_1 or (tr["ei"] == i_1 and tr["exit_hhmm"] > 925))]
        roll_925 = [tr for tr in trades_list if tr["bi"] < i_1 and tr["ei"] == i_1 and tr["exit_hhmm"] <= 925]
        buys_t1 = [tr for tr in trades_list if tr["bi"] == i_1]
        t_eod_exit = [tr for tr in trades_list if tr["ei"] == i_1 - 1]
        if hold_cross:
            cls = "C_HOLDING"
            detail = f"{hold_cross[0]['strategy']}:{hold_cross[0]['code6']}({hold_cross[0]['buy_date']}->{hold_cross[0]['exit_date']}@{int(hold_cross[0]['exit_hhmm'])})"
        elif buys_t1:
            cls = "B_NEW_0925" if min(tr["buy_hhmm"] for tr in buys_t1) <= 930 else "B_NEW_INTRA"
            detail = "+".join(f"{tr['strategy']}:{tr['code6']}@{int(tr['buy_hhmm'])}({tr['net_ret']*100:+.2f}%)" for tr in buys_t1)
            for tr in buys_t1:
                b_conflicts.append({"t_date": t_dt, "t1_date": t1_dt, "strategy": tr["strategy"], "code6": tr["code6"],
                                    "buy_hhmm": int(tr["buy_hhmm"]), "exit_date": tr["exit_date"], "net_ret_pct": round(tr["net_ret"] * 100.0, 2)})
        elif roll_925:
            cls = "A_ROLL_0925"
            detail = f"ROLL0925({roll_925[0]['strategy']}:{roll_925[0]['code6']} {roll_925[0]['net_ret']*100:+.2f}%)"
        else:
            cls = "A_PURE_CASH"
            detail = f"T_EOD_EXIT({t_eod_exit[0]['strategy']})" if t_eod_exit else "PURE_CASH"
        counts[cls] += 1
        rows.append({
            "b_date": str(dates[b_i]), "t_date": t_dt, "t1_date": t1_dt,
            "v23_t1_0925_status": cls, "detail": detail,
            "t1_in_waits": t1_dt in waits_set, "t1_in_intra_pot": t1_dt in intra_set,
        })
    n5 = len(rows)
    return {
        "n_5y_clean": n5,
        "trackb_t1455_busy_n": trackb_t1455_busy,
        "trackb_t1455_busy_pct": round(trackb_t1455_busy / max(1, n5) * 100.0, 1),
        "counts": counts,
        "status_a_total": counts["A_PURE_CASH"] + counts["A_ROLL_0925"],
        "status_a_pct": round((counts["A_PURE_CASH"] + counts["A_ROLL_0925"]) / max(1, n5) * 100.0, 1),
        "status_b_total": counts["B_NEW_0925"] + counts["B_NEW_INTRA"],
        "status_b_pct": round((counts["B_NEW_0925"] + counts["B_NEW_INTRA"]) / max(1, n5) * 100.0, 1),
        "status_c_pct": round(counts["C_HOLDING"] / max(1, n5) * 100.0, 1),
        "status_b_conflicts": b_conflicts,
        "days": rows,
    }


def build_fg2_v23_pool_df(d: dict[str, Any], cand_df: pd.DataFrame, cal5: list[str], d2i5: dict[str, int],
                          name_map: dict[str, str], rt_bps: int = 30, topk: int = 3, tp: float = 0.07) -> pd.DataFrame:
    if cand_df.empty:
        return pd.DataFrame()
    dates, T = d["dates"], d["T"]
    ht, ao, ah, ac = d["has_trade"], d["adj_open"], d["adj_high"], d["adj_close"]
    is_zt, is_ldt = d["is_zt"], d["is_locked_dt"]
    c_buy = max(0.0, rt_bps / 20000.0 - 0.00025)
    c_sell = rt_bps / 20000.0 + 0.00025
    T5 = len(cal5)
    sub = cand_df.sort_values(["ti", "rk"], ascending=[True, False]).groupby("ti").head(topk)

    rows = []
    for t1_ds, grp in sub.groupby("buy_date", sort=True):
        if t1_ds not in d2i5 or d2i5[t1_ds] >= T5 - 1:
            continue
        bi_nf = int(grp.iloc[0]["bi_entry"])
        legs = []
        for r in grp.itertuples(index=False):
            jj = int(r.j)
            p_in = float(ao[bi_nf, jj])
            ei_nf, ex_hhmm, ex_px_ov, reason = None, 1500, None, "T2_CLOSE"
            t2_nf = bi_nf + 1
            if t2_nf < T and str(dates[t2_nf]) in d2i5:
                tgt = p_in * (1.0 + tp)
                if ht[t2_nf, jj] and is_zt[t2_nf, jj]:
                    for off in range(1, 25):
                        tr = bi_nf + off
                        if tr >= T or str(dates[tr]) not in d2i5:
                            break
                        if ht[tr, jj] and (not is_zt[tr, jj]) and (not is_ldt[tr, jj]) and np.isfinite(ac[tr, jj]):
                            ei_nf, ex_hhmm, reason = tr, 1500, f"ZT_RIDE_T{off+1}"
                            break
                elif ht[t2_nf, jj] and np.isfinite(ao[t2_nf, jj]) and ao[t2_nf, jj] >= tgt * 1.003:
                    ei_nf, ex_hhmm, ex_px_ov, reason = t2_nf, 930, float(ao[t2_nf, jj]), "TP_GAP"
                elif ht[t2_nf, jj] and np.isfinite(ah[t2_nf, jj]) and ah[t2_nf, jj] >= tgt * 1.003:
                    ei_nf, ex_hhmm, ex_px_ov, reason = t2_nf, 1100, tgt, "TP_INTRA"
            if ei_nf is None:
                for off in range(1, 25):
                    tr = bi_nf + off
                    if tr >= T or str(dates[tr]) not in d2i5:
                        break
                    if ht[tr, jj] and (not is_ldt[tr, jj]) and np.isfinite(ac[tr, jj]):
                        ei_nf, ex_hhmm = tr, 1500
                        break
            if ei_nf is None:
                ei_nf = min(bi_nf + 1, d["d2i"][cal5[-1]])
            sh = (1.0 / (1.0 + c_buy)) / p_in
            prev_eq, segs_leg = 1.0, []
            for tc in range(bi_nf, ei_nf + 1):
                ci = d2i5[str(dates[tc])]
                if tc < ei_nf:
                    px_c = float(ac[tc, jj]) if (ht[tc, jj] and np.isfinite(ac[tc, jj])) else (prev_eq / sh)
                    eq_c = sh * px_c
                else:
                    px_ex = ex_px_ov if ex_px_ov is not None else (float(ac[tc, jj]) if (ht[tc, jj] and np.isfinite(ac[tc, jj])) else (prev_eq / sh))
                    eq_c = sh * px_ex * (1.0 - c_sell)
                segs_leg.append((ci, eq_c / prev_eq))
                prev_eq = eq_c
            c6 = str(d["codes"][jj])
            legs.append({"j_idx": jj, "code": c6, "name": str(name_map.get(c6, "?")), "ei": int(ei_nf),
                         "exit_date": str(dates[ei_nf]), "exit_hhmm": int(ex_hhmm), "net_ret": float(prev_eq - 1.0),
                         "exit_px_override": ex_px_ov, "segs": segs_leg, "reason": reason})
        k = len(legs)
        max_ei = max(lg["ei"] for lg in legs)
        max_eh = max(lg["exit_hhmm"] for lg in legs if lg["ei"] == max_ei)
        leg_curves = []
        for lg in legs:
            sm = {ci: m for ci, m in lg["segs"]}
            v, cv = 1.0 / k, {}
            for tc in range(bi_nf, max_ei + 1):
                ci = d2i5[str(dates[tc])]
                v *= sm.get(ci, 1.0)
                cv[ci] = v
            leg_curves.append(cv)
        segs_p, p_prev = [], 1.0
        for tc in range(bi_nf, max_ei + 1):
            ci = d2i5[str(dates[tc])]
            p_cur = sum(cv[ci] for cv in leg_curves)
            segs_p.append((ci, p_cur / p_prev))
            p_prev = p_cur
        rows.append({
            "t_date": str(grp.iloc[0]["t_date"]), "buy_date": str(t1_ds), "buy_hhmm": 925,
            "exit_date": str(dates[max_ei]), "exit_hhmm": int(max_eh),
            "code": "|".join(lg["code"] for lg in legs), "name": "|".join(lg["name"] for lg in legs),
            "score": float(grp.iloc[0]["score"]), "net_ret": float(p_prev - 1.0), "mtm_use": tuple(segs_p),
            "strategy": "fangong2", "tier": "fangong2", "is_untrig": False, "legs": legs,
        })
    return pd.DataFrame(rows)


def run_v23_integration(
    d: dict[str, Any],
    ctx_v23: dict[str, Any],
    pool_fg1: pd.DataFrame,
    fg2_df: pd.DataFrame,
    dr_base: np.ndarray,
    bench_df: pd.DataFrame,
    v22_fee_mode: str = "030",
    fg2_rt_bps: int = 30,
    mode: str = "POS6B",
    target_strat: str | None = None,
    allow_roll_0925: bool = True,
) -> dict[str, Any]:
    cal5 = ctx_v23["cal_5y"]
    d2i5 = ctx_v23["cal_idx"]
    T5 = len(cal5)
    cal_arr = np.array(cal5, dtype="<U10")
    dates = d["dates"]
    ht, ao, ac, oraw, dt_px = d["has_trade"], d["adj_open"], d["adj_close"], d["open_raw"], d["dt_px"]
    c_buy = max(0.0, fg2_rt_bps / 20000.0 - 0.00025)
    c_sell = fg2_rt_bps / 20000.0 + 0.00025
    fg1_fee = {"030": 0.0030, "050": 0.0050, "080": 0.0080}[v22_fee_mode]

    by_dt_b = ctx_v23["pool_cache"][v22_fee_mode]["by_dt_b"]
    by_dt_e = ctx_v23["pool_cache"][v22_fee_mode]["by_dt_e"]
    by_dt_j1 = {dt: grp.to_dict("records") for dt, grp in pool_fg1.groupby("buy_date", sort=False)} if not pool_fg1.empty else {}
    by_dt_j2 = {dt: grp.to_dict("records") for dt, grp in fg2_df.groupby("buy_date", sort=False)} if not fg2_df.empty else {}

    taken, waits, swaps = [], [], []
    cur_hold, cur_ed, cur_eh = None, "", 0

    for dt in cal5:
        grp_b = list(by_dt_b.get(dt, []))
        grp_e = list(by_dt_e.get(dt, []))
        grp_j1 = list(by_dt_j1.get(dt, []))
        grp_j2 = list(by_dt_j2.get(dt, []))

        if mode == "REPLACE_STRAT" and target_strat is not None:
            if target_strat == "4to5":
                grp_e = []
            else:
                grp_b = [r for r in grp_b if str(r.strategy) != target_strat]

        if cur_hold is not None and cur_hold.get("strategy") in ("jiushi", "fangong2") and dt > cur_hold["buy_date"] and (cur_ed > dt or (cur_ed == dt and cur_eh > 925)):
            pre_cand = None
            for r in grp_b:
                if mode == "BEFORE_STRAT" and cur_hold.get("strategy") == "fangong2" and str(r.strategy) == target_strat:
                    continue
                if (not bool(r.is_untrig)) or (str(r.tier) in {"3to4_S(>=102)", "high_S(>=96)"}):
                    pre_cand = r
                    break
            if pre_cand is None and grp_e and not (mode == "BEFORE_STRAT" and cur_hold.get("strategy") == "fangong2" and target_strat == "4to5"):
                pre_cand = grp_e[0]

            if pre_cand is not None:
                cr_bh = int(pre_cand.buy_hhmm)
                is_0925_k = (cr_bh == 925) or (str(pre_cand.tier) in {"3to4_S(>=102)", "high_S(>=96)"})
                eh_ex = 925 if is_0925_k else cr_bh
                nf_ti = d["d2i"][dt]
                nf_ti_v23 = ctx_v23["d2i"][dt]
                legs = cur_hold.get("legs")
                open_legs = [lg for lg in legs if (lg["exit_date"] > dt) or (lg["exit_date"] == dt and int(lg["exit_hhmm"]) > eh_ex)]
                if cur_hold["strategy"] == "jiushi":
                    can_sell_all = all(bool(ctx_v23["sellable_open"][nf_ti_v23, int(lg["j_idx"])]) for lg in open_legs)
                else:
                    can_sell_all = all(
                        bool(ht[nf_ti, int(lg["j_idx"])] and np.isfinite(ao[nf_ti, int(lg["j_idx"])]) and np.isfinite(dt_px[nf_ti, int(lg["j_idx"])]) and (oraw[nf_ti, int(lg["j_idx"])] > dt_px[nf_ti, int(lg["j_idx"])] + 0.005))
                        for lg in open_legs
                    )
                if can_sell_all:
                    if cur_hold["strategy"] == "jiushi":
                        bi_nf = ctx_v23["d2i"][cur_hold["buy_date"]]
                        new_legs = []
                        for lg in legs:
                            lc = dict(lg)
                            if (lc["exit_date"] > dt) or (lc["exit_date"] == dt and int(lc["exit_hhmm"]) > eh_ex):
                                jj = int(lc["j_idx"])
                                px_o = float(ctx_v23["ao"][nf_ti_v23, jj])
                                px_c = float(ctx_v23["ac"][nf_ti_v23, jj]) if ctx_v23["ht"][nf_ti_v23, jj] else px_o
                                lc["ei"], lc["exit_date"], lc["exit_hhmm"] = int(nf_ti_v23), dt, eh_ex
                                lc["exit_px_override"] = px_o if is_0925_k else min(px_o, px_c)
                            new_legs.append(lc)
                        nr_b, segs_b, _, _, _ = br._build_basket_mtm(ctx_v23, new_legs, bi_nf, fg1_fee)
                        cur_hold["net_ret"], cur_hold["mtm_use"] = nr_b, segs_b
                    else:
                        bi_nf = d["d2i"][cur_hold["buy_date"]]
                        k = len(legs)
                        leg_curves = []
                        for lg in legs:
                            jj = int(lg["j_idx"])
                            p_in = float(ao[bi_nf, jj])
                            sh = (1.0 / k) / (1.0 + c_buy) / p_in
                            ex_this = (lg["exit_date"] > dt) or (lg["exit_date"] == dt and int(lg["exit_hhmm"]) > eh_ex)
                            end_nf = nf_ti if ex_this else d["d2i"][lg["exit_date"]]
                            cv, v = {}, 1.0 / k
                            for tc in range(bi_nf, end_nf + 1):
                                ci = d2i5[str(dates[tc])]
                                if tc < end_nf:
                                    px_c = float(ac[tc, jj]) if (ht[tc, jj] and np.isfinite(ac[tc, jj])) else (v / sh)
                                    v_new = sh * px_c
                                elif ex_this:
                                    px_o = float(ao[tc, jj])
                                    px_c = float(ac[tc, jj]) if (ht[tc, jj] and np.isfinite(ac[tc, jj])) else px_o
                                    px_ex = px_o if is_0925_k else min(px_o, px_c)
                                    v_new = sh * px_ex * (1.0 - c_sell)
                                else:
                                    px_ex = lg["exit_px_override"] if lg["exit_px_override"] is not None else float(ac[tc, jj])
                                    v_new = sh * px_ex * (1.0 - c_sell)
                                cv[ci] = v_new
                                v = v_new
                            leg_curves.append((cv, v))
                        all_ci = sorted({ci for cv, _ in leg_curves for ci in cv})
                        segs_p, p_prev = [], 1.0
                        for ci in all_ci:
                            p_cur = sum(cv.get(ci, fv) for cv, fv in leg_curves)
                            segs_p.append((ci, p_cur / p_prev))
                            p_prev = p_cur
                        cur_hold["net_ret"], cur_hold["mtm_use"] = p_prev - 1.0, tuple(segs_p)
                    cur_hold["exit_date"], cur_hold["exit_hhmm"] = dt, eh_ex
                    cur_hold["preempted_by"] = f"{pre_cand.strategy}:{pre_cand.code}"
                    swaps.append({"date": dt, "sold": cur_hold["strategy"], "ret_pct": round(cur_hold["net_ret"] * 100.0, 2), "by": str(pre_cand.strategy)})
                    cur_ed, cur_eh, cur_hold = dt, (924 if is_0925_k else (cr_bh - 1)), None

        if mode == "BEFORE_STRAT" and target_strat is not None:
            if target_strat == "4to5":
                pre_b, post_b, pre_e, post_e = grp_b, [], [], grp_e
            else:
                tgt_prio = {"3to4": 1, "high": 2, "pry": 3, "2to3": 4, "1to2": 5, "20cm": 6}[target_strat]
                pre_b = [r for r in grp_b if int(r.prio) < tgt_prio or (int(r.prio) == tgt_prio and int(r.phase) == 0 and str(r.strategy) != target_strat)]
                post_b = [r for r in grp_b if r not in pre_b]
                pre_e, post_e = [], grp_e
        else:
            pre_b, post_b, pre_e, post_e = grp_b, [], grp_e, []

        def _enter_v22(cands):
            nonlocal cur_hold, cur_ed, cur_eh
            for r in cands:
                if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                    if bool(r.is_untrig):
                        waits.append(r.buy_date)
                        cur_hold = None
                    else:
                        rec = r._asdict()
                        taken.append(rec)
                        cur_hold = rec
                    cur_ed, cur_eh = str(r.exit_date), int(r.exit_hhmm)
                    return True
            return False

        def _enter_dict(cands, allow_925=False):
            nonlocal cur_hold, cur_ed, cur_eh
            for jr in cands:
                ok_t = (not cur_ed) or (jr["buy_date"] > cur_ed) or (jr["buy_date"] == cur_ed and (int(jr["buy_hhmm"]) >= cur_eh if allow_925 else int(jr["buy_hhmm"]) > cur_eh))
                if ok_t:
                    rec = dict(jr)
                    taken.append(rec)
                    cur_hold = rec
                    cur_ed, cur_eh = str(rec["exit_date"]), int(rec["exit_hhmm"])
                    return True
            return False

        if _enter_v22(pre_b): continue
        if _enter_v22(pre_e): continue
        if mode == "BEFORE_STRAT":
            if _enter_dict(grp_j2, allow_925=allow_roll_0925): continue
            if _enter_v22(post_b): continue
            if _enter_v22(post_e): continue
            if _enter_dict(grp_j1): continue
        else:
            if _enter_v22(post_b): continue
            if _enter_v22(post_e): continue
            if _enter_dict(grp_j1): continue
            if _enter_dict(grp_j2, allow_925=allow_roll_0925): continue

    tr_df = pd.DataFrame(taken)
    day_mult = np.ones(T5, dtype=float)
    for r in tr_df.itertuples(index=False):
        for ti_idx, mlt in r.mtm_use:
            if 0 <= int(ti_idx) < T5:
                day_mult[int(ti_idx)] *= float(mlt)
    dr = day_mult - 1.0
    nav_m = float(np.prod(day_mult))
    nav_t = float(np.prod(1.0 + tr_df["net_ret"].to_numpy(float)))
    assert abs(nav_m - nav_t) / max(1.0, nav_t) < 1e-8, f"MTM parity mismatch {nav_m} vs {nav_t}"

    c300 = bench_df["csi300_cc_ret"].fillna(0.0).to_numpy(float)
    c1k = bench_df["csi1000_cc_ret"].fillna(0.0).to_numpy(float)
    wins = {}
    for wn, lo, hi, ex924 in [
        ("FULL_5Y", cal5[0], cal5[-1], False),
        ("IS_21_23", cal5[0], "2023-12-31", False),
        ("OOS_2426", "2024-01-01", cal5[-1], False),
        ("OOS_ex924", "2024-01-01", cal5[-1], True),
        ("REC_25_26", "2025-01-01", cal5[-1], False),
    ]:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        if ex924:
            m &= ~((cal_arr >= "2024-09-24") & (cal_arr <= "2024-11-15"))
        ds, db = dr[m], dr_base[m]
        tw = int(m.sum())
        nav, bnav = float(np.prod(1.0 + ds)), float(np.prod(1.0 + db))
        mdd, mdd2 = _calc_top2_dd(ds)
        bmdd, _ = _calc_top2_dd(db)
        cagr = (nav ** (TRD_DAYS_YEAR / tw) - 1.0) * 100.0 if (tw and nav > 0) else 0.0
        calmar = (cagr / mdd) if mdd > 1e-6 else 0.0
        sd = float(np.std(ds, ddof=1)) if tw > 1 else 0.0
        sharpe = float(np.mean(ds) / sd * math.sqrt(TRD_DAYS_YEAR)) if sd > 1e-12 else 0.0
        c3_pct = (float(np.prod(1.0 + c300[m])) - 1.0) * 100.0
        fg_win = tr_df[(tr_df["strategy"] == "fangong2") & (tr_df["buy_date"] >= lo) & (tr_df["buy_date"] <= hi)]
        if ex924:
            fg_win = fg_win[~((fg_win["buy_date"] >= "2024-09-24") & (fg_win["buy_date"] <= "2024-11-15"))]
        fg_r = fg_win["net_ret"].to_numpy(float) if not fg_win.empty else np.array([], dtype=float)
        ex3_fg_mult = (nav / bnav) / float(np.prod(1.0 + np.maximum(np.sort(fg_r)[-min(3, len(fg_r)):], 0.0))) if len(fg_r) else 1.0
        wins[wn] = {
            "nav": round(nav, 4), "base_nav": round(bnav, 4), "mult_vs_base": round(nav / max(1e-12, bnav), 4),
            "mult_ex_top3_fg2": round(ex3_fg_mult, 4),
            "mdd_pct": mdd, "mdd2_pct": mdd2, "delta_mdd_pp": round(mdd - bmdd, 2),
            "sharpe": round(sharpe, 3), "calmar": round(calmar, 2),
            "excess_csi300_pp": round((nav - 1.0) * 100.0 - c3_pct, 2),
            "n_fg2": int(len(fg_r)),
        }

    fg2_sub = tr_df[tr_df["strategy"] == "fangong2"].copy()
    fg2_list = []
    for r in fg2_sub.itertuples(index=False):
        bi_i, ei_i = d2i5[r.buy_date], d2i5[r.exit_date]
        # Matched CSI1000 1x & 4x (open T+1 -> exit close/open)
        dmp = ctx_v23["dmp_idx"]
        p0 = float(dmp.loc[r.buy_date, "csi1000_open"])
        pe = float(dmp.loc[r.exit_date, "csi1000_open"]) if int(r.exit_hhmm) <= 925 else float(dmp.loc[r.exit_date, "csi1000_close"])
        r1x = (pe / p0) * (1.0 - 0.0010) - 1.0
        r4x = 4.0 * ((pe / p0) * (1.0 - 0.0005) - 1.0)
        fg2_list.append({
            "t_date": getattr(r, "t_date", ""), "buy_date": r.buy_date, "exit_date": r.exit_date,
            "exit_hhmm": int(r.exit_hhmm), "code": r.code, "name": r.name,
            "net_ret_pct": round(float(r.net_ret) * 100.0, 2),
            "preempted_by": getattr(r, "preempted_by", None),
            "csi1000_1x_pct": round(r1x * 100.0, 2), "csi1000_4x_pct": round(r4x * 100.0, 2),
        })

    fg2_r = fg2_sub["net_ret"].to_numpy(float) if not fg2_sub.empty else np.array([], dtype=float)
    return {
        "n_total": int(len(tr_df)),
        "n_fg2": int(len(fg2_r)),
        "fg2_mean_pct": round(float(fg2_r.mean() * 100.0), 2) if len(fg2_r) else 0.0,
        "fg2_wr_pct": round(float((fg2_r > 0).mean() * 100.0), 1) if len(fg2_r) else 0.0,
        "windows": wins,
        "fg2_trades": fg2_list,
        "swaps": swaps,
    }


def _build_v23_8strat_table(v23_tr: pd.DataFrame, bench_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for st, g in v23_tr.groupby("strategy"):
        r30 = g["net_ret"].to_numpy(float)
        r100 = (1.0 + r30) * (1.0 - 0.0070) - 1.0
        def _stats(a: np.ndarray) -> dict[str, Any]:
            w = a > 0
            aw = float(a[w].mean()) if w.any() else 0.0
            al = float(-a[~w].mean()) if (~w).any() else 0.0
            plr = round(aw / al, 2) if al > 1e-9 else (99.0 if aw > 0 else 0.0)
            return {
                "mean_pct": round(float(a.mean() * 100.0), 2),
                "med_pct": round(float(np.median(a) * 100.0), 2),
                "wr_pct": round(float(w.mean() * 100.0), 1),
                "plr": plr,
                "mult": round(float(np.prod(1.0 + a)), 2),
            }
        rows.append({
            "strategy": str(st),
            "n_5y": int(len(g)),
            "freq_per_yr": round(len(g) / 5.0, 1),
            "avg_hold_days": round(float((g["ei"] - g["bi"]).mean()), 2),
            "s30": _stats(r30),
            "s100": _stats(r100),
        })
    rows.sort(key=lambda x: x["s100"]["mean_pct"], reverse=True)
    return rows


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[FG2] Loading 10Y PIT dataset (1990-2026-12-02)...", flush=True)
    d = p10.load_10y_pit_data("2015-01-05", use_cache=False)

    dates, ew_ret, up_r, zt, dt_tot = d["dates"], d["mkt_ew_ret"], d["mkt_up_ratio"], d["mkt_zt_tot"], d["mkt_dt_tot"]
    ew_idx, ew_ma10 = d["ew_idx"], d["ew_ma10"]

    cals = {
        "Cal_Strict": detect_burst_div(ew_ret, up_r, zt, dt_tot, ew_idx, ew_ma10, dates, 0.020, 0.80, 70, 0.42),
        "Cal_MidWide": detect_burst_div(ew_ret, up_r, zt, dt_tot, ew_idx, ew_ma10, dates, 0.014, 0.72, 45, 0.42),
    }
    all_target_tis = sorted({t for ev in cals.values() for _, t in ev} | set(int(x) for x in np.where((up_r < 0.504) & (ew_ret < 0.0))[0] if str(dates[x]) >= "2020-09-01"))
    print(f"[FG2] Building targeted CNINFO/reg/tox veto across {len(all_target_tis)} days...", flush=True)
    veto_t1 = build_targeted_veto_t1(d, all_target_tis)

    # Load V23.0 baseline & bridge
    print("[FG2] Loading V23.0 282-trade baseline & bridge context...", flush=True)
    ctx_v23 = br.load_bridge_context()
    v23_tr = pd.read_parquet(V23_CACHE / "v23_trades.parquet")
    dr_v23 = np.load(V23_CACHE / "dr_v23.npy")
    bench_df = pd.read_parquet(V23_CACHE / "cal_benchmarks.parquet")
    meta_v23 = json.loads((V23_CACHE / "meta.json").read_text(encoding="utf-8"))
    cal5, d2i5 = ctx_v23["cal_5y"], ctx_v23["cal_idx"]
    intra_set, waits_set = set(meta_v23["intra_pot_dates"]), set(meta_v23["v23_waits_dates"])

    # Pre-build Pos6A (jiushi) pools for 030/050/080
    w2 = pd.read_parquet(FANGONG_DIR / "data/w2_winner_scores.parquet")
    sub_w2 = w2[(~w2["is_live_holdout"]) & (w2["p_gate"] == 0) & (w2["in_tape17"])].copy()
    _, t0_list_fg = br.resolve_trigger_dates("T0_TAPE", cal5)
    picks_fg1 = br._prepare_scored_picks(ctx_v23, sub_w2, "M4_PureTape_Integer", t0_list_fg, top_k=3, ascending=False, enforce_gap_8pct=True)
    fg1_pools, v23_base_drs = {}, {}
    for fm, fv in (("030", 0.0030), ("050", 0.0050), ("080", 0.0080)):
        pf1, _ = br._build_fangong_pool_df(ctx_v23, picks_fg1, t0_list_fg, "H5_CLOSE", fv, for_v22=True)
        fg1_pools[fm] = pf1
        sr_base = br.run_v22_merged_fast(ctx_v23, pf1, merge_mode="Preempt_V22", v22_fee_mode=fm, stock_fee_rt=fv)
        v23_base_drs[fm] = np.asarray(sr_base["dr_5y"], dtype=float)
    assert float(np.max(np.abs(v23_base_drs["030"] - dr_v23))) < 1e-10, "V23 030 parity mismatch"

    # === PROPOSITION 1: 7 Pools x 2 Calendars x 2 Gap Windows (Raw + Scorecard Top3/Top1) ===
    print("[FG2] Running Proposition 1 (7 pools, exit tree, 30-120bps friction, +/-20% neighborhood)...", flush=True)
    pools_list = ["P1_10cm_ZT", "P2_20cm_ZT", "P3_Big5e", "P4_StrongMix", "P5_MidNoZT_5_15", "P6_MildNoZT_1_5", "P7_LowLag_pos40"]
    prop1_pools: dict[str, Any] = {}
    for cname, evs in cals.items():
        prop1_pools[cname] = {}
        for g_lbl, glo, ghi in [("Gap7_15", -0.07, -0.015), ("Gap8_10", -0.08, -0.010)]:
            blk = {}
            for pname in pools_list:
                df_raw = collect_pool_candidates(d, evs, veto_t1, pname, emode="E3_TP7_ZTR", gap_lo=glo, gap_hi=ghi, use_scorecard=False)
                df_sc = collect_pool_candidates(d, evs, veto_t1, pname, emode="E3_TP7_ZTR", gap_lo=glo, gap_hi=ghi, use_scorecard=True, min_sc=3)
                blk[pname] = {
                    "raw_all_30bps": eval_d15_10y(df_raw, d, bps=30, topk=999),
                    "raw_all_100bps": eval_d15_10y(df_raw, d, bps=100, topk=999),
                    "sc3_top3_30bps": eval_d15_10y(df_sc, d, bps=30, topk=3),
                    "sc3_top3_100bps": eval_d15_10y(df_sc, d, bps=100, topk=3),
                    "sc3_top3_120bps": eval_d15_10y(df_sc, d, bps=120, topk=3),
                    "sc3_top1_30bps": eval_d15_10y(df_sc, d, bps=30, topk=1),
                    "sc3_top1_100bps": eval_d15_10y(df_sc, d, bps=100, topk=1),
                }
            prop1_pools[cname][g_lbl] = blk

    # Exit tree & 5-friction stress on P1_10cm_ZT sc_pt>=3 Gap[-7%,-1.5%]
    exit_modes = ["E1_T2_OPEN", "E2_T2_CLOSE", "E3_TP5_ZTR", "E3_TP7_ZTR", "E3_TP10_ZTR", "E4_H2_T3C", "E4_H3_T4C", "E4_H5_T6C", "E4_MA5"]
    prop1_exit_tree: dict[str, Any] = {}
    prop1_friction: dict[str, Any] = {}
    for cname, evs in cals.items():
        prop1_exit_tree[cname] = {}
        for em in exit_modes:
            df_e = collect_pool_candidates(d, evs, veto_t1, "P1_10cm_ZT", emode=em, gap_lo=-0.07, gap_hi=-0.015, use_scorecard=True, min_sc=3)
            prop1_exit_tree[cname][em] = {
                "top3_30bps": eval_d15_10y(df_e, d, bps=30, topk=3),
                "top3_100bps": eval_d15_10y(df_e, d, bps=100, topk=3),
                "top1_100bps": eval_d15_10y(df_e, d, bps=100, topk=1),
            }
        df_champ = collect_pool_candidates(d, evs, veto_t1, "P1_10cm_ZT", emode="E3_TP7_ZTR", gap_lo=-0.07, gap_hi=-0.015, use_scorecard=True, min_sc=3)
        prop1_friction[cname] = {}
        for bps in (30, 50, 80, 100, 120):
            prop1_friction[cname][f"{bps}bps"] = {
                "top3": eval_d15_10y(df_champ, d, bps=bps, topk=3),
                "top1": eval_d15_10y(df_champ, d, bps=bps, topk=1),
            }

    # +/-20% Neighborhood Perturbation on Cal_Strict P1_10cm_ZT E3_TP7_ZTR Top3 @100bps
    perturb_specs = [
        ("Baseline(20_80_70,45e)", 0.020, 0.80, 70, 0.42, 45.0, 0.015, -0.025, 0.45),
        ("b_ew_-20%(1.6%)", 0.016, 0.80, 70, 0.42, 45.0, 0.015, -0.025, 0.45),
        ("b_ew_+20%(2.4%)", 0.024, 0.80, 70, 0.42, 45.0, 0.015, -0.025, 0.45),
        ("b_zt_-20%(56)", 0.020, 0.80, 56, 0.42, 45.0, 0.015, -0.025, 0.45),
        ("b_zt_+20%(84)", 0.020, 0.80, 84, 0.42, 45.0, 0.015, -0.025, 0.45),
        ("d_up_-20%(33.6%)", 0.020, 0.80, 70, 0.336, 45.0, 0.015, -0.025, 0.45),
        ("d_up_+20%(50.4%)", 0.020, 0.80, 70, 0.504, 45.0, 0.015, -0.025, 0.45),
        ("fmv_-20%(36e)", 0.020, 0.80, 70, 0.42, 36.0, 0.015, -0.025, 0.45),
        ("fmv_+20%(54e)", 0.020, 0.80, 70, 0.42, 54.0, 0.015, -0.025, 0.45),
        ("bm5_-20%(1.2%)", 0.020, 0.80, 70, 0.42, 45.0, 0.012, -0.025, 0.45),
        ("bm5_+20%(1.8%)", 0.020, 0.80, 70, 0.42, 45.0, 0.018, -0.025, 0.45),
        ("gap_sc_-20%(-2.0%)", 0.020, 0.80, 70, 0.42, 45.0, 0.015, -0.020, 0.45),
        ("gap_sc_+20%(-3.0%)", 0.020, 0.80, 70, 0.42, 45.0, 0.015, -0.030, 0.45),
        ("clv_-20%(0.36)", 0.020, 0.80, 70, 0.42, 45.0, 0.015, -0.025, 0.36),
        ("clv_+20%(0.54)", 0.020, 0.80, 70, 0.42, 45.0, 0.015, -0.025, 0.54),
    ]
    prop1_perturb = {}
    for p_lbl, bew, bup, bzt, dup, f_t, b_t, g_t, c_t in perturb_specs:
        evs_p = detect_burst_div(ew_ret, up_r, zt, dt_tot, ew_idx, ew_ma10, dates, bew, bup, bzt, dup)
        df_p = collect_pool_candidates(d, evs_p, veto_t1, "P1_10cm_ZT", emode="E3_TP7_ZTR", gap_lo=-0.07, gap_hi=-0.015,
                                       use_scorecard=True, min_sc=3, fmv_thr=f_t, bm5_thr=b_t, gap_sc=g_t, clv_thr=c_t)
        prop1_perturb[p_lbl] = {"30bps": eval_d15_10y(df_p, d, bps=30, topk=3), "100bps": eval_d15_10y(df_p, d, bps=100, topk=3)}

    # === PROPOSITION 2: Exact T+1 09:25 V23.0 Occupancy Audit ===
    print("[FG2] Running Proposition 2 (Exact T+1 09:25 V23.0 occupancy audit)...", flush=True)
    prop2_occ = {cname: audit_v23_t1_0925_occupancy(d, evs, v23_tr, cal5, d2i5, intra_set, waits_set) for cname, evs in cals.items()}

    # === PROPOSITION 3: Architecture 1 (Pos6B) vs Architecture 2 (Replace/Preempt PK) ===
    print("[FG2] Running Proposition 3 (Pos6B vs Architecture 2 PK)...", flush=True)
    prop3_pos6b: dict[str, Any] = {}
    prop3_arch2: dict[str, Any] = {}
    csv_frames = []

    for cname, evs in cals.items():
        df_champ = collect_pool_candidates(d, evs, veto_t1, "P1_10cm_ZT", emode="E3_TP7_ZTR", gap_lo=-0.07, gap_hi=-0.015, use_scorecard=True, min_sc=3)
        # Export Top 3 rows to trades_fangong2.csv
        top3_df = df_champ.sort_values(["ti", "rk"], ascending=[True, False]).groupby("ti").head(3).copy()
        top3_df["calendar"] = cname
        top3_df["rank_in_day"] = top3_df.groupby("ti").cumcount() + 1
        occ_map = {r["t1_date"]: r["v23_t1_0925_status"] for r in prop2_occ[cname]["days"]}
        top3_df["v23_t1_status"] = top3_df["buy_date"].map(occ_map).fillna("OUT_OF_5Y")
        for bps_c in (30, 50, 80, 100, 120):
            top3_df[f"net_{bps_c}bps_pct"] = (((1.0 + top3_df["gross"]) * (1.0 - bps_c / 10000.0) - 1.0) * 100.0).round(3)
        top3_df["gross_pct"] = (top3_df["gross"] * 100.0).round(3)
        csv_frames.append(top3_df)

        prop3_pos6b[cname] = {}
        for topk_v, klbl in [(3, "Top3"), (1, "Top1")]:
            prop3_pos6b[cname][klbl] = {}
            for bps in (30, 50, 80, 100, 120):
                fg2_df = build_fg2_v23_pool_df(d, df_champ, cal5, d2i5, ctx_v23["name_map"], rt_bps=bps, topk=topk_v, tp=0.07)
                v22_fm = "030" if bps == 30 else ("050" if bps == 50 else "080")
                r_roll_030 = run_v23_integration(d, ctx_v23, fg1_pools["030"], fg2_df, v23_base_drs["030"], bench_df, "030", bps, "POS6B", None, True)
                r_pure_030 = run_v23_integration(d, ctx_v23, fg1_pools["030"], fg2_df, v23_base_drs["030"], bench_df, "030", bps, "POS6B", None, False)
                r_roll_same = run_v23_integration(d, ctx_v23, fg1_pools[v22_fm], fg2_df, v23_base_drs[v22_fm], bench_df, v22_fm, bps, "POS6B", None, True)
                prop3_pos6b[cname][klbl][f"{bps}bps"] = {"inclRoll_vs_V23_030": r_roll_030, "pureCash_vs_V23_030": r_pure_030, f"inclRoll_vs_V23_{v22_fm}": r_roll_same}

        prop3_arch2[cname] = {}
        fg2_30 = build_fg2_v23_pool_df(d, df_champ, cal5, d2i5, ctx_v23["name_map"], rt_bps=30, topk=3, tp=0.07)
        fg2_100 = build_fg2_v23_pool_df(d, df_champ, cal5, d2i5, ctx_v23["name_map"], rt_bps=100, topk=3, tp=0.07)
        for tgt in ("4to5", "1to2", "2to3", "20cm"):
            prop3_arch2[cname][tgt] = {
                "BEFORE_30bps": run_v23_integration(d, ctx_v23, fg1_pools["030"], fg2_30, v23_base_drs["030"], bench_df, "030", 30, "BEFORE_STRAT", tgt, True),
                "BEFORE_FG2_100bps": run_v23_integration(d, ctx_v23, fg1_pools["030"], fg2_100, v23_base_drs["030"], bench_df, "030", 100, "BEFORE_STRAT", tgt, True),
                "REPLACE_30bps": run_v23_integration(d, ctx_v23, fg1_pools["030"], fg2_30, v23_base_drs["030"], bench_df, "030", 30, "REPLACE_STRAT", tgt, True),
            }

    # Live 2026-12-01 -> 2026-12-02 check (T+2 not yet available; causal <=T + T+1 09:25 snapshot)
    df_all_csv = pd.concat(csv_frames, ignore_index=True)
    df_all_csv.to_csv(OUT_DIR / "trades_fangong2.csv", index=False)
    live_1201: list[dict[str, Any]] = []
    if "2026-12-01" in set(str(x) for x in dates):
        ti_lv = int(np.where(dates == "2026-12-01")[0][0])
        t1_lv = ti_lv + 1
        if t1_lv < d["T"]:
            N_lv = d["N"]
            zt_123_lv = (d["is_zt"][ti_lv - 1] | d["is_zt"][ti_lv - 2] | d["is_zt"][ti_lv - 3])
            ow_123_lv = (d["is_one_word_zt"][ti_lv - 1] | d["is_one_word_zt"][ti_lv - 2] | d["is_one_word_zt"][ti_lv - 3])
            base_lv = d["has_trade"][ti_lv] & (~d["is_st"][ti_lv]) & (d["days_listed"][ti_lv] >= 20) & (d["close_raw"][ti_lv] >= 2.0) & (~d["is_dt"][ti_lv]) & (~veto_t1[ti_lv])
            gap_lv = d["adj_open"][t1_lv] / d["adj_close"][ti_lv] - 1.0
            nodt_lv = np.isfinite(d["dt_px"][t1_lv]) & (d["open_raw"][t1_lv] > d["dt_px"][t1_lv] + 0.005)
            buy_lv = d["has_trade"][t1_lv] & (~d["is_st"][t1_lv]) & (~d["is_one_word_zt"][t1_lv]) & nodt_lv & np.isfinite(d["adj_open"][t1_lv]) & (d["adj_open"][t1_lv] > 0) & (gap_lv >= -0.07) & (gap_lv <= -0.015)
            pb_lv = (d["ret1"][ti_lv] >= -0.09) & (d["ret1"][ti_lv] <= -0.01)
            pm_lv = (~d["is_20_mat"][ti_lv]) & zt_123_lv & (~ow_123_lv) & pb_lv
            cands_lv = []
            for j in np.flatnonzero(base_lv & buy_lv & pm_lv):
                bm5 = float(d["adj_close"][ti_lv, j] / d["ma5"][ti_lv, j] - 1.0)
                sc = (2 if d["float_mv"][ti_lv, j] <= 45.0 else 0) + (2 if bm5 >= 0.015 else (1 if bm5 >= 0.0 else 0)) + (1 if gap_lv[j] <= -0.025 else 0) + (1 if d["clv"][ti_lv, j] < 0.45 else 0)
                if sc >= 3:
                    tie = -0.001 * min(50.0, float(d["amt"][ti_lv, j] / 1e8)) - 0.0001 * float(gap_lv[j])
                    cands_lv.append((sc + tie, int(j), sc, bm5))
            cands_lv.sort(reverse=True)
            for rk_i, (_, j, sc, bm5) in enumerate(cands_lv[:3], start=1):
                c6 = str(d["codes"][j])
                live_1201.append({
                    "t_date": str(dates[ti_lv]), "buy_date": str(dates[t1_lv]), "rank_in_day": rk_i,
                    "code": c6, "name": ctx_v23["name_map"].get(c6, c6), "score": int(sc),
                    "fmv_yi": round(float(d["float_mv"][ti_lv, j]), 2), "amt_yi": round(float(d["amt"][ti_lv, j] / 1e8), 2),
                    "ret_t_pct": round(float(d["ret1"][ti_lv, j]) * 100.0, 2), "gap_t1_pct": round(float(gap_lv[j]) * 100.0, 2),
                    "bm5_pct": round(bm5 * 100.0, 2), "clv_t": round(float(d["clv"][ti_lv, j]), 3),
                    "t1_intra_ret_pct": round(float(d["adj_close"][t1_lv, j] / d["adj_open"][t1_lv, j] - 1.0) * 100.0, 2),
                    "status": "T1_LIVE_T2_PENDING",
                })

    summary = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_sec": round(time.time() - t0, 2),
            "n_10y_days": int(d["T"]),
            "n_10y_tickers": int(d["N"]),
            "v23_baseline_5y_nav_mult": round(float(np.prod(1.0 + dr_v23)), 2),
            "v23_baseline_mdd_pct": _calc_top2_dd(dr_v23)[0],
            "v23_8strat_table": _build_v23_8strat_table(v23_tr, bench_df),
        },
        "calendars": {
            cname: {"n_10y": len(evs), "n_5y": sum(1 for _, t in evs if "2021-11-16" <= str(dates[t]) < "2026-11-16"),
                    "t_dates_10y": [str(dates[t]) for _, t in evs]}
            for cname, evs in cals.items()
        },
        "prop1_7pools": prop1_pools,
        "prop1_exit_tree": prop1_exit_tree,
        "prop1_friction_stress": prop1_friction,
        "prop1_neighborhood_20pct": prop1_perturb,
        "prop2_v23_occupancy": prop2_occ,
        "prop3_pos6b": prop3_pos6b,
        "prop3_arch2_pk": prop3_arch2,
        "live_20261201_picks": live_1201,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(sanitize_json(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[FG2] Complete in {time.time()-t0:.1f}s -> {OUT_DIR / 'summary.json'} & {OUT_DIR / 'trades_fangong2.csv'}", flush=True)


if __name__ == "__main__":
    main()

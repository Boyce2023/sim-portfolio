#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_subnew_data_and_exits.py — Subnew d1..60 daily PIT + merged 5m bars + 8 exit engines."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
W2_5M_PQ = SIM / "data/wave2_intraday_5m_pit.parquet"
ALL_5M_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
LWY_5M_PQ = SIM / "data/wave2_laiwuying_5m_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"

SFC_COLS = [
    "date", "code6", "name", "mkt", "is_st", "listed_days",
    "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
    "amt_yi", "amt_20d_mean", "dd_from_20d_high",
    "is_zt", "is_yizi", "is_dt",
]


def load_hs300_and_cal() -> tuple[dict[str, float], list[str]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    hs300 = {str(k)[:10]: float(v) for k, v in raw.items()}
    cal_df = pd.read_parquet(SFC_PQ, columns=["date"])
    cal = sorted(cal_df["date"].astype(str).str[:10].unique().tolist())
    return hs300, cal


def calc_limit_px(pre_close: float, mkt: str) -> tuple[float, float]:
    if not (np.isfinite(pre_close) and pre_close > 0.0):
        return np.nan, np.nan
    lim = 0.20 if mkt == "20cm" else 0.10
    zt = round(math.floor(pre_close * (1.0 + lim) * 100.0 + 0.5 + 1e-9) / 100.0, 2)
    dt = round(math.floor(pre_close * (1.0 - lim) * 100.0 + 0.5 + 1e-9) / 100.0, 2)
    return zt, dt


def load_subnew_all() -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    sfc = pd.read_parquet(
        SFC_PQ, columns=SFC_COLS, filters=[("mkt", "!=", "30cm"), ("listed_days", "<=", 80)]
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.drop_duplicates(["date", "code6"], keep="last").sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    g = sfc.groupby("code6", sort=False)
    sfc["t1_amt"] = g["amt_yi"].shift(1)
    sfc["t2_amt"] = g["amt_yi"].shift(2)
    sfc["t1_dd20"] = g["dd_from_20d_high"].shift(1)
    sfc["t1_amt_20d_mean"] = g["amt_20d_mean"].shift(1)
    sfc["t1_amt_r20"] = sfc["t1_amt"] / sfc["t1_amt_20d_mean"]
    sfc["t1_high"] = g["high"].shift(1)
    sfc["t1_close"] = g["close"].shift(1)
    sfc["t2_cum_max_amt"] = g["amt_yi"].transform(lambda s: s.shift(2).expanding().max())
    sfc["t1_shrink_pk"] = sfc["t1_amt"] / sfc["t2_cum_max_amt"]
    sfc["adj_open"] = sfc["open"] / sfc["qfq_factor"]
    sfc["adj_high"] = sfc["high"] / sfc["qfq_factor"]
    sfc["adj_low"] = sfc["low"] / sfc["qfq_factor"]
    sfc["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    sfc["ma5_exp"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    sfc["open_ret_calc"] = np.where(sfc["pre_close"] > 0, sfc["open"] / sfc["pre_close"] - 1.0, np.nan)

    daily_idx: dict[str, dict[str, Any]] = {}
    for c6, grp in sfc.groupby("code6", sort=False):
        dts = grp["date"].to_numpy(str)
        pre_c = grp["pre_close"].to_numpy(np.float64)
        mkts = grp["mkt"].to_numpy(str)
        lds = grp["listed_days"].to_numpy(np.int32)
        zt_arr = np.full(len(dts), np.nan, dtype=np.float64)
        dt_arr = np.full(len(dts), np.nan, dtype=np.float64)
        for i in range(len(dts)):
            if lds[i] >= 6 or str(dts[i]) < "2023-04-10":
                zt_arr[i], dt_arr[i] = calc_limit_px(float(pre_c[i]), str(mkts[i]))
        daily_idx[str(c6)] = {
            "dates": dts.tolist(), "d2i": {str(d): i for i, d in enumerate(dts)},
            "mkt": str(mkts[0]), "listed_days": lds,
            "open": grp["open"].to_numpy(np.float64), "high": grp["high"].to_numpy(np.float64),
            "low": grp["low"].to_numpy(np.float64), "close": grp["close"].to_numpy(np.float64),
            "pre_close": pre_c, "qfq": grp["qfq_factor"].to_numpy(np.float64),
            "ao": grp["adj_open"].to_numpy(np.float64), "ac": grp["adj_close"].to_numpy(np.float64),
            "ma5": grp["ma5_adj"].to_numpy(np.float64), "ma5_exp": grp["ma5_exp"].to_numpy(np.float64),
            "amt_yi": grp["amt_yi"].to_numpy(np.float64),
            "is_zt": grp["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": grp["is_dt"].fillna(False).to_numpy(bool),
            "zt_px": zt_arr, "dt_px": dt_arr,
            "open_ret": grp["open_ret_calc"].to_numpy(np.float64),
        }

    sub_df = sfc[(sfc["listed_days"].between(1, 60)) & (~sfc["is_st"].fillna(False).astype(bool))].copy().reset_index(drop=True)
    need_df = sfc[(sfc["listed_days"].between(1, 63)) & (~sfc["is_st"].fillna(False).astype(bool))]
    need_keys = set(zip(need_df["date"], need_df["code6"]))
    open_map = {(r.date, r.code6): float(r.open) for r in need_df.itertuples(index=False)}

    chunks, seen_k = [], set()
    for src_tag, pq_path in [("w2", W2_5M_PQ), ("all5", ALL_5M_PQ), ("lwy", LWY_5M_PQ)]:
        df5 = pd.read_parquet(pq_path, columns=["date", "c6", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
        df5["date"] = df5["date"].astype(str).str[:10]
        df5["c6"] = df5["c6"].astype(str).str.zfill(6)
        ks = list(zip(df5["date"], df5["c6"]))
        keep = [(k in need_keys) and (k not in seen_k) for k in ks]
        df5 = df5[keep].copy()
        if not df5.empty:
            seen_k.update(zip(df5["date"], df5["c6"]))
            chunks.append(df5.assign(_src=src_tag))

    m5 = pd.concat(chunks, ignore_index=True).sort_values(["date", "c6", "hhmm_int"], kind="mergesort")
    bars_map: dict[tuple[str, str], dict[str, Any]] = {}
    for (dt_s, c6_s), grp in m5.groupby(["date", "c6"], sort=False):
        if len(grp) != 48:
            continue
        op_a = grp["open"].to_numpy(np.float64)
        ref_op = open_map.get((dt_s, c6_s), np.nan)
        if np.isfinite(ref_op) and ref_op > 0 and abs(op_a[0] - ref_op) / ref_op > 0.03:
            continue
        bars_map[(dt_s, c6_s)] = {
            "hhmm": grp["hhmm_int"].to_numpy(np.int32),
            "open": op_a, "high": grp["high"].to_numpy(np.float64),
            "low": grp["low"].to_numpy(np.float64), "close": grp["close"].to_numpy(np.float64),
            "vol": grp["volume"].to_numpy(np.float64), "amt": grp["amount"].to_numpy(np.float64),
        }
    sub_df["has_5m"] = [(d, c) in bars_map for d, c in zip(sub_df["date"], sub_df["code6"])]
    return sub_df, daily_idx, bars_map


def compute_5m_state(b: dict[str, Any]) -> dict[str, Any]:
    vol, amt, hi, lo, op, cl = b["vol"], b["amt"], b["high"], b["low"], b["open"], b["close"]
    cum_vol, cum_amt = np.cumsum(vol), np.cumsum(amt)
    cum_vwap = np.where(cum_vol > 0, cum_amt / np.maximum(cum_vol, 1e-12), cl)
    prev4_vol = np.zeros(48, dtype=np.float64)
    for t in range(1, 48):
        prev4_vol[t] = float(np.mean(vol[max(0, t - 4) : t]))
    return {
        "hhmm": b["hhmm"], "open": op, "high": hi, "low": lo, "close": cl, "vol": vol,
        "cum_vwap": cum_vwap, "day_high": np.maximum.accumulate(hi), "day_low": np.minimum.accumulate(lo),
        "prev4_vol": prev4_vol, "day_open": float(op[0]),
        "first30_high": float(np.max(hi[:5])), "first55_high": float(np.max(hi[:11])), "am_high": float(np.max(hi[:24])),
    }


def scan_first_signal(st: dict[str, Any], pc: float, zt_px: float, is_limited: bool, cond_fn: Any) -> dict[str, Any]:
    vol, op, lo, cl, hh = st["vol"], st["open"], st["low"], st["close"], st["hhmm"]
    for t in range(47):
        if vol[t] <= 0.0 or not cond_fn(st, t, pc):
            continue
        if is_limited:
            if not np.isfinite(zt_px) or zt_px <= 0.0 or vol[t + 1] <= 0.0:
                return {"status": "MISSED_HALT"}
            if op[t + 1] >= zt_px - 0.005 or (cl[t] >= zt_px - 0.005 and lo[t + 1] >= zt_px - 0.005):
                return {"status": "MISSED_ZT"}
            return {"status": "FILLED", "sig_hhmm": int(hh[t]), "buy_hhmm": int(hh[t + 1]), "fill_px": float(op[t + 1])}
        if vol[t + 1] > 0.0:
            return {"status": "FILLED", "sig_hhmm": int(hh[t]), "buy_hhmm": int(hh[t + 1]), "fill_px": float(op[t + 1])}
        for k in range(t + 2, 48):
            if vol[k] > 0.0:
                return {"status": "FILLED", "sig_hhmm": int(hh[t]), "buy_hhmm": int(hh[k]), "fill_px": float(op[k])}
        return {"status": "MISSED_HALT"}
    return {"status": "NO_SIGNAL"}


def _sell_open_defer(dc: dict[str, Any], k_start: int) -> tuple[int, int, float]:
    n = len(dc["dates"])
    for k in range(max(0, k_start), n):
        if dc["amt_yi"][k] <= 0.0 or dc["open"][k] <= 0.0:
            continue
        if dc["listed_days"][k] >= 6 and np.isfinite(dc["dt_px"][k]) and dc["open"][k] <= dc["dt_px"][k] + 0.005:
            if not bool(dc["is_dt"][k]):
                return k, 1500, float(dc["ac"][k])
            if k < n - 1:
                continue
            return k, 1500, float(dc["ac"][k])
        return k, 925, float(dc["ao"][k])
    return n - 1, 1500, float(dc["ac"][n - 1])


def _sell_close_defer(dc: dict[str, Any], k_start: int) -> tuple[int, int, float]:
    n = len(dc["dates"])
    for k in range(max(0, k_start), n):
        if dc["amt_yi"][k] <= 0.0 or dc["close"][k] <= 0.0:
            continue
        if dc["listed_days"][k] >= 6 and bool(dc["is_dt"][k]) and k < n - 1:
            return _sell_open_defer(dc, k + 1)
        return k, 1500, float(dc["ac"][k])
    return n - 1, 1500, float(dc["ac"][n - 1])


def settle_subnew_exits(
    dc: dict[str, Any], c6: str, buy_date: str, fill_px: float,
    exit_modes: list[str], bars_map: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    b0 = dc["d2i"].get(buy_date, -1)
    n = len(dc["dates"])
    if b0 < 0 or b0 + 1 >= n or not (np.isfinite(fill_px) and fill_px > 0.0):
        return {}
    qfq0 = float(dc["qfq"][b0])
    if not (np.isfinite(qfq0) and qfq0 > 0.0):
        return {}
    buy_adj = float(fill_px) / qfq0
    k1 = b0 + 1
    while k1 < n - 1 and dc["amt_yi"][k1] <= 0.0:
        k1 += 1
    n1_gap = float(dc["open_ret"][k1]) if np.isfinite(dc["open_ret"][k1]) else 0.0

    out: dict[str, dict[str, Any]] = {}
    for em in exit_modes:
        if em == "N1O":
            ex_i, ex_hh, ex_adj = _sell_open_defer(dc, b0 + 1)
        elif em == "N1_1030":
            ex_i, ex_hh, ex_adj = _sell_close_defer(dc, k1)
            dt1 = dc["dates"][k1]
            b1 = bars_map.get((dt1, c6))
            dt_locked = dc["listed_days"][k1] >= 6 and np.isfinite(dc["dt_px"][k1]) and dc["open"][k1] <= dc["dt_px"][k1] + 0.005 and dc["high"][k1] <= dc["dt_px"][k1] + 0.005
            if dt_locked:
                ex_i, ex_hh, ex_adj = _sell_open_defer(dc, k1)
            elif b1 is not None and int(b1["hhmm"][11]) == 1030 and int(b1["hhmm"][12]) == 1035 and b1["vol"][12] > 0.0:
                dp1 = dc["dt_px"][k1]
                dt_1030 = dc["listed_days"][k1] >= 6 and np.isfinite(dp1) and b1["close"][11] <= dp1 + 0.005 and b1["open"][12] <= dp1 + 0.005
                if not dt_1030 and dc["qfq"][k1] > 0:
                    ex_i, ex_hh, ex_adj = k1, 1035, float(b1["open"][12]) / float(dc["qfq"][k1])
        elif em == "N1C":
            ex_i, ex_hh, ex_adj = _sell_close_defer(dc, b0 + 1)
        elif em == "N2C":
            ex_i, ex_hh, ex_adj = _sell_close_defer(dc, min(b0 + 2, n - 1))
        elif em == "N3C":
            ex_i, ex_hh, ex_adj = _sell_close_defer(dc, min(b0 + 3, n - 1))
        elif em == "MA5":
            tgt_k = min(b0 + 10, n - 1)
            chosen_k = tgt_k
            for k in range(b0 + 1, tgt_k + 1):
                if dc["amt_yi"][k] <= 0.0:
                    continue
                if dc["listed_days"][k] >= 6 and bool(dc["is_zt"][k]) and k < tgt_k:
                    continue
                ma_ref = float(dc["ma5"][k]) if np.isfinite(dc["ma5"][k]) else float(dc["ma5_exp"][k])
                if k == tgt_k or (np.isfinite(ma_ref) and float(dc["ac"][k]) < ma_ref):
                    chosen_k = k
                    break
            ex_i, ex_hh, ex_adj = _sell_close_defer(dc, chosen_k)
        elif em == "N1Cut_Else_N2C":
            ex_i, ex_hh, ex_adj = _sell_open_defer(dc, k1) if n1_gap < -0.01 else _sell_close_defer(dc, min(b0 + 2, n - 1))
        elif em == "ZT_Ride_Else_N1Cut":
            if dc["listed_days"][b0] >= 6 and bool(dc["is_zt"][b0]):
                tgt_k = min(b0 + 10, n - 1)
                chosen_k = tgt_k
                for k in range(b0 + 1, tgt_k + 1):
                    if dc["amt_yi"][k] <= 0.0 or (dc["listed_days"][k] >= 6 and bool(dc["is_zt"][k]) and k < tgt_k):
                        continue
                    chosen_k = k
                    break
                ex_i, ex_hh, ex_adj = _sell_close_defer(dc, chosen_k)
            else:
                ex_i, ex_hh, ex_adj = _sell_open_defer(dc, k1) if n1_gap < -0.01 else _sell_close_defer(dc, k1)
        else:
            raise ValueError(em)
        out[em] = {"exit_date": dc["dates"][ex_i], "exit_hhmm": ex_hh, "gross_ret": ex_adj / buy_adj - 1.0}
    return out

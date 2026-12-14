#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b_sim.py — Multi-cycle & real-5m intraday simulator + D15 evaluator for Track 2B."""
from __future__ import annotations

import json, sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
W2B_DIR = ROOT / "sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2b_long_life_waves"
IDX_JSON = ROOT / "sim-portfolio/scripts/s44_index_klines_cache.json"
FB_5M_DB = Path("/Users/huaichuaibeimeng/buwen-data/cold/firstboard_5m_5y_pit.db")
PARQ_5M = [
    ROOT / "sim-portfolio/data/all_strategies_5m_complete_pit.parquet",
    ROOT / "sim-portfolio/data/cand_5m_bars_v15_complete.parquet",
    ROOT / "sim-portfolio/data/wave2_s45_lowopen_5m_pit.parquet",
    ROOT / "sim-portfolio/data/wave2_laiwuying_5m_pit.parquet",
    ROOT / "sim-portfolio/data/wave2_paofu_20cm_5m_pit.parquet",
    ROOT / "sim-portfolio/data/wave2_core30_dip_5m_pit.parquet",
    ROOT / "sim-portfolio/data/wave2_intraday_5m_pit.parquet",
    ROOT / "sim-portfolio/data/wave2_astock2_5m_pit.parquet",
]

WINDOWS_W2B = [
    ("ALL_21_26", "2021-04-01", "2026-12-11"),
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
    ("E25_26", "2025-01-01", "2026-12-11"),
]


def load_cal_hs300_full() -> tuple[list[str], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    dts = sorted(d for d in px if d >= "2021-01-04")
    c3 = {dts[i]: (px[dts[i]] / px[dts[i - 1]] - 1.0) for i in range(1, len(dts)) if px[dts[i - 1]] > 0}
    return [d for d in dts if d >= "2021-04-01"], c3


def load_l60_panel_dict() -> dict[str, dict[str, Any]]:
    df = pd.read_parquet(W2B_DIR / "_cache_l60_daily_panel.parquet").sort_values(["code6", "date"], kind="mergesort")
    out: dict[str, dict[str, Any]] = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].astype(str).tolist()
        out[str(c6).zfill(6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)}, "mkt": str(g["mkt"].iloc[0]),
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "close": g["close"].to_numpy(float),
            "qfq": g["qfq_factor"].to_numpy(float), "adj_close": g["adj_close"].to_numpy(float),
            "ma5": g["ma5"].to_numpy(float), "ma10": g["ma10"].to_numpy(float), "ma20": g["ma20"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "open_at_dt": g["open_at_dt"].fillna(False).to_numpy(bool),
            "close_at_dt": g["close_at_dt"].fillna(False).to_numpy(bool),
        }
    return out


def load_verified_5m_bars(need_pairs: set[tuple[str, str]], op_map: dict[tuple[str, str], float], cl_map: dict[tuple[str, str], float]) -> dict[tuple[str, str], np.ndarray]:
    need_codes = {c for c, _ in need_pairs}
    bars: dict[tuple[str, str], np.ndarray] = {}
    for fp in PARQ_5M:
        if not fp.exists():
            continue
        p5 = pd.read_parquet(fp, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
        p5["c6"] = p5["c6"].astype(str).str.zfill(6)
        p5["date"] = p5["date"].astype(str).str[:10]
        p5 = p5[p5["c6"].isin(need_codes)].sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
        if p5.empty:
            continue
        c6v, dtv = p5["c6"].to_numpy(), p5["date"].to_numpy()
        mat = p5[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(float)
        chg = np.flatnonzero((c6v[1:] != c6v[:-1]) | (dtv[1:] != dtv[:-1])) + 1
        for s, e in zip(np.concatenate(([0], chg)), np.concatenate((chg, [len(c6v)]))):
            k = (str(c6v[s]), str(dtv[s]))
            if k in need_pairs and k not in bars and (e - s == 48):
                so, sc = op_map.get(k, 0.0), cl_map.get(k, 0.0)
                if so > 0 and abs(mat[s, 1] - so) / so <= 0.02 and sc > 0 and abs(mat[e - 1, 4] - sc) / sc <= 0.02:
                    bars[k] = mat[s:e]
    return bars


def _defer_close(stk: dict[str, Any], sk: int) -> tuple[int, float, int, str]:
    n = len(stk["dates"])
    k = min(sk, n - 1)
    halt = (stk["open"][k] <= 0) or (stk["close"][k] <= 0)
    if (not stk["close_at_dt"][k]) and (not halt):
        return k, float(stk["close"][k]), 1500, "Close"
    if k >= n - 1:
        return k, float(stk["close"][k]), 1500, "Close_Last"
    kd = k + 1
    while kd < n - 1:
        h_d = (stk["open"][kd] <= 0) or (stk["close"][kd] <= 0)
        locked_dt = stk["open_at_dt"][kd] and (stk["high"][kd] <= stk["open"][kd] + 1e-4)
        if (not h_d) and (not locked_dt):
            return kd, float(stk["open"][kd]), 925, "DT_Defer_Open"
        kd += 1
    return kd, float(stk["close"][kd]), 1500, "DT_Defer_Last"


def sim_w2b_exit(
    stk: dict[str, Any], buy_date: str, buy_px: float, buy_hhmm: int,
    exit_mode: str, fee_rt: float = 0.0080, is_intraday: bool = False,
) -> dict[str, Any]:
    b0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if b0 is None or b0 + 1 >= n or buy_px <= 0.0:
        return {"ok": False}
    qf0 = float(stk["qfq"][b0]) if float(stk["qfq"][b0]) > 0 else 1.0
    buy_adj = buy_px / qf0
    if buy_adj <= 0.0 or not np.isfinite(buy_adj):
        return {"ok": False}

    ex_k, ex_px, ex_hh, rsn = b0 + 1, float(stk["close"][b0 + 1]), 1500, "Close"
    if exit_mode in ("T1_C", "T2_C", "T3_C", "T5_C"):
        h = int(exit_mode[1:-2])
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, min(b0 + h, n - 1))
        rsn = f"{exit_mode}_{rsn}"
    elif exit_mode == "ZT_LOCK_C":
        if (not is_intraday) and (not bool(stk["is_zt"][b0])):
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, b0 + 1)
            rsn = f"ZTL_D1_{rsn}"
        else:
            k = b0 + 1
            while k < n - 1 and (k - b0) < 10 and bool(stk["is_zt"][k]):
                k += 1
            ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
            rsn = f"ZTL_{rsn}"
    elif exit_mode in ("MA10_BRK_5", "MA20_BRK_5", "SL6_MA20_5"):
        ma_arr = stk["ma10"] if exit_mode == "MA10_BRK_5" else stk["ma20"]
        sl = -0.06 if exit_mode == "SL6_MA20_5" else -0.99
        k = b0 + 1
        while k < n - 1 and (k - b0) < 5:
            if bool(stk["is_zt"][k]):
                k += 1
                continue
            cl_r = float(stk["adj_close"][k]) / buy_adj - 1.0
            if cl_r <= sl or (np.isfinite(ma_arr[k]) and float(stk["adj_close"][k]) < float(ma_arr[k])):
                break
            k += 1
        ex_k, ex_px, ex_hh, rsn = _defer_close(stk, k)
        rsn = f"{exit_mode}_{rsn}"
    else:
        raise ValueError(f"Unknown exit_mode: {exit_mode}")

    qfe = float(stk["qfq"][ex_k]) if float(stk["qfq"][ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    gr = ex_adj / buy_adj - 1.0
    segs: list[list[Any]] = []
    if buy_hhmm >= 1455:
        prev = buy_adj
        for j in range(b0 + 1, ex_k):
            segs.append([stk["dates"][j], float(stk["adj_close"][j] / prev)])
            prev = float(stk["adj_close"][j])
        segs.append([stk["dates"][ex_k], float((ex_adj * (1.0 - fee_rt)) / prev)])
    else:
        segs.append([stk["dates"][b0], float(stk["adj_close"][b0] / buy_adj)])
        prev = float(stk["adj_close"][b0])
        for j in range(b0 + 1, ex_k):
            segs.append([stk["dates"][j], float(stk["adj_close"][j] / prev)])
            prev = float(stk["adj_close"][j])
        segs.append([stk["dates"][ex_k], float((ex_adj * (1.0 - fee_rt)) / prev)])

    return {
        "ok": True, "buy_date": buy_date, "buy_hhmm": buy_hhmm,
        "buy_px": round(buy_px, 4), "exit_date": str(stk["dates"][ex_k])[:10],
        "exit_hhmm": ex_hh, "sell_px": round(ex_px, 4), "exit_reason": rsn,
        "hold_days": int(ex_k - b0), "gross_ret": float(gr),
        "net_ret_080": float((1.0 + gr) * (1.0 - fee_rt) - 1.0),
        "mtm_pairs_json": json.dumps(segs),
    }

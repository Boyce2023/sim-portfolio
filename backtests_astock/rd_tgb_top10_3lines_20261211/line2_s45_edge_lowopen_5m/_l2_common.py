#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_l2_common.py — Shared paths, SFC PIT loader & dual-warehouse 5m hygiene store."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line2_s45_edge_lowopen_5m"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W2_LOW_PQ = SIM / "data/wave2_s45_lowopen_5m_pit.parquet"
MAIN_5M_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
EXTRA_UNB_PQS = [
    SIM / "data/wave2_paofu_20cm_5m_pit.parquet",
    SIM / "data/wave2_laiwuying_5m_pit.parquet",
    SIM / "data/wave2_core30_dip_5m_pit.parquet",
    SIM / "data/wave2_intraday_5m_pit.parquet",
    SIM / "data/wave2_astock2_5m_pit.parquet",
]
SUB2_5M_PKL = SIM / "backtests_astock/sandbox_lab/high_dragon_scorecard_20261113/sub2_5m_bars_cache.pkl"

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
HS300_JSON = SIM / "scripts/s44_index_klines_cache.json"
CACHE_JOINT_PKL = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit/_cache/_cache_joint.pkl"
T1_CACHE_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track1_10cm_ladder/_cache"
T3_CACHE_PKL = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track3_20cm_3legs/_cache_track3.pkl"
E54_PQ = SIM / "backtests_astock2/data_5y/cand_3to4_enriched54.parquet"
TF_DIR = SIM / "backtests_astock/rd_v25_overfitting_audit_20261203"

SPLITS_A = [("21_23_IS", "2021-01-01", "2023-12-31"), ("24_25_VAL", "2024-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-10")]
SPLITS_B = [("21_24", "2021-01-01", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-10")]


def load_sfc_index() -> dict[str, Any]:
    cols = [
        "date", "code6", "mkt", "is_st", "open", "high", "low", "close",
        "pre_close", "adj_close", "open_ret", "is_zt", "is_yizi", "is_dt",
        "amt_yi", "zdjk_active", "reg_letter_10d", "tox_90d",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc["dt"] = sfc["date"].astype(str).str[:10]
    sfc = sfc.sort_values(["c6", "dt"], kind="mergesort").drop_duplicates(["c6", "dt"], keep="last").reset_index(drop=True)
    sfc["adj_mult"] = np.where(sfc["close"] > 0, sfc["adj_close"] / sfc["close"], 1.0)
    cal_all = sorted(sfc["dt"].unique().tolist())

    c6_a, dt_a = sfc["c6"].to_numpy(), sfc["dt"].to_numpy()
    op_a, hi_a, lo_a = sfc["open"].to_numpy(float), sfc["high"].to_numpy(float), sfc["low"].to_numpy(float)
    cl_a, pc_a, am_a = sfc["close"].to_numpy(float), sfc["pre_close"].to_numpy(float), sfc["adj_mult"].to_numpy(float)
    ac_a = sfc["adj_close"].to_numpy(float)
    iz_a, yz_a, dt_f = sfc["is_zt"].fillna(False).to_numpy(bool), sfc["is_yizi"].fillna(False).to_numpy(bool), sfc["is_dt"].fillna(False).to_numpy(bool)
    st_a = sfc["is_st"].fillna(False).to_numpy(bool)
    zd_a = sfc["zdjk_active"].fillna(False).to_numpy(bool)
    rg_a = sfc["reg_letter_10d"].fillna(0).to_numpy(int)
    tx_a = sfc["tox_90d"].fillna(False).to_numpy(bool)
    or_a = sfc["open_ret"].fillna(0.0).to_numpy(float)
    amt_a = sfc["amt_yi"].fillna(0.0).to_numpy(float)
    mkt_a = sfc["mkt"].astype(str).to_numpy()

    n = len(c6_a)
    chg = np.flatnonzero(c6_a[1:] != c6_a[:-1]) + 1
    starts, ends = np.concatenate(([0], chg)), np.concatenate((chg, [n]))
    stk: dict[str, dict[str, Any]] = {}
    for s, e in zip(starts, ends):
        c6 = str(c6_a[s])
        dts = dt_a[s:e]
        stk[c6] = {
            "dates": dts, "d2i": {str(d): i for i, d in enumerate(dts)},
            "open": op_a[s:e], "high": hi_a[s:e], "low": lo_a[s:e], "close": cl_a[s:e],
            "pre_close": pc_a[s:e], "adj_mult": am_a[s:e], "adj_close": ac_a[s:e],
            "is_zt": iz_a[s:e], "is_yizi": yz_a[s:e], "is_dt": dt_f[s:e], "is_st": st_a[s:e],
            "amt_yi": amt_a[s:e], "mkt": str(mkt_a[e - 1]),
        }

    open_map: dict[tuple[str, str], float] = {}
    close_map: dict[tuple[str, str], float] = {}
    row_map: dict[tuple[str, str], tuple] = {}
    for i in range(n):
        k = (str(c6_a[i]), str(dt_a[i]))
        open_map[k] = float(op_a[i])
        close_map[k] = float(cl_a[i])
        row_map[k] = (
            float(pc_a[i]), float(op_a[i]), bool(iz_a[i]), bool(st_a[i]),
            bool(zd_a[i]), int(rg_a[i]), bool(tx_a[i]), float(or_a[i]), str(mkt_a[i]),
        )

    hs_raw = json.loads(HS300_JSON.read_text(encoding="utf-8"))["sh000300"]
    hs_s = pd.Series({str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in hs_raw.items()}).sort_index().pct_change().fillna(0.0)
    return {
        "stk": stk, "open_map": open_map, "close_map": close_map, "row_map": row_map,
        "cal_all": cal_all, "hs300_map": {str(k): float(v) for k, v in hs_s.items()},
    }


def _pack_clean_5m(
    df_sub: pd.DataFrame, open_map: dict[tuple[str, str], float], close_map: dict[tuple[str, str], float],
    out: dict[tuple[str, str], np.ndarray], check_close: bool = True,
) -> dict[str, Any]:
    if df_sub.empty:
        return {"kept": 0, "bad_len": 0, "bad_open": 0, "bad_close": 0, "open_gt1": 0, "vol_ratio_med": np.nan}
    d = df_sub.copy()
    if "dt" in d.columns and "date" not in d.columns:
        d = d.rename(columns={"dt": "date"})
    d["c6"] = d["c6"].astype(str).str.zfill(6)
    d["date"] = d["date"].astype(str).str[:10]
    d = d.sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
    subv = d[(d["volume"] > 0) & (d["close"] > 0)]
    vol_ratio = float((subv["amount"] / (subv["volume"] * subv["close"])).median()) if not subv.empty else np.nan
    c6_v, dt_v = d["c6"].to_numpy(), d["date"].to_numpy()
    mat = d[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
    n = len(c6_v)
    chg = np.flatnonzero((c6_v[1:] != c6_v[:-1]) | (dt_v[1:] != dt_v[:-1])) + 1
    starts, ends = np.concatenate(([0], chg)), np.concatenate((chg, [n]))
    kept = bad_len = bad_open = bad_close = open_gt1 = 0
    for s, e in zip(starts, ends):
        if e - s != 48:
            bad_len += 1
            continue
        k = (str(c6_v[s]), str(dt_v[s]))
        so, sc = open_map.get(k, 0.0), close_map.get(k, 0.0)
        if so <= 0:
            bad_open += 1
            continue
        od = abs(mat[s, 1] - so) / so
        if od > 0.01:
            open_gt1 += 1
        if od > 0.02:
            bad_open += 1
            continue
        if check_close and sc > 0 and abs(mat[e - 1, 4] - sc) / sc > 0.02:
            bad_close += 1
            continue
        if k not in out:
            out[k] = mat[s:e]
            kept += 1
    return {
        "kept": kept, "bad_len": bad_len, "bad_open": bad_open,
        "bad_close": bad_close, "open_gt1": open_gt1, "vol_ratio_med": round(vol_ratio, 6) if np.isfinite(vol_ratio) else np.nan,
    }


def load_5m_warehouses(open_map: dict[tuple[str, str], float], close_map: dict[tuple[str, str], float], need_c6: set[str] | None = None) -> dict[str, Any]:
    cols = ["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]
    w2_df = pd.read_parquet(W2_LOW_PQ, columns=cols)
    w2_df["c6"] = w2_df["c6"].astype(str).str.zfill(6)
    if need_c6 is not None:
        w2_df = w2_df[w2_df["c6"].isin(need_c6)].copy()
    w2_bars: dict[tuple[str, str], np.ndarray] = {}
    au_w2 = _pack_clean_5m(w2_df, open_map, close_map, w2_bars, check_close=True)

    m5_df = pd.read_parquet(MAIN_5M_PQ, columns=cols)
    m5_df["c6"] = m5_df["c6"].astype(str).str.zfill(6)
    if need_c6 is not None:
        m5_df = m5_df[m5_df["c6"].isin(need_c6)].copy()
    m5_bars: dict[tuple[str, str], np.ndarray] = {}
    au_m5 = _pack_clean_5m(m5_df, open_map, close_map, m5_bars, check_close=True)

    w2m5_bars = dict(w2_bars)
    for k, v in m5_bars.items():
        if k not in w2m5_bars:
            w2m5_bars[k] = v

    sub2_bars: dict[tuple[str, str], np.ndarray] = {}
    if SUB2_5M_PKL.exists():
        sub2_raw = pickle.load(open(SUB2_5M_PKL, "rb"))
        for k_raw, v_df in sub2_raw.items():
            c6, bd = str(k_raw[0]).zfill(6), str(k_raw[2])[:10]
            if (need_c6 is not None and c6 not in need_c6) or (c6, bd) in w2m5_bars or not isinstance(v_df, pd.DataFrame) or v_df.empty:
                continue
            vd = v_df[v_df["date"].astype(str).str[:10] == bd].copy()
            if len(vd) != 48:
                continue
            vd["hhmm_int"] = vd["hhmm"].astype(str).str.replace(":", "", regex=False).astype(int)
            vd["c6"] = c6
            _pack_clean_5m(vd, open_map, close_map, sub2_bars, check_close=True)

    extra_unb: dict[tuple[str, str], np.ndarray] = {}
    for ep in EXTRA_UNB_PQS:
        if not ep.exists():
            continue
        edf = pd.read_parquet(ep, columns=cols)
        edf["c6"] = edf["c6"].astype(str).str.zfill(6)
        if need_c6 is not None:
            edf = edf[edf["c6"].isin(need_c6)].copy()
        _pack_clean_5m(edf, open_map, close_map, extra_unb, check_close=True)

    return {
        "w2": w2_bars, "m5": m5_bars, "w2m5": w2m5_bars,
        "sub2": sub2_bars, "extra_unb": extra_unb,
        "audit": {"w2": au_w2, "m5": au_m5, "w2m5_total": len(w2m5_bars), "sub2_added": len(sub2_bars), "extra_unb_total": len(extra_unb)},
    }

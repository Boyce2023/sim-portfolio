#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b4_data.py — Gate 0 hygiene, PIT daily features, market breadth & 5m store for P1_C_LAIWUYING."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_intraday_5m_entries_20261211/wave2b4_laiwuying_5m"
QUEUE_PQ = SIM / "data/wave2_5m_backfill_queue_astock.parquet"
LWY_5M_PQ = SIM / "data/wave2_laiwuying_5m_pit.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
BREADTH_PQ = SIM / "data/feature_store/mkt_breadth_daily_pit.parquet"
HS300_JSON = SIM / "scripts/s44_index_klines_cache.json"
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"


def load_hs300_cal_breadth() -> tuple[dict[str, float], list[str], pd.DataFrame]:
    raw = json.loads(HS300_JSON.read_text(encoding="utf-8"))["sh000300"]
    hs_s = pd.Series({str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}).sort_index()
    hs_ret = hs_s.pct_change().fillna(0.0)
    hs300_map = {str(k): float(v) for k, v in hs_ret.items()}
    cal_df = pd.read_parquet(SFC_PQ, columns=["date"])
    cal_all = sorted(cal_df["date"].astype(str).str[:10].unique().tolist())
    mb = pd.read_parquet(BREADTH_PQ, columns=["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"])
    mb["date"] = mb["date"].astype(str).str[:10]
    mb = mb.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    return hs300_map, cal_all, mb


def load_queue_laiwuying() -> pd.DataFrame:
    q = pd.read_parquet(QUEUE_PQ)
    qd = q[q["pool_tags"].astype(str).str.contains("P1_C_LAIWUYING", na=False)].copy()
    qd["c6"] = qd["c6"].astype(str).str.zfill(6)
    qd["date"] = qd["date"].astype(str).str[:10]
    qd = qd.drop_duplicates(["c6", "date"], keep="first").sort_values(["date", "c6"], kind="mergesort").reset_index(drop=True)
    return qd


def load_sfc_pit_for_codes(codes: set[str]) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, dict[tuple[str, str], float]]]:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close",
        "ret", "open_ret", "amt_yi", "amt_20d_mean", "float_mv_yi",
        "ret_5d", "ret_10d", "ret_20d", "dist_ma20",
        "is_zt", "is_yizi", "is_dt", "zdjk_active", "reg_letter_10d", "tox_90d",
        "lhb_listed", "lhb_youzi_net_yi", "lhb_lasa_buy_pct", "lhb_inst_net_yi",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc = sfc.sort_values(["c6", "date"], kind="mergesort").drop_duplicates(["c6", "date"], keep="last").reset_index(drop=True)
    clean_cs = (~sfc["is_st"].fillna(False)) & (sfc["listed_days"].fillna(0) > 20)
    sfc["ret20_pct_rk"] = sfc["ret_20d"].where(clean_cs).groupby(sfc["date"]).rank(pct=True)

    sfc = sfc[sfc["c6"].isin(codes)].copy().reset_index(drop=True)
    sfc["adj_mult"] = np.where(sfc["close"] > 0, sfc["adj_close"] / sfc["close"], 1.0)
    sfc["amt_ratio_20d"] = np.where(sfc["amt_20d_mean"] > 0, sfc["amt_yi"] / sfc["amt_20d_mean"], np.nan)
    g = sfc.groupby("c6", sort=False)
    sfc["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    sfc["ma10_adj"] = g["adj_close"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    sfc["ma20_adj"] = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    shift_cols = [
        "date", "is_st", "ret", "amt_yi", "amt_20d_mean", "amt_ratio_20d", "float_mv_yi",
        "ret_10d", "ret_20d", "ret20_pct_rk", "dist_ma20", "is_zt", "adj_close",
        "ma5_adj", "ma10_adj", "ma20_adj", "zdjk_active", "reg_letter_10d", "tox_90d",
        "lhb_listed", "lhb_youzi_net_yi", "lhb_lasa_buy_pct", "lhb_inst_net_yi",
    ]
    for c in shift_cols:
        sfc[f"t1_{c}"] = g[c].shift(1)
    sfc["t2_amt_ratio_20d"] = g["amt_ratio_20d"].shift(2)
    sfc["today_adj_mult_pit"] = np.where(
        (sfc["pre_close"] > 0) & sfc["t1_adj_close"].notna(),
        sfc["t1_adj_close"] / sfc["pre_close"],
        sfc["adj_mult"],
    )
    stk = _build_stk_dict(sfc)
    open_map = {(str(r.c6), str(r.date)): float(r.open) for r in sfc[["c6", "date", "open"]].itertuples(index=False)}
    close_map = {(str(r.c6), str(r.date)): float(r.close) for r in sfc[["c6", "date", "close"]].itertuples(index=False)}
    return sfc, stk, {"open": open_map, "close": close_map}


def _build_stk_dict(sfc: pd.DataFrame) -> dict[str, dict[str, Any]]:
    stk: dict[str, dict[str, Any]] = {}
    c6_a = sfc["c6"].to_numpy()
    dt_a = sfc["date"].to_numpy()
    n = len(c6_a)
    chg = np.flatnonzero(c6_a[1:] != c6_a[:-1]) + 1
    starts, ends = np.concatenate(([0], chg)), np.concatenate((chg, [n]))
    op_a = sfc["open"].to_numpy(float)
    hi_a = sfc["high"].to_numpy(float)
    lo_a = sfc["low"].to_numpy(float)
    cl_a = sfc["close"].to_numpy(float)
    pc_a = sfc["pre_close"].to_numpy(float)
    am_a = sfc["adj_mult"].to_numpy(float)
    ac_a = sfc["adj_close"].to_numpy(float)
    ma5_a = sfc["ma5_adj"].to_numpy(float)
    iz_a = sfc["is_zt"].fillna(False).to_numpy(bool)
    idt_a = sfc["is_dt"].fillna(False).to_numpy(bool)
    iyz_a = sfc["is_yizi"].fillna(False).to_numpy(bool)
    mkt_a = sfc["mkt"].astype(str).to_numpy()
    for s, e in zip(starts, ends):
        c6 = str(c6_a[s])
        dts = dt_a[s:e]
        stk[c6] = {
            "dates": dts, "d2i": {str(d): i for i, d in enumerate(dts)},
            "open": op_a[s:e], "high": hi_a[s:e], "low": lo_a[s:e], "close": cl_a[s:e],
            "pre_close": pc_a[s:e], "adj_mult": am_a[s:e], "adj_close": ac_a[s:e],
            "ma5_adj": ma5_a[s:e],
            "is_zt": iz_a[s:e], "is_dt": idt_a[s:e], "is_yizi": iyz_a[s:e],
            "mkt": str(mkt_a[e - 1]),
        }
    return stk


def load_clean_laiwuying_5m(px_maps: dict[str, dict[tuple[str, str], float]]) -> tuple[dict[tuple[str, str], np.ndarray], dict[str, Any]]:
    p5 = pd.read_parquet(LWY_5M_PQ, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
    p5["c6"] = p5["c6"].astype(str).str.zfill(6)
    p5["date"] = p5["date"].astype(str).str[:10]
    p5 = p5.sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
    subv = p5[(p5["volume"] > 0) & (p5["close"] > 0)]
    vol_ratio_med = float((subv["amount"] / (subv["volume"] * subv["close"])).median())
    c6_v = p5["c6"].to_numpy()
    dt_v = p5["date"].to_numpy()
    mat = p5[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
    n = len(c6_v)
    chg = np.flatnonzero((c6_v[1:] != c6_v[:-1]) | (dt_v[1:] != dt_v[:-1])) + 1
    starts, ends = np.concatenate(([0], chg)), np.concatenate((chg, [n]))
    open_map, close_map = px_maps["open"], px_maps["close"]
    bars: dict[tuple[str, str], np.ndarray] = {}
    bad_len, bad_open, bad_close = 0, 0, 0
    for s, e in zip(starts, ends):
        k = (str(c6_v[s]), str(dt_v[s]))
        if e - s != 48:
            bad_len += 1
            continue
        so, sc = open_map.get(k, 0.0), close_map.get(k, 0.0)
        if so <= 0 or abs(mat[s, 1] - so) / so > 0.02:
            bad_open += 1
            continue
        if sc <= 0 or abs(mat[e - 1, 4] - sc) / sc > 0.02:
            bad_close += 1
            continue
        bars[k] = mat[s:e]
    audit = {
        "raw_rows": int(n), "raw_pairs": int(len(starts)), "kept_pairs": int(len(bars)),
        "bad_len_cnt": int(bad_len), "open_diff_gt2_cnt": int(bad_open),
        "close_diff_gt2_cnt": int(bad_close), "vol_unit_amt_over_vc_med": round(vol_ratio_med, 6),
    }
    return bars, audit

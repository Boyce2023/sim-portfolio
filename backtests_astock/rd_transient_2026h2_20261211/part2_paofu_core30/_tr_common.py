#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_tr_common.py — Strict PIT daily features, SW2 ranks, breadth & unified 5m loader."""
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
OUT_DIR = SIM / "backtests_astock/rd_transient_2026h2_20261211/part2_paofu_core30"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
BREADTH_PQ = SIM / "data/feature_store/mkt_breadth_daily_pit.parquet"
QUEUE_PQ = SIM / "data/wave2_5m_backfill_queue_astock.parquet"
HS300_JSON = SIM / "scripts/s44_index_klines_cache.json"
CB_DIR = SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb"
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
W2B2_CACHE = SIM / "backtests_astock/rd_intraday_5m_entries_20261211/wave2b2_paofu_20cm_5m/step1_cache.pkl"

FIVE_M_FILES = [
    ("paofu_20cm", SIM / "data/wave2_paofu_20cm_5m_pit.parquet"),
    ("core30_dip", SIM / "data/wave2_core30_dip_5m_pit.parquet"),
    ("astock2", SIM / "data/wave2_astock2_5m_pit.parquet"),
    ("all_strat", SIM / "data/all_strategies_5m_complete_pit.parquet"),
    ("intraday", SIM / "data/wave2_intraday_5m_pit.parquet"),
    ("laiwuying", SIM / "data/wave2_laiwuying_5m_pit.parquet"),
    ("s45_lowopen", SIM / "data/wave2_s45_lowopen_5m_pit.parquet"),
]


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


def _build_stk_dict(sfc: pd.DataFrame) -> dict[str, dict[str, Any]]:
    stk: dict[str, dict[str, Any]] = {}
    c6_a, dt_a = sfc["c6"].to_numpy(), sfc["date"].to_numpy()
    n = len(c6_a)
    chg = np.flatnonzero(c6_a[1:] != c6_a[:-1]) + 1
    starts, ends = np.concatenate(([0], chg)), np.concatenate((chg, [n]))
    op_a, hi_a, lo_a, cl_a = sfc["open"].to_numpy(float), sfc["high"].to_numpy(float), sfc["low"].to_numpy(float), sfc["close"].to_numpy(float)
    pc_a, am_a, ac_a = sfc["pre_close"].to_numpy(float), sfc["adj_mult"].to_numpy(float), sfc["adj_close"].to_numpy(float)
    ma5_a, ma10_a = sfc["ma5_adj"].to_numpy(float), sfc["ma10_adj"].to_numpy(float)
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
            "ma5_adj": ma5_a[s:e], "ma10_adj": ma10_a[s:e],
            "is_zt": iz_a[s:e], "is_dt": idt_a[s:e], "is_yizi": iyz_a[s:e],
            "mkt": str(mkt_a[e - 1]),
        }
    return stk


def load_sfc_pit_window(start_date: str = "2024-10-01", end_date: str = "2026-12-10") -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, dict[tuple[str, str], float]]]:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close",
        "ret", "open_ret", "amt_yi", "amt_20d_mean", "float_mv_yi",
        "ret_5d", "ret_10d", "ret_20d", "dist_ma5", "dist_ma20",
        "is_zt", "is_yizi", "is_dt", "zdjk_active", "reg_letter_10d", "tox_90d",
        "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt", "margin_elig",
    ]
    sfc = pd.read_parquet(
        SFC_PQ, columns=cols,
        filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", start_date), ("date", "<=", end_date)],
    )
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc = sfc.sort_values(["c6", "date"], kind="mergesort").drop_duplicates(["c6", "date"], keep="last").reset_index(drop=True)
    sfc["adj_mult"] = np.where(sfc["close"] > 0, sfc["adj_close"] / sfc["close"], 1.0)
    sfc["amt_ratio_20d"] = np.where(sfc["amt_20d_mean"] > 0, sfc["amt_yi"] / sfc["amt_20d_mean"], np.nan)
    clean_cs = (~sfc["is_st"].fillna(True)) & (sfc["listed_days"].fillna(0) >= 20)
    sfc["ret20_pct_rk"] = sfc["ret_20d"].where(clean_cs).groupby(sfc["date"]).rank(pct=True)
    sfc["amt_pct_rk"] = sfc["amt_yi"].where(clean_cs).groupby(sfc["date"]).rank(pct=True)
    g = sfc.groupby("c6", sort=False)
    sfc["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    sfc["ma10_adj"] = g["adj_close"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    sfc["ma20_adj"] = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    for c in [
        "date", "is_st", "listed_days", "ret", "amt_yi", "amt_20d_mean", "amt_ratio_20d",
        "amt_pct_rk", "float_mv_yi", "ret_10d", "ret_20d", "ret20_pct_rk", "dist_ma20",
        "is_zt", "adj_close", "ma5_adj", "ma10_adj", "ma20_adj",
        "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt", "margin_elig",
        "zdjk_active", "reg_letter_10d", "tox_90d",
    ]:
        sfc[f"t1_{c}"] = g[c].shift(1)
    sfc["t2_ret"] = g["ret"].shift(2)
    sfc["t2_amt_yi"] = g["amt_yi"].shift(2)
    sfc["t2_amt_ratio_20d"] = g["amt_ratio_20d"].shift(2)
    sfc["today_adj_mult_pit"] = np.where(
        (sfc["pre_close"] > 0) & sfc["t1_adj_close"].notna(),
        sfc["t1_adj_close"] / sfc["pre_close"],
        sfc["adj_mult"],
    )
    stk = _build_stk_dict(sfc)
    op_m = dict(zip(zip(sfc["c6"], sfc["date"]), sfc["open"].astype(float)))
    cl_m = dict(zip(zip(sfc["c6"], sfc["date"]), sfc["close"].astype(float)))
    return sfc, stk, {"open": op_m, "close": cl_m}


def attach_sw2_t1_ranks(df: pd.DataFrame) -> pd.DataFrame:
    if str(CB_DIR) not in sys.path:
        sys.path.insert(0, str(CB_DIR))
    import _cb_common as cbc  # noqa: E402
    iv = cbc.load_sw2_pit_intervals()
    t2_rk = cbc.load_t2_sw2_ranks()
    sw2_l, rk_nb_l, rk_s4_l = [], [], []
    for c6, td1 in zip(df["c6"].astype(str), df["t1_date"].fillna("").astype(str)):
        td1 = td1[:10]
        s2 = cbc.lookup_sw2_pit(c6, td1, iv) if td1 else ""
        sw2_l.append(s2)
        rec = t2_rk.get((td1, s2))
        if rec is None:
            rk_nb_l.append(999); rk_s4_l.append(999)
        else:
            rk_nb_l.append(rec[0]); rk_s4_l.append(rec[1])
    out = df.copy()
    out["t1_sw2"] = sw2_l
    out["t1_sw2_rk_nb"] = rk_nb_l
    out["t1_sw2_rk_s4"] = rk_s4_l
    return out


def load_5m_union_dict(px_maps: dict[str, dict[tuple[str, str], float]], min_date: str = "2024-12-01") -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], str], dict[str, Any]]:
    open_map, close_map = px_maps["open"], px_maps["close"]
    bars: dict[tuple[str, str], np.ndarray] = {}
    srcs: dict[tuple[str, str], str] = {}
    stats: dict[str, int] = {}
    for tag, fp in FIVE_M_FILES:
        p5 = pd.read_parquet(fp, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
        p5["date"] = p5["date"].astype(str).str[:10]
        p5 = p5[(p5["date"] >= min_date) & (p5["date"] <= "2026-12-10")]
        if p5.empty:
            continue
        p5["c6"] = p5["c6"].astype(str).str.zfill(6)
        p5 = p5.sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
        c6_v, dt_v = p5["c6"].to_numpy(), p5["date"].to_numpy()
        mat = p5[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
        chg = np.flatnonzero((c6_v[1:] != c6_v[:-1]) | (dt_v[1:] != dt_v[:-1])) + 1
        starts, ends = np.concatenate(([0], chg)), np.concatenate((chg, [len(c6_v)]))
        added = 0
        for s, e in zip(starts, ends):
            k = (str(c6_v[s]), str(dt_v[s]))
            if k in bars or e - s != 48:
                continue
            so, sc = open_map.get(k, 0.0), close_map.get(k, 0.0)
            if so <= 0 or abs(mat[s, 1] - so) / so > 0.02 or sc <= 0 or abs(mat[e - 1, 4] - sc) / sc > 0.02:
                continue
            bars[k] = mat[s:e]
            srcs[k] = tag
            added += 1
        stats[tag] = added
    return bars, srcs, {"total_clean_5m_pairs": len(bars), "added_by_source": stats}

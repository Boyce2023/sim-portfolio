#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b2_data.py — Gate 0 hygiene, PIT daily features, SW2 T-1 ranks & 5m store."""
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
OUT_DIR = SIM / "backtests_astock/rd_intraday_5m_entries_20261211/wave2b2_paofu_20cm_5m"
QUEUE_PQ = SIM / "data/wave2_5m_backfill_queue_astock.parquet"
PAOFU_5M_PQ = SIM / "data/wave2_paofu_20cm_5m_pit.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
HS300_JSON = SIM / "scripts/s44_index_klines_cache.json"
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
CB_DIR = SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb"


def load_hs300_and_cal() -> tuple[dict[str, float], list[str]]:
    raw = json.loads(HS300_JSON.read_text(encoding="utf-8"))["sh000300"]
    hs_s = pd.Series({str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}).sort_index()
    hs_ret = hs_s.pct_change().fillna(0.0)
    hs300_map = {str(k): float(v) for k, v in hs_ret.items()}
    cal_df = pd.read_parquet(SFC_PQ, columns=["date"])
    cal_all = sorted(cal_df["date"].astype(str).str[:10].unique().tolist())
    return hs300_map, cal_all


def load_sfc_20cm_pit() -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[tuple[str, str], float]]:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "amt_20d_mean", "float_mv_yi",
        "ret_5d", "ret_10d", "ret_20d", "dist_ma5", "dist_ma20",
        "is_zt", "is_yizi", "is_dt", "zdjk_active", "reg_letter_10d", "tox_90d",
        "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt", "margin_elig",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols, filters=[("mkt", "==", "20cm")])
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc = sfc.sort_values(["c6", "date"], kind="mergesort").drop_duplicates(["c6", "date"], keep="last").reset_index(drop=True)
    sfc["adj_mult"] = np.where(sfc["close"] > 0, sfc["adj_close"] / sfc["close"], 1.0)
    g = sfc.groupby("c6", sort=False)
    sfc["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    sfc["ma10_adj"] = g["adj_close"].transform(lambda s: s.rolling(10, min_periods=10).mean())
    sfc["ma20_adj"] = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    shift_cols = [
        "date", "is_st", "listed_days", "ret", "amt_yi", "amt_20d_mean", "float_mv_yi",
        "ret_10d", "ret_20d", "is_zt", "adj_close", "ma5_adj", "ma10_adj", "ma20_adj",
        "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt", "margin_elig",
        "zdjk_active", "reg_letter_10d", "tox_90d",
    ]
    for c in shift_cols:
        sfc[f"t1_{c}"] = g[c].shift(1)
    sfc["t2_amt_yi"] = g["amt_yi"].shift(2)

    stk: dict[str, dict[str, Any]] = {}
    open_map: dict[tuple[str, str], float] = {}
    close_map: dict[tuple[str, str], float] = {}
    c6_a = sfc["c6"].to_numpy()
    dt_a = sfc["date"].to_numpy()
    n = len(c6_a)
    chg = np.flatnonzero(c6_a[1:] != c6_a[:-1]) + 1
    starts, ends = np.concatenate(([0], chg)), np.concatenate((chg, [n]))
    op_a, hi_a, lo_a, cl_a = sfc["open"].to_numpy(float), sfc["high"].to_numpy(float), sfc["low"].to_numpy(float), sfc["close"].to_numpy(float)
    pc_a, am_a, ac_a, ma5_a = sfc["pre_close"].to_numpy(float), sfc["adj_mult"].to_numpy(float), sfc["adj_close"].to_numpy(float), sfc["ma5_adj"].to_numpy(float)
    iz_a, idt_a, iyz_a = sfc["is_zt"].fillna(False).to_numpy(bool), sfc["is_dt"].fillna(False).to_numpy(bool), sfc["is_yizi"].fillna(False).to_numpy(bool)
    ret_a = sfc["ret"].to_numpy(float)
    for s, e in zip(starts, ends):
        c6 = str(c6_a[s])
        dts = dt_a[s:e]
        stk[c6] = {
            "dates": dts, "d2i": {str(d): i for i, d in enumerate(dts)},
            "open": op_a[s:e], "high": hi_a[s:e], "low": lo_a[s:e], "close": cl_a[s:e],
            "pre_close": pc_a[s:e], "adj_mult": am_a[s:e], "adj_close": ac_a[s:e],
            "ma5_adj": ma5_a[s:e], "is_zt": iz_a[s:e], "is_dt": idt_a[s:e],
            "is_yizi": iyz_a[s:e], "ret": ret_a[s:e],
        }
    for i in range(n):
        k = (str(c6_a[i]), str(dt_a[i]))
        open_map[k] = float(op_a[i])
        close_map[k] = float(cl_a[i])
    return sfc, stk, {"open": open_map, "close": close_map}


def attach_sw2_t1_ranks(df: pd.DataFrame) -> pd.DataFrame:
    if str(CB_DIR) not in sys.path:
        sys.path.insert(0, str(CB_DIR))
    import _cb_common as cbc  # noqa: E402
    iv = cbc.load_sw2_pit_intervals()
    t2_rk = cbc.load_t2_sw2_ranks()
    sw2_l, rk_nb_l, rk_s4_l, sc_nb_l = [], [], [], []
    for r in df.itertuples(index=False):
        td1 = str(r.t1_date)[:10] if pd.notna(r.t1_date) else ""
        s2 = cbc.lookup_sw2_pit(str(r.c6), td1, iv) if td1 else ""
        sw2_l.append(s2)
        rec = t2_rk.get((td1, s2))
        if rec is None:
            rk_nb_l.append(999); rk_s4_l.append(999); sc_nb_l.append(np.nan)
        else:
            rk_nb_l.append(rec[0]); rk_s4_l.append(rec[1]); sc_nb_l.append(rec[2])
    out = df.copy()
    out["t1_sw2"] = sw2_l
    out["t1_sw2_rk_nb"] = rk_nb_l
    out["t1_sw2_rk_s4"] = rk_s4_l
    out["t1_sw2_sc_nb"] = sc_nb_l
    return out


def load_clean_paofu_5m(px_maps: dict[str, dict[tuple[str, str], float]]) -> tuple[dict[tuple[str, str], np.ndarray], dict[str, Any]]:
    p5 = pd.read_parquet(PAOFU_5M_PQ, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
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
        "raw_rows": int(n), "raw_pairs": int(len(starts)),
        "kept_pairs": int(len(bars)), "bad_len_cnt": int(bad_len),
        "open_diff_gt2_cnt": int(bad_open), "close_diff_gt2_cnt": int(bad_close),
        "vol_unit_amt_over_vc_med": round(vol_ratio_med, 6),
    }
    return bars, audit


def load_queue_paofu() -> pd.DataFrame:
    q = pd.read_parquet(QUEUE_PQ)
    p20 = q[q["pool_tags"].astype(str).str.contains("P1_B2_PAOFU_20CM", na=False)].copy()
    p20["c6"] = p20["c6"].astype(str).str.zfill(6)
    p20["date"] = p20["date"].astype(str).str[:10]
    p20 = p20.drop_duplicates(["c6", "date"], keep="first").sort_values(["date", "c6"], kind="mergesort").reset_index(drop=True)
    return p20

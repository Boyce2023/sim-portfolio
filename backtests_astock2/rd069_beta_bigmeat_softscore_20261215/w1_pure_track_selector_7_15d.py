#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD069 第1路：纯赛道选拔与7至15日上涨速度实证（含周末长图结构错位与资金迁徙，零个股/零卖点/零死硬门）。"""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio" / "data"
FS_DIR = DATA_DIR / "feature_store"
RD064_DIR = ROOT / "sim-portfolio" / "backtests_astock2" / "rd064_wave_leader_engine_20261214"
OUT_DIR = ROOT / "sim-portfolio" / "backtests_astock2" / "rd069_beta_bigmeat_softscore_20261215"

SFC_PQ = FS_DIR / "stock_flow_chip_pit.parquet"
DL2_PQ = RD064_DIR / "daily_l2_ignition_5y_pit.parquet"
ELO_PQ = RD064_DIR / "stock_wave_elo_pit_5y.parquet"
MAINLINE_PQ = FS_DIR / "mainline_reflexivity_pit.parquet"
ZSXQ_STK_PQ = FS_DIR / "zsxq_stock_pit_features.parquet"
ZSXQ_THM_PQ = FS_DIR / "zsxq_theme_pit_features.parquet"
SW_PQ = DATA_DIR / "v3_deps" / "sw_2021_pit_clean.parquet"
IDX_JSON = ROOT / "sim-portfolio" / "backtests_astock" / "sandbox_lab" / "index_klines_5y_cache.json"

REPORT_MD = OUT_DIR / "w1_pure_track_report.md"
SUMMARY_JSON = OUT_DIR / "w1_pure_track_summary.json"

TRUNC_DATE = "2024-12-31"
WINDOWS: list[tuple[str, str, str]] = [
    ("全期 2021至2026", "2021-04-01", "2026-12-14"),
    ("DEV21至25", "2021-04-01", "2025-12-31"),
    ("近3年 2024至2026", "2024-01-01", "2026-12-14"),
    ("2026 OOS", "2026-01-01", "2026-12-14"),
    ("26H2 去7月", "2026-08-01", "2026-12-14"),
]
METHOD_NAMES: tuple[str, ...] = (
    "主线动量加涨停广度",
    "资金反身性与强一致",
    "持续政策主线识别",
    "低位新点火主线",
    "综合主线速度总榜",
    "结构错位与资金迁徙",
)


def _rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(r / (1024.0 * 1024.0)) if sys.platform == "darwin" else float(r / 1024.0)


def _free_mem() -> None:
    gc.collect()
    try:
        pa.default_memory_pool().release_unused()
    except Exception:
        pass


def _roll_sum(mat: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(mat, np.nan, dtype=np.float64)
    cs = np.cumsum(np.where(np.isfinite(mat), mat, 0.0), axis=0)
    out[w - 1 :] = cs[w - 1 :] - np.vstack([np.zeros((1, mat.shape[1])), cs[:-w]])
    return out


def _roll_mean(mat: np.ndarray, w: int) -> np.ndarray:
    cnt = np.isfinite(mat).astype(np.float64)
    cs = np.cumsum(np.where(np.isfinite(mat), mat, 0.0), axis=0)
    cc = np.cumsum(cnt, axis=0)
    s = np.full_like(mat, np.nan, dtype=np.float64)
    c = np.full_like(mat, np.nan, dtype=np.float64)
    s[w - 1 :] = cs[w - 1 :] - np.vstack([np.zeros((1, mat.shape[1])), cs[:-w]])
    c[w - 1 :] = cc[w - 1 :] - np.vstack([np.zeros((1, mat.shape[1])), cc[:-w]])
    return np.where(c >= max(1, w // 2), s / np.maximum(c, 1.0), np.nan)


def _causal_nav(r1: np.ndarray) -> np.ndarray:
    T, K = r1.shape
    nav = np.full((T, K), np.nan, dtype=np.float64)
    cur = np.ones(K, dtype=np.float64)
    started = np.zeros(K, dtype=bool)
    for t in range(T):
        fin = np.isfinite(r1[t])
        started |= fin
        cur = np.where(fin, cur * (1.0 + np.where(fin, r1[t], 0.0)), cur)
        nav[t] = np.where(started, cur, np.nan)
    return nav


def _cs_pct_neutral(mat: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    m = np.where(valid_mask, mat, np.nan)
    rk = pd.DataFrame(m).rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    return np.where(valid_mask & np.isnan(rk), 0.5, rk)


def _load_csi300_returns(dates: list[str]) -> np.ndarray:
    c3_map = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    ser = pd.Series({str(k)[:10]: float(v) for k, v in c3_map.items()}).sort_index()
    r_ser = ser / ser.shift(1) - 1.0
    return r_ser.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)


def _load_sw_pit_map(cutoff: str | None) -> pd.DataFrame:
    sw = pq.read_table(SW_PQ, columns=["code", "industry_code", "sw2", "start_date", "is_sw2021"]).to_pandas()
    if cutoff:
        sw = sw[sw["start_date"].astype(str).str[:10] <= cutoff].copy()
    sw21 = sw[sw["is_sw2021"]]
    sw14 = sw[~sw["is_sw2021"]]
    sw21_top = sw21.sort_values(["code", "start_date"]).drop_duplicates("code", keep="first")[["code", "sw2"]].rename(columns={"sw2": "sw2_21"})
    sw14_top = sw14.sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    m_xw = sw14_top.merge(sw21_top, on="code", how="inner")
    xwalk = dict(zip(m_xw["industry_code"], m_xw["sw2_21"]))
    sw["sw2_res"] = sw["sw2"].fillna(sw["industry_code"].map(xwalk))
    sw = sw[sw["sw2_res"].notna()][["code", "start_date", "sw2_res"]].copy()
    sw["dt_ts"] = pd.to_datetime(sw["start_date"])
    sw = sw.rename(columns={"code": "code6"}).sort_values(["dt_ts", "code6"]).reset_index(drop=True)
    return sw[["dt_ts", "code6", "sw2_res"]]


def load_pit_track_agg(cutoff: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Streamed year-by-year PIT aggregation (peak RAM <1.2GB) for L2 and L1 tracks."""
    elo_flt = [("as_of_date", "<=", cutoff)] if cutoff else None
    elo = pq.read_table(
        ELO_PQ,
        columns=["as_of_date", "code6", "l1_id", "l2_id", "stock_ml_rank"],
        filters=elo_flt,
    ).to_pandas()
    elo = elo[elo["stock_ml_rank"] == 1][["as_of_date", "code6", "l1_id", "l2_id"]].copy()
    elo["dt_ts"] = pd.to_datetime(elo["as_of_date"])
    elo = elo.sort_values(["dt_ts", "code6"]).reset_index(drop=True)[["dt_ts", "code6", "l1_id", "l2_id"]]

    sw_map = _load_sw_pit_map(cutoff)

    mr_flt: list[tuple[str, str, Any]] = [("theme_layer", "==", "SW2")]
    if cutoff:
        mr_flt.append(("trade_date", "<=", cutoff))
    mr_sw2 = pq.read_table(
        MAINLINE_PQ,
        columns=["trade_date", "theme_id", "F_news_delta_5d", "F_ir_z60", "F_broker_z60", "F_spiral_break_alert"],
        filters=mr_flt,
    ).to_pandas().rename(columns={"theme_id": "sw2_res"})

    max_yr = int(cutoff[:4]) if cutoff else 2026
    zstk_all: pd.DataFrame | None = None
    if max_yr >= 2025:
        z_flt = [("trade_date", "<=", cutoff)] if cutoff else None
        zstk_all = pq.read_table(
            ZSXQ_STK_PQ,
            columns=["trade_date", "code6", "eod_avail_flag", "eod_all_z60", "eod_minutes_cnt", "eod_order_cat_cnt"],
            filters=z_flt,
        ).to_pandas().rename(columns={"trade_date": "date"})

    l2_parts: list[pd.DataFrame] = []
    l1_parts: list[pd.DataFrame] = []
    for yr in range(2021, max_yr + 1):
        y0 = f"{yr}-01-01"
        y1 = min(cutoff, f"{yr}-12-31") if cutoff else f"{yr}-12-31"
        if y0 > y1:
            continue
        sfc = pq.read_table(
            SFC_PQ,
            columns=[
                "date", "code6", "mkt", "is_st", "listed_days", "ret", "amt_yi", "amt_20d_mean",
                "is_yizi", "lhb_inst_net_1d_yi", "lhb_lasa_buy_pct", "rzjme_yi", "fund_hold_pct_float",
            ],
            filters=[("date", ">=", y0), ("date", "<=", y1)],
        ).to_pandas()
        if sfc.empty:
            continue
        sfc = sfc[(sfc["mkt"] != "30cm") & (~sfc["is_st"]) & (sfc["listed_days"] >= 60)].copy()
        sfc["dt_ts"] = pd.to_datetime(sfc["date"])
        sfc = sfc.sort_values(["dt_ts", "code6"]).reset_index(drop=True)
        sfc = pd.merge_asof(sfc, elo, on="dt_ts", by="code6", direction="backward")
        sfc = pd.merge_asof(sfc, sw_map, on="dt_ts", by="code6", direction="backward")
        sfc = sfc[sfc["l2_id"].notna()].copy()

        mr_yr = mr_sw2[(mr_sw2["trade_date"] >= y0) & (mr_sw2["trade_date"] <= y1)]
        sfc = sfc.merge(
            mr_yr,
            left_on=["date", "sw2_res"],
            right_on=["trade_date", "sw2_res"],
            how="left",
        )
        if yr >= 2025 and zstk_all is not None:
            zy = zstk_all[(zstk_all["date"] >= y0) & (zstk_all["date"] <= y1)]
            sfc = sfc.merge(zy, on=["date", "code6"], how="left")
        else:
            sfc["eod_avail_flag"] = np.int8(0)
            sfc["eod_all_z60"] = np.float32(0.0)
            sfc["eod_minutes_cnt"] = np.float32(0.0)
            sfc["eod_order_cat_cnt"] = np.float32(0.0)

        is_big = (sfc["amt_20d_mean"].fillna(0.0) >= 3.0) | (sfc["amt_yi"] >= 5.0)
        sfc["big_up"] = (is_big & (sfc["ret"] > 0.005)).astype(np.float32)
        sfc["big_dn"] = (is_big & (sfc["ret"] < -0.005)).astype(np.float32)
        sfc["yz_amt"] = np.where(sfc["is_yizi"].fillna(False), sfc["amt_yi"], 0.0).astype(np.float32)
        sfc["inst_net"] = sfc["lhb_inst_net_1d_yi"].fillna(0.0).astype(np.float32)
        sfc["rzj_net"] = sfc["rzjme_yi"].fillna(0.0).astype(np.float32)
        sfc["lasa"] = sfc["lhb_lasa_buy_pct"].fillna(0.0).astype(np.float32)

        agg_spec = dict(
            inst_net=("inst_net", "sum"),
            rzj_net=("rzj_net", "sum"),
            lasa_mean=("lasa", "mean"),
            fh_mean=("fund_hold_pct_float", "mean"),
            big_up=("big_up", "sum"),
            big_dn=("big_dn", "sum"),
            yz_amt=("yz_amt", "sum"),
            news_d5=("F_news_delta_5d", "mean"),
            ir_z60=("F_ir_z60", "mean"),
            brk_z60=("F_broker_z60", "mean"),
            sp_brk=("F_spiral_break_alert", "mean"),
            z_avail=("eod_avail_flag", "max"),
            z_all=("eod_all_z60", "mean"),
            z_min=("eod_minutes_cnt", "sum"),
            z_ord=("eod_order_cat_cnt", "sum"),
        )
        l2_parts.append(sfc.groupby(["date", "l2_id"], sort=False).agg(**agg_spec).reset_index().rename(columns={"date": "trade_date"}))
        l1_parts.append(sfc.groupby(["date", "l1_id"], sort=False).agg(**agg_spec).reset_index().rename(columns={"date": "trade_date"}))
        del sfc, mr_yr
        _free_mem()

    del elo, sw_map, mr_sw2, zstk_all
    _free_mem()
    return pd.concat(l2_parts, ignore_index=True), pd.concat(l1_parts, ignore_index=True)


def compute_6_track_scores(
    r1: np.ndarray,
    tw_r1: np.ndarray,
    ex1: np.ndarray,
    ex5: np.ndarray,
    l1_ex5: np.ndarray,
    amt: np.ndarray,
    amt_surge: np.ndarray,
    breadth: np.ndarray,
    zt_cnt: np.ndarray,
    ge5_cnt: np.ndarray,
    mcnt: np.ndarray,
    inst_net: np.ndarray,
    rzj_net: np.ndarray,
    lasa_m: np.ndarray,
    fh_m: np.ndarray,
    big_net: np.ndarray,
    yz_amt: np.ndarray,
    news_d5: np.ndarray,
    ir_z60: np.ndarray,
    brk_z60: np.ndarray,
    sp_brk: np.ndarray,
    z_avail: np.ndarray,
    z_all: np.ndarray,
    z_min: np.ndarray,
    z_ord: np.ndarray,
    mkt_r1: np.ndarray,
    pert_weights: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute all 6 pure continuous Chinese-named soft-scoring track methods (zero hard gates)."""
    T, K = r1.shape
    valid = np.isfinite(r1) & (mcnt >= 1)

    nav = _causal_nav(r1)
    r3 = np.full((T, K), np.nan, dtype=np.float64)
    r3[3:] = nav[3:] / nav[:-3] - 1.0
    r20 = np.full((T, K), np.nan, dtype=np.float64)
    r20[20:] = nav[20:] / nav[:-20] - 1.0
    r60 = np.full((T, K), np.nan, dtype=np.float64)
    r60[60:] = nav[60:] / nav[:-60] - 1.0
    r20_p3 = np.full((T, K), np.nan, dtype=np.float64)
    r20_p3[3:] = r20[:-3]
    r60_p3 = np.full((T, K), np.nan, dtype=np.float64)
    r60_p3[3:] = r60[:-3]
    ex5_p1 = np.full((T, K), np.nan, dtype=np.float64)
    ex5_p1[1:] = ex5[:-1]

    hi60 = pd.DataFrame(nav).rolling(60, min_periods=20).max().to_numpy(dtype=np.float64)
    lo60 = pd.DataFrame(nav).rolling(60, min_periods=20).min().to_numpy(dtype=np.float64)
    pos60 = (nav - lo60) / np.maximum(hi60 - lo60, 1e-6)
    pos60_p3 = np.full((T, K), np.nan, dtype=np.float64)
    pos60_p3[3:] = pos60[:-3]

    mkt_nav = np.cumprod(1.0 + np.where(np.isfinite(mkt_r1), mkt_r1, 0.0))
    mkt_r3 = np.full(T, np.nan, dtype=np.float64)
    mkt_r3[3:] = mkt_nav[3:] / mkt_nav[:-3] - 1.0
    ex3 = r3 - mkt_r3[:, None]

    tot_amt = np.nansum(amt, axis=1, keepdims=True)
    amt_share = amt / np.maximum(tot_amt, 1.0)
    amt_sh_2d = _roll_mean(amt_share, 2)
    amt_sh_2d_chg = np.full((T, K), np.nan, dtype=np.float64)
    amt_sh_2d_chg[2:] = amt_sh_2d[2:] - amt_sh_2d[:-2]
    amt_sh_ma20 = _roll_mean(amt_share, 20)
    amt_sh_2v20 = amt_sh_2d / np.maximum(amt_sh_ma20, 1e-6) - 1.0
    amt_sh_10v20 = _roll_mean(amt_share, 10) / np.maximum(amt_sh_ma20, 1e-6) - 1.0

    zt_r = zt_cnt / np.maximum(mcnt, 1.0)
    ge5_r = ge5_cnt / np.maximum(mcnt, 1.0)
    zt_r_3d = _roll_sum(zt_cnt, 3) / np.maximum(mcnt, 1.0)
    ge5_r_3d = _roll_sum(ge5_cnt, 3) / np.maximum(mcnt, 1.0)
    zt_sum20 = _roll_sum(zt_cnt, 20) / np.maximum(mcnt, 1.0)

    inst_2d_yi = _roll_sum(inst_net, 2)
    inst_2d_r = inst_2d_yi / np.maximum(_roll_sum(amt, 2), 1.0)
    inst_10d_r = _roll_sum(inst_net, 10) / np.maximum(_roll_sum(amt, 10), 1.0)
    rzj_2d_r = _roll_sum(rzj_net, 2) / np.maximum(_roll_sum(amt, 2), 1.0)
    yz_sh_2d = _roll_sum(yz_amt, 2) / np.maximum(_roll_sum(amt, 2), 1.0)

    tw_spread_1d = tw_r1 - r1
    tw_spread_2d = _roll_mean(tw_spread_1d, 2)
    tw_spread_5d = _roll_mean(tw_spread_1d, 5)
    breadth_5d = _roll_mean(breadth, 5)
    breadth_10d = _roll_mean(breadth, 10)
    amt_surge_3d = _roll_mean(amt_surge, 3)
    ex_pos_15d = _roll_mean((ex1 > 0).astype(np.float64), 15)

    p_ex5 = _cs_pct_neutral(ex5, valid)
    p_ex5_p1 = _cs_pct_neutral(ex5_p1, valid)
    p_ex1 = _cs_pct_neutral(ex1, valid)
    p_ex3 = _cs_pct_neutral(ex3, valid)
    p_l1_ex5 = _cs_pct_neutral(l1_ex5, valid)
    p_zt_cnt = _cs_pct_neutral(zt_cnt, valid)
    p_zt_r = _cs_pct_neutral(zt_r, valid)
    p_ge5_cnt = _cs_pct_neutral(ge5_cnt, valid)
    p_ge5_r = _cs_pct_neutral(ge5_r, valid)
    p_amt_surge = _cs_pct_neutral(amt_surge, valid)
    p_amt_surge_3d = _cs_pct_neutral(amt_surge_3d, valid)
    p_inst_2d = _cs_pct_neutral(inst_2d_r, valid)
    p_inst_2d_yi = _cs_pct_neutral(inst_2d_yi, valid)
    p_inst_10d = _cs_pct_neutral(inst_10d_r, valid)
    p_rzj_2d = _cs_pct_neutral(rzj_2d_r, valid)
    p_amt_sh = _cs_pct_neutral(amt_share, valid)
    p_sh_2d_chg = _cs_pct_neutral(amt_sh_2d_chg, valid)
    p_sh_2v20 = _cs_pct_neutral(amt_sh_2v20, valid)
    p_sh_10v20 = _cs_pct_neutral(amt_sh_10v20, valid)
    p_br5 = _cs_pct_neutral(breadth_5d, valid)
    p_br10 = _cs_pct_neutral(breadth_10d, valid)
    p_tw1 = _cs_pct_neutral(tw_spread_1d, valid)
    p_tw2 = _cs_pct_neutral(tw_spread_2d, valid)
    p_tw5 = _cs_pct_neutral(tw_spread_5d, valid)
    p_lasa = _cs_pct_neutral(lasa_m, valid)
    p_fh = _cs_pct_neutral(fh_m, valid)
    p_r20 = _cs_pct_neutral(r20, valid)
    p_r60 = _cs_pct_neutral(r60, valid)
    p_r20_p3 = _cs_pct_neutral(r20_p3, valid)
    p_r60_p3 = _cs_pct_neutral(r60_p3, valid)
    p_pos60_p3 = _cs_pct_neutral(pos60_p3, valid)
    p_zt_3d = _cs_pct_neutral(zt_r_3d, valid)
    p_ge5_3d = _cs_pct_neutral(ge5_r_3d, valid)
    p_zt_sum20 = _cs_pct_neutral(zt_sum20, valid)
    p_ex_pos15 = _cs_pct_neutral(ex_pos_15d, valid)
    p_big_net = _cs_pct_neutral(big_net, valid)
    p_yz_sh = _cs_pct_neutral(yz_sh_2d, valid)
    p_sp_brk = _cs_pct_neutral(sp_brk, valid)

    cat_base = (_cs_pct_neutral(news_d5, valid) + _cs_pct_neutral(ir_z60, valid) + _cs_pct_neutral(brk_z60, valid)) / 3.0
    z_ok = z_avail > 0.5
    cat_zsxq = (_cs_pct_neutral(z_all, valid) + _cs_pct_neutral(z_min, valid) + _cs_pct_neutral(z_ord, valid)) / 3.0
    p_cat_mix = np.where(z_ok, 0.5 * cat_base + 0.5 * cat_zsxq, cat_base)

    one_day_flash = np.maximum(0.0, _cs_pct_neutral(np.abs(ex1), valid) - p_br5)
    rel_pen = 0.25 * (1.0 - np.clip(mcnt / 10.0, 0.20, 1.0))

    def _w(m_name: str, idx: int, base_val: float) -> float:
        if pert_weights is None or m_name not in pert_weights:
            return base_val
        return base_val * float(pert_weights[m_name][idx])

    s1 = (
        _w("主线动量加涨停广度", 0, 0.30) * p_ex5
        + _w("主线动量加涨停广度", 1, 0.25) * (0.5 * p_zt_cnt + 0.5 * p_zt_r)
        + _w("主线动量加涨停广度", 2, 0.25) * (0.5 * p_ge5_cnt + 0.5 * p_ge5_r)
        + _w("主线动量加涨停广度", 3, 0.20) * p_amt_surge
        - rel_pen
    )
    s2 = (
        _w("资金反身性与强一致", 0, 0.25) * p_inst_2d
        + _w("资金反身性与强一致", 1, 0.20) * p_sh_2v20
        + _w("资金反身性与强一致", 2, 0.20) * p_br5
        + _w("资金反身性与强一致", 3, 0.15) * p_ge5_r
        + _w("资金反身性与强一致", 4, 0.15) * p_tw1
        + _w("资金反身性与强一致", 5, 0.05) * p_rzj_2d
        - _w("资金反身性与强一致", 6, 0.10) * p_lasa
        - _w("资金反身性与强一致", 7, 0.15) * p_r20
        - rel_pen
    )
    s3 = (
        _w("持续政策主线识别", 0, 0.22) * p_br10
        + _w("持续政策主线识别", 1, 0.22) * p_l1_ex5
        + _w("持续政策主线识别", 2, 0.18) * p_inst_10d
        + _w("持续政策主线识别", 3, 0.15) * p_sh_10v20
        + _w("持续政策主线识别", 4, 0.13) * p_tw5
        + _w("持续政策主线识别", 5, 0.10) * p_ex_pos15
        - _w("持续政策主线识别", 6, 0.15) * one_day_flash
        - _w("持续政策主线识别", 7, 0.15) * p_fh
        - _w("持续政策主线识别", 8, 0.12) * p_r60
        - rel_pen
    )
    s4 = (
        _w("低位新点火主线", 0, 0.225) * (1.0 - p_pos60_p3)
        + _w("低位新点火主线", 1, 0.225) * (1.0 - p_r20_p3)
        + _w("低位新点火主线", 2, 0.165) * p_ex3
        + _w("低位新点火主线", 3, 0.1375) * p_zt_3d
        + _w("低位新点火主线", 4, 0.1375) * p_ge5_3d
        + _w("低位新点火主线", 5, 0.11) * p_amt_surge_3d
        - _w("低位新点火主线", 6, 0.10) * p_r60_p3
        - rel_pen
    )
    s5 = (
        _w("综合主线速度总榜", 0, 0.20) * p_l1_ex5
        + _w("综合主线速度总榜", 1, 0.16) * p_ex1
        + _w("综合主线速度总榜", 2, 0.16) * p_br5
        + _w("综合主线速度总榜", 3, 0.14) * p_inst_2d
        + _w("综合主线速度总榜", 4, 0.12) * p_ge5_r
        + _w("综合主线速度总榜", 5, 0.10) * p_tw1
        + _w("综合主线速度总榜", 6, 0.12) * (1.0 - p_pos60_p3)
        + _w("综合主线速度总榜", 7, 0.15) * (1.0 - p_fh)
        - _w("综合主线速度总榜", 8, 0.14) * p_lasa
        - _w("综合主线速度总榜", 9, 0.15) * p_zt_sum20
        - _w("综合主线速度总榜", 10, 0.10) * p_r60
        - rel_pen
    )

    # 6. 结构错位与资金迁徙 (直接翻译周末长图4大维度)
    dim1_flow = 0.65 * p_sh_2d_chg + 0.35 * p_amt_sh
    dim2_inst = 0.45 * p_big_net + 0.30 * p_inst_2d_yi + 0.25 * p_inst_2d
    dim3_clean = 0.40 * p_tw2 + 0.30 * (1.0 - p_ex5_p1) + 0.15 * (1.0 - p_yz_sh) + 0.15 * (1.0 - p_sp_brk)
    dim4_cat = p_cat_mix
    s6 = (
        _w("结构错位与资金迁徙", 0, 0.25) * dim1_flow
        + _w("结构错位与资金迁徙", 1, 0.35) * dim2_inst
        + _w("结构错位与资金迁徙", 2, 0.30) * dim3_clean
        + _w("结构错位与资金迁徙", 3, 0.10) * dim4_cat
        - rel_pen
    )

    scores = {
        "主线动量加涨停广度": np.where(valid, s1, np.nan),
        "资金反身性与强一致": np.where(valid, s2, np.nan),
        "持续政策主线识别": np.where(valid, s3, np.nan),
        "低位新点火主线": np.where(valid, s4, np.nan),
        "综合主线速度总榜": np.where(valid, s5, np.nan),
        "结构错位与资金迁徙": np.where(valid, s6, np.nan),
    }
    return scores, valid


def _build_universe_matrices(
    df: pd.DataFrame,
    id_col: str,
    name_col: str,
    r1_col: str,
    tw_r1_col: str,
    ex1_col: str,
    ex5_col: str,
    l1_ex5_col: str,
    amt_col: str,
    amt_surge_col: str,
    breadth_col: str,
    zt_col: str,
    ge5_col: str,
    mcnt_col: str,
) -> dict[str, Any]:
    df = df.sort_values(["trade_date", id_col]).reset_index(drop=True)
    dates = sorted(df["trade_date"].unique().tolist())
    ids = sorted(df[id_col].unique().tolist())
    id_names = df.groupby(id_col)[name_col].last().reindex(ids).to_dict()
    d2i = {d: i for i, d in enumerate(dates)}
    k2i = {k: i for i, k in enumerate(ids)}
    T, K = len(dates), len(ids)
    ti = df["trade_date"].map(d2i).to_numpy(dtype=np.int32)
    ki = df[id_col].map(k2i).to_numpy(dtype=np.int32)

    def piv(col: str, fill: float = np.nan) -> np.ndarray:
        a = np.full((T, K), fill, dtype=np.float64)
        a[ti, ki] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        return a

    mkt_r1 = df.groupby("trade_date")["mkt_ew_r1"].first().reindex(dates).to_numpy(dtype=np.float64)
    c3_r1 = _load_csi300_returns(dates)
    big_net = piv("big_up", 0.0) - piv("big_dn", 0.0)

    return {
        "dates": dates, "ids": ids, "names": id_names, "T": T, "K": K,
        "r1": piv(r1_col), "tw_r1": piv(tw_r1_col), "ex1": piv(ex1_col),
        "ex5": piv(ex5_col), "l1_ex5": piv(l1_ex5_col),
        "amt": piv(amt_col, 0.0), "amt_surge": piv(amt_surge_col),
        "breadth": piv(breadth_col), "zt_cnt": piv(zt_col, 0.0),
        "ge5_cnt": piv(ge5_col, 0.0), "mcnt": piv(mcnt_col, 0.0),
        "inst_net": piv("inst_net", 0.0), "rzj_net": piv("rzj_net", 0.0),
        "lasa_m": piv("lasa_mean", 0.0), "fh_m": piv("fh_mean"),
        "big_net": big_net, "yz_amt": piv("yz_amt", 0.0),
        "news_d5": piv("news_d5", 0.0), "ir_z60": piv("ir_z60", 0.0),
        "brk_z60": piv("brk_z60", 0.0), "sp_brk": piv("sp_brk", 0.0),
        "z_avail": piv("z_avail", 0.0), "z_all": piv("z_all", 0.0),
        "z_min": piv("z_min", 0.0), "z_ord": piv("z_ord", 0.0),
        "mkt_r1": mkt_r1, "c3_r1": c3_r1,
    }


def compute_forward_arrays(
    r1: np.ndarray,
    mkt_r1: np.ndarray,
    c3_r1: np.ndarray,
    horizons: tuple[int, ...] = (7, 10, 15),
    offsets: tuple[int, ...] = (1, 2),
) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    T, K = r1.shape
    out: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for off in offsets:
        for H in horizons:
            cum = np.full((T, K), np.nan, dtype=np.float64)
            peak = np.full((T, K), np.nan, dtype=np.float64)
            mkt_c = np.full(T, np.nan, dtype=np.float64)
            c3_c = np.full(T, np.nan, dtype=np.float64)
            for t in range(T - off - H + 1):
                sl = r1[t + off : t + off + H]
                valid = np.isfinite(sl).all(axis=0)
                path = np.cumprod(1.0 + np.where(np.isfinite(sl), sl, 0.0), axis=0) - 1.0
                cum[t] = np.where(valid, path[-1], np.nan)
                peak[t] = np.where(valid, np.max(path, axis=0), np.nan)
                mkt_c[t] = float(np.prod(1.0 + mkt_r1[t + off : t + off + H]) - 1.0)
                c3_c[t] = float(np.prod(1.0 + c3_r1[t + off : t + off + H]) - 1.0)
            out[(off, H)] = {"cum": cum, "peak": peak, "mkt": mkt_c, "c3": c3_c}
    return out


def evaluate_scores_table(
    dates: list[str],
    scores: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    fwd: dict[tuple[int, int], dict[str, np.ndarray]],
    horizons: tuple[int, ...] = (7, 10, 15),
    topks: tuple[int, ...] = (1, 3, 5),
    offsets: tuple[int, ...] = (1, 2),
) -> list[dict[str, Any]]:
    d_arr = np.array(dates)
    records: list[dict[str, Any]] = []
    for off in offsets:
        off_label = "T+1起算" if off == 1 else "T+1收盘起算"
        for m_name in METHOD_NAMES:
            sc = scores[m_name]
            for H in horizons:
                f_obj = fwd[(off, H)]
                cum_m, pk_m, mkt_v, c3_v = f_obj["cum"], f_obj["peak"], f_obj["mkt"], f_obj["c3"]
                for win_name, lo, hi in WINDOWS:
                    t_idxs = np.flatnonzero((d_arr >= lo) & (d_arr <= hi))
                    day_data = []
                    for t in t_idxs:
                        ok = valid_mask[t] & np.isfinite(sc[t]) & np.isfinite(cum_m[t]) & np.isfinite(mkt_v[t])
                        if ok.sum() < 15:
                            continue
                        x = sc[t, ok]
                        y = cum_m[t, ok]
                        pk = pk_m[t, ok]
                        ord_i = np.argsort(-x, kind="mergesort")
                        rks = pd.Series(y).rank(pct=True).to_numpy(dtype=np.float64)
                        day_data.append((ord_i, y, pk, float(np.median(y)), float(mkt_v[t]), float(c3_v[t]), rks))
                    for topk in topks:
                        if not day_data:
                            continue
                        pick_r, pick_pk, med_r, ew_r, c3_r, pkrk, hit25 = [], [], [], [], [], [], []
                        for ord_i, y, pk, ym, mv, cv, rks in day_data:
                            sel = ord_i[:topk]
                            pick_r.append(float(np.mean(y[sel])))
                            pick_pk.append(float(np.mean(pk[sel])))
                            med_r.append(ym)
                            ew_r.append(mv)
                            c3_r.append(cv)
                            pkrk.append(float(np.mean(rks[sel]) * 100.0))
                            hit25.append(float(np.mean(rks[sel] >= 0.75) * 100.0))
                        pr_a = np.asarray(pick_r, dtype=np.float64)
                        pk_a = np.asarray(pick_pk, dtype=np.float64)
                        med_a = np.asarray(med_r, dtype=np.float64)
                        ew_a = np.asarray(ew_r, dtype=np.float64)
                        c3_a = np.asarray(c3_r, dtype=np.float64)
                        spd_a = (np.power(np.maximum(1.0 + pr_a, 1e-6), 1.0 / H) - 1.0) * 100.0
                        records.append({
                            "start_mode": off_label,
                            "method": m_name,
                            "topk": topk,
                            "horizon": H,
                            "window": win_name,
                            "n_days": len(pr_a),
                            "cum_ret_pct": round(float(np.mean(pr_a) * 100.0), 3),
                            "daily_speed_pct": round(float(np.mean(spd_a)), 4),
                            "peak_reach_pct": round(float(np.mean(pk_a) * 100.0), 3),
                            "pct_rank": round(float(np.mean(pkrk)), 2),
                            "hit_top25_pct": round(float(np.mean(hit25)), 2),
                            "ex_med_pct": round(float(np.mean(pr_a - med_a) * 100.0), 3),
                            "ex_ew_pct": round(float(np.mean(pr_a - ew_a) * 100.0), 3),
                            "ex_hs300_pct": round(float(np.mean(pr_a - c3_a) * 100.0), 3),
                            "win_vs_med_pct": round(float(np.mean(pr_a > med_a) * 100.0), 2),
                        })
    return records


def run_l2_and_l1(cutoff: str | None = None) -> dict[str, Any]:
    agg_l2, agg_l1 = load_pit_track_agg(cutoff=cutoff)
    dl2_flt = [("trade_date", "<=", cutoff)] if cutoff else None
    dl2 = pq.read_table(
        DL2_PQ,
        columns=[
            "trade_date", "l1_id", "l1_name", "l2_id", "l2_name", "member_cnt",
            "mkt_ew_r1", "daily_l2_r1", "daily_l2_tw_r1", "daily_l2_ex1",
            "daily_l2_ex5", "daily_l2_amt_yi", "daily_l2_amt_surge",
            "daily_l2_breadth_up", "daily_l2_zt_cnt", "daily_l2_ge5_cnt",
            "daily_l1_r1", "daily_l1_ex5",
        ],
        filters=dl2_flt,
    ).to_pandas()

    l2_df = dl2.merge(agg_l2, on=["trade_date", "l2_id"], how="left")
    l2_mat = _build_universe_matrices(
        l2_df, "l2_id", "l2_name", "daily_l2_r1", "daily_l2_tw_r1", "daily_l2_ex1",
        "daily_l2_ex5", "daily_l1_ex5", "daily_l2_amt_yi", "daily_l2_amt_surge",
        "daily_l2_breadth_up", "daily_l2_zt_cnt", "daily_l2_ge5_cnt", "member_cnt",
    )
    l2_scores, l2_valid = compute_6_track_scores(
        l2_mat["r1"], l2_mat["tw_r1"], l2_mat["ex1"], l2_mat["ex5"], l2_mat["l1_ex5"],
        l2_mat["amt"], l2_mat["amt_surge"], l2_mat["breadth"], l2_mat["zt_cnt"],
        l2_mat["ge5_cnt"], l2_mat["mcnt"], l2_mat["inst_net"], l2_mat["rzj_net"],
        l2_mat["lasa_m"], l2_mat["fh_m"], l2_mat["big_net"], l2_mat["yz_amt"],
        l2_mat["news_d5"], l2_mat["ir_z60"], l2_mat["brk_z60"], l2_mat["sp_brk"],
        l2_mat["z_avail"], l2_mat["z_all"], l2_mat["z_min"], l2_mat["z_ord"], l2_mat["mkt_r1"],
    )

    dl2["tw_amt"] = dl2["daily_l2_tw_r1"].fillna(0.0) * dl2["daily_l2_amt_yi"].fillna(0.0)
    dl2["up_cnt"] = dl2["daily_l2_breadth_up"].fillna(0.0) * dl2["member_cnt"].fillna(0.0)
    l1_df = (
        dl2.groupby(["trade_date", "l1_id", "l1_name"], sort=False)
        .agg(
            mkt_ew_r1=("mkt_ew_r1", "first"), l1_r1=("daily_l1_r1", "first"),
            l1_ex5=("daily_l1_ex5", "first"), l1_amt=("daily_l2_amt_yi", "sum"),
            l1_tw_amt=("tw_amt", "sum"), l1_zt=("daily_l2_zt_cnt", "sum"),
            l1_ge5=("daily_l2_ge5_cnt", "sum"), l1_mcnt=("member_cnt", "sum"),
            l1_up_cnt=("up_cnt", "sum"),
        )
        .reset_index()
    )
    l1_df["l1_tw_r1"] = l1_df["l1_tw_amt"] / np.maximum(l1_df["l1_amt"], 1e-6)
    l1_df["l1_ex1"] = l1_df["l1_r1"] - l1_df["mkt_ew_r1"]
    l1_df["l1_breadth"] = l1_df["l1_up_cnt"] / np.maximum(l1_df["l1_mcnt"], 1.0)
    l1_df = l1_df.sort_values(["l1_id", "trade_date"]).reset_index(drop=True)
    l1_amt_ma20 = l1_df.groupby("l1_id")["l1_amt"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    l1_df["l1_amt_surge"] = l1_df["l1_amt"] / np.maximum(l1_amt_ma20, 0.1)
    l1_df = l1_df.merge(agg_l1, on=["trade_date", "l1_id"], how="left")

    l1_mat = _build_universe_matrices(
        l1_df, "l1_id", "l1_name", "l1_r1", "l1_tw_r1", "l1_ex1",
        "l1_ex5", "l1_ex5", "l1_amt", "l1_amt_surge",
        "l1_breadth", "l1_zt", "l1_ge5", "l1_mcnt",
    )
    l1_scores, l1_valid = compute_6_track_scores(
        l1_mat["r1"], l1_mat["tw_r1"], l1_mat["ex1"], l1_mat["ex5"], l1_mat["l1_ex5"],
        l1_mat["amt"], l1_mat["amt_surge"], l1_mat["breadth"], l1_mat["zt_cnt"],
        l1_mat["ge5_cnt"], l1_mat["mcnt"], l1_mat["inst_net"], l1_mat["rzj_net"],
        l1_mat["lasa_m"], l1_mat["fh_m"], l1_mat["big_net"], l1_mat["yz_amt"],
        l1_mat["news_d5"], l1_mat["ir_z60"], l1_mat["brk_z60"], l1_mat["sp_brk"],
        l1_mat["z_avail"], l1_mat["z_all"], l1_mat["z_min"], l1_mat["z_ord"], l1_mat["mkt_r1"],
    )
    del dl2, l2_df, l1_df, agg_l2, agg_l1
    _free_mem()

    l2_fwd = compute_forward_arrays(l2_mat["r1"], l2_mat["mkt_r1"], l2_mat["c3_r1"])
    l1_fwd = compute_forward_arrays(l1_mat["r1"], l1_mat["mkt_r1"], l1_mat["c3_r1"])
    return {
        "l2_mat": l2_mat, "l2_scores": l2_scores, "l2_valid": l2_valid, "l2_fwd": l2_fwd,
        "l1_mat": l1_mat, "l1_scores": l1_scores, "l1_valid": l1_valid, "l1_fwd": l1_fwd,
    }


def _extract_layer_live_ranks(
    dates: list[str],
    ids: list[str],
    names: dict[str, str],
    sc_map: dict[str, np.ndarray],
    valid: np.ndarray,
    extra: dict[str, np.ndarray],
    target_date: str,
    primary_method: str,
    watch_ids: set[str],
) -> dict[str, Any]:
    t = dates.index(target_date)
    sc = sc_map[primary_method][t]
    ok = valid[t] & np.isfinite(sc)
    idx_v = np.flatnonzero(ok)
    ord_i = idx_v[np.argsort(-sc[idx_v])]
    rows = []
    for rk, ki in enumerate(ord_i, start=1):
        tid = ids[ki]
        item = {
            "rank": rk,
            "total": len(ord_i),
            "id": tid,
            "name": names[tid],
            "score": round(float(sc[ki]), 4),
        }
        for ek, ev in extra.items():
            v = float(ev[t, ki])
            item[ek] = round(v, 4) if np.isfinite(v) else None
        rows.append(item)
    return {
        "trade_date": target_date,
        "method": primary_method,
        "n_tracks": len(rows),
        "top8": rows[:8],
        "bottom5": rows[-5:],
        "watch_tracks": [r for r in rows if r["id"] in watch_ids],
    }


def run_mainline_reflexivity_crossval() -> dict[str, Any]:
    """Evaluate all 6 Chinese methods on mainline_reflexivity_pit (SUB_THEME & SW2). ZERO fwd_* read."""
    all_cols = pq.ParquetFile(MAINLINE_PQ).schema_arrow.names
    use_cols = [
        "trade_date", "theme_layer", "theme_id", "theme_name", "n_const",
        "amt_yi", "amt_share", "amt_surge_20d", "F_amt_share_2d_chg",
        "F_big_core_net", "F_zt_1d", "F_zt_breadth_2d", "F_20cm_elastic_cnt_2d",
        "F_lhb_inst_net_2d_yi", "F_rel_spread_ratio_2d", "F_rel_strength_1d",
        "F_rel_strength_2d", "theme_r1", "theme_rel_5d", "theme_rel_10d",
        "ex_5d_prior", "ex_10d_prior", "ext_yizi_amt_share",
        "F_news_delta_5d", "F_ir_z60", "F_broker_z60",
        "F_diffusion_new_5d", "F_diffusion_relay_5d", "F_news_to_flow_spiral",
        "F_spiral_break_alert", "score_track2_money", "score_t4_no_beacon",
    ]
    assert all(not c.startswith("fwd_") for c in use_cols)
    mr = pq.read_table(MAINLINE_PQ, columns=use_cols).to_pandas()
    zth = pq.read_table(
        ZSXQ_THM_PQ,
        columns=["trade_date", "theme_layer", "theme_id", "eod_avail_flag", "eod_all_z60", "eod_minutes_z60", "eod_order_cat_z60"],
    ).to_pandas()
    mr = mr.merge(zth, on=["trade_date", "theme_layer", "theme_id"], how="left")
    del zth
    _free_mem()

    mkt_map = (
        pq.read_table(DL2_PQ, columns=["trade_date", "mkt_ew_r1"])
        .to_pandas()
        .drop_duplicates("trade_date")
        .set_index("trade_date")["mkt_ew_r1"]
        .to_dict()
    )

    out: dict[str, Any] = {}
    sub_watch = {
        "SUB_HUMANOID_ROBOT", "SUB_AUTO_PARTS", "SUB_AI_CHIP_COMPUTE", "SUB_SEMI_EQUIP_MAT",
        "SUB_OPTICAL_CPO", "SUB_ENERGY_STORAGE_GRID", "SUB_BAIJIU", "SUB_FOOD_BEV_NEWCONSUME",
        "SUB_TRAVEL_AVIATION", "SUB_AI_AGENT_SAAS", "SUB_LIQUID_COOLING_DC_POWER",
    }
    sw2_watch = {
        "半导体", "酒店餐饮", "旅游及景区", "白酒Ⅱ", "汽车零部件", "电网设备", "通信设备", "自动化设备",
    }

    for lyr in ("SUB_THEME", "SW2"):
        sub = mr[mr["theme_layer"] == lyr].sort_values(["trade_date", "theme_id"]).reset_index(drop=True)
        dates = sorted(sub["trade_date"].unique().tolist())
        ids = sorted(sub["theme_id"].unique().tolist())
        names = sub.groupby("theme_id")["theme_name"].last().reindex(ids).to_dict()
        d2i = {d: i for i, d in enumerate(dates)}
        k2i = {k: i for i, k in enumerate(ids)}
        T, K = len(dates), len(ids)
        ti = sub["trade_date"].map(d2i).to_numpy(dtype=np.int32)
        ki = sub["theme_id"].map(k2i).to_numpy(dtype=np.int32)

        def piv(col: str, fill: float = np.nan) -> np.ndarray:
            a = np.full((T, K), fill, dtype=np.float64)
            a[ti, ki] = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=np.float64)
            return a

        r1 = piv("theme_r1")
        nc = piv("n_const", 0.0)
        valid = np.isfinite(r1) & (nc >= 3)
        rel_pen = 0.25 * (1.0 - np.clip(nc / 10.0, 0.20, 1.0))

        nav = _causal_nav(r1)
        r20 = np.full((T, K), np.nan, dtype=np.float64)
        r20[20:] = nav[20:] / nav[:-20] - 1.0
        r60 = np.full((T, K), np.nan, dtype=np.float64)
        r60[60:] = nav[60:] / nav[:-60] - 1.0
        r20_p3 = np.full((T, K), np.nan, dtype=np.float64)
        r20_p3[3:] = r20[:-3]
        hi60 = pd.DataFrame(nav).rolling(60, min_periods=20).max().to_numpy(dtype=np.float64)
        lo60 = pd.DataFrame(nav).rolling(60, min_periods=20).min().to_numpy(dtype=np.float64)
        pos60 = (nav - lo60) / np.maximum(hi60 - lo60, 1e-6)
        pos60_p3 = np.full((T, K), np.nan, dtype=np.float64)
        pos60_p3[3:] = pos60[:-3]

        amt_yi = piv("amt_yi", 1.0)
        amt_sh = piv("amt_share", 0.0)
        sh_chg2 = piv("F_amt_share_2d_chg", 0.0)
        big_net = piv("F_big_core_net", 0.0)
        inst2_yi = piv("F_lhb_inst_net_2d_yi", 0.0)
        inst2_r = inst2_yi / np.maximum(amt_yi, 1.0)
        ex5p = piv("ex_5d_prior", 0.0)
        ex10p = piv("ex_10d_prior", 0.0)
        yz_sh = piv("ext_yizi_amt_share", 0.0)
        rel_sp2 = piv("F_rel_spread_ratio_2d", 0.0)
        brk = piv("F_spiral_break_alert", 0.0)
        rel5 = piv("theme_rel_5d")
        rel10 = piv("theme_rel_10d")
        zt1 = piv("F_zt_1d", 0.0)
        zt_b2 = piv("F_zt_breadth_2d", 0.0)
        el20 = piv("F_20cm_elastic_cnt_2d", 0.0)
        asurg = piv("amt_surge_20d")
        sc2 = piv("score_track2_money")
        sct4 = piv("score_t4_no_beacon")
        rel2d = piv("F_rel_strength_2d")
        rel1d = piv("F_rel_strength_1d")
        dif_rel = piv("F_diffusion_relay_5d")
        dif_new = piv("F_diffusion_new_5d")
        spiral = piv("F_news_to_flow_spiral")

        cat_base = (_cs_pct_neutral(piv("F_news_delta_5d", 0.0), valid) + _cs_pct_neutral(piv("F_ir_z60", 0.0), valid) + _cs_pct_neutral(piv("F_broker_z60", 0.0), valid)) / 3.0
        z_ok = piv("eod_avail_flag", 0.0) > 0.5
        cat_z = (_cs_pct_neutral(piv("eod_all_z60", 0.0), valid) + _cs_pct_neutral(piv("eod_minutes_z60", 0.0), valid) + _cs_pct_neutral(piv("eod_order_cat_z60", 0.0), valid)) / 3.0
        cat_mix = np.where(z_ok, 0.5 * cat_base + 0.5 * cat_z, cat_base)

        s1 = (
            0.35 * _cs_pct_neutral(rel5, valid)
            + 0.25 * _cs_pct_neutral(zt1 / np.maximum(nc, 1.0), valid)
            + 0.20 * _cs_pct_neutral(el20 / np.maximum(nc, 1.0), valid)
            + 0.20 * _cs_pct_neutral(asurg, valid)
            - rel_pen
        )
        s2 = (
            0.30 * _cs_pct_neutral(sc2, valid)
            + 0.20 * _cs_pct_neutral(sh_chg2, valid)
            + 0.20 * _cs_pct_neutral(inst2_r, valid)
            + 0.15 * _cs_pct_neutral(zt_b2, valid)
            + 0.15 * _cs_pct_neutral(rel2d, valid)
            - 0.15 * _cs_pct_neutral(ex10p, valid)
            - 0.10 * _cs_pct_neutral(brk, valid)
            - rel_pen
        )
        s3 = (
            0.25 * _cs_pct_neutral(dif_rel, valid)
            + 0.25 * _cs_pct_neutral(rel10, valid)
            + 0.20 * _cs_pct_neutral(spiral, valid)
            + 0.15 * _cs_pct_neutral(sct4, valid)
            + 0.15 * _cs_pct_neutral(inst2_r, valid)
            - 0.15 * _cs_pct_neutral(r60, valid)
            - rel_pen
        )
        s4 = (
            0.25 * (1.0 - _cs_pct_neutral(pos60_p3, valid))
            + 0.20 * (1.0 - _cs_pct_neutral(r20_p3, valid))
            + 0.25 * _cs_pct_neutral(dif_new, valid)
            + 0.15 * _cs_pct_neutral(rel1d, valid)
            + 0.15 * _cs_pct_neutral(asurg, valid)
            - rel_pen
        )
        s5 = (
            0.22 * _cs_pct_neutral(inst2_r, valid)
            + 0.20 * _cs_pct_neutral(dif_rel, valid)
            + 0.18 * _cs_pct_neutral(rel2d, valid)
            + 0.15 * _cs_pct_neutral(sct4, valid)
            + 0.15 * (1.0 - _cs_pct_neutral(pos60_p3, valid))
            + 0.10 * _cs_pct_neutral(el20 / np.maximum(nc, 1.0), valid)
            - 0.15 * _cs_pct_neutral(r60, valid)
            - 0.10 * _cs_pct_neutral(brk, valid)
            - rel_pen
        )
        dim1_flow = 0.65 * _cs_pct_neutral(sh_chg2, valid) + 0.35 * _cs_pct_neutral(amt_sh, valid)
        dim2_inst = 0.45 * _cs_pct_neutral(big_net, valid) + 0.30 * _cs_pct_neutral(inst2_yi, valid) + 0.25 * _cs_pct_neutral(inst2_r, valid)
        dim3_clean = 0.40 * _cs_pct_neutral(rel_sp2, valid) + 0.30 * (1.0 - _cs_pct_neutral(ex5p, valid)) + 0.15 * (1.0 - _cs_pct_neutral(yz_sh, valid)) + 0.15 * (1.0 - _cs_pct_neutral(brk, valid))
        s6 = 0.25 * dim1_flow + 0.35 * dim2_inst + 0.30 * dim3_clean + 0.10 * cat_mix - rel_pen

        sc_map = {
            "主线动量加涨停广度": np.where(valid, s1, np.nan),
            "资金反身性与强一致": np.where(valid, s2, np.nan),
            "持续政策主线识别": np.where(valid, s3, np.nan),
            "低位新点火主线": np.where(valid, s4, np.nan),
            "综合主线速度总榜": np.where(valid, s5, np.nan),
            "结构错位与资金迁徙": np.where(valid, s6, np.nan),
        }
        mkt_r1 = pd.Series(dates).map(mkt_map).fillna(0.0).to_numpy(dtype=np.float64)
        c3_r1 = _load_csi300_returns(dates)
        fwd = compute_forward_arrays(r1, mkt_r1, c3_r1, horizons=(7, 10, 15), offsets=(1,))
        out[lyr] = evaluate_scores_table(dates, sc_map, valid, fwd, horizons=(7, 10, 15), topks=(1, 3, 5), offsets=(1,))

        w_set = sub_watch if lyr == "SUB_THEME" else sw2_watch
        extra = {
            "amt_share_pct": amt_sh * 100.0,
            "amt_sh_2d_chg_pct": sh_chg2 * 100.0,
            "big_core_net": big_net,
            "inst_2d_yi": inst2_yi,
            "ex_5d_prior_pct": ex5p * 100.0,
            "r1_pct": r1 * 100.0,
        }
        out[f"{lyr}_live_20261211"] = _extract_layer_live_ranks(dates, ids, names, sc_map, valid, extra, "2026-12-11", "结构错位与资金迁徙", w_set)
        out[f"{lyr}_live_20261214"] = _extract_layer_live_ranks(dates, ids, names, sc_map, valid, extra, "2026-12-14", "结构错位与资金迁徙", w_set)
    del mr
    _free_mem()
    return out


def run_constituent_t1_open_crossval(l2_res: dict[str, Any]) -> list[dict[str, Any]]:
    """Streamed low-RAM verification of T+1 open buyable constituents inside Top-K tracks."""
    l2_mat = l2_res["l2_mat"]
    dates = l2_mat["dates"]
    ids = l2_mat["ids"]
    d2i = {d: i for i, d in enumerate(dates)}
    k2i = {k: i for i, k in enumerate(ids)}
    T = len(dates)

    elo = pq.read_table(ELO_PQ, columns=["as_of_date", "code6", "l2_id", "stock_ml_rank"]).to_pandas()
    elo = elo[elo["stock_ml_rank"] == 1][["as_of_date", "code6", "l2_id"]].copy()
    elo["dt_ts"] = pd.to_datetime(elo["as_of_date"])
    elo = elo.sort_values(["dt_ts", "code6"]).reset_index(drop=True)[["dt_ts", "code6", "l2_id"]]

    c_tbl = pq.read_table(SFC_PQ, columns=["code6", "mkt"], filters=[("date", ">=", dates[0])]).to_pandas()
    codes = sorted(c_tbl[c_tbl["mkt"] != "30cm"]["code6"].unique().tolist())
    del c_tbl
    _free_mem()

    c2j = {c: j for j, c in enumerate(codes)}
    N = len(codes)
    ao = np.full((T, N), np.nan, dtype=np.float32)
    ac_ff = np.full((T, N), np.nan, dtype=np.float32)
    ht = np.zeros((T, N), dtype=bool)
    buy_o = np.zeros((T, N), dtype=bool)
    sell_c = np.zeros((T, N), dtype=bool)
    clean_sig = np.zeros((T, N), dtype=bool)
    l2_idx_m = np.full((T, N), -1, dtype=np.int16)

    for yr in range(2021, 2027):
        y0 = max(dates[0], f"{yr}-01-01")
        y1 = f"{yr}-12-31"
        if y0 > dates[-1]:
            continue
        sfc = pq.read_table(
            SFC_PQ,
            columns=[
                "date", "code6", "mkt", "is_st", "listed_days",
                "open", "pre_close", "adj_close", "qfq_factor", "is_yizi", "is_dt",
            ],
            filters=[("date", ">=", y0), ("date", "<=", y1)],
        ).to_pandas()
        sfc = sfc[sfc["mkt"] != "30cm"].copy()
        if sfc.empty:
            continue
        sfc["dt_ts"] = pd.to_datetime(sfc["date"])
        sfc = sfc.sort_values(["dt_ts", "code6"]).reset_index(drop=True)
        sfc = pd.merge_asof(sfc, elo, on="dt_ts", by="code6", direction="backward")
        ti = sfc["date"].map(d2i).fillna(-1).to_numpy(dtype=np.int32)
        jj = sfc["code6"].map(c2j).fillna(-1).to_numpy(dtype=np.int32)
        ok_r = (ti >= 0) & (jj >= 0)
        sub = sfc[ok_r]
        ti, jj = ti[ok_r], jj[ok_r]

        qfq = np.where(sub["qfq_factor"].to_numpy(np.float64) > 0, sub["qfq_factor"].to_numpy(np.float64), 1.0)
        op_raw = sub["open"].to_numpy(np.float64)
        pc_raw = sub["pre_close"].to_numpy(np.float64)
        ac_raw = sub["adj_close"].to_numpy(np.float64)
        is_st = sub["is_st"].fillna(False).to_numpy(bool)
        is_yz = sub["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = sub["is_dt"].fillna(False).to_numpy(bool)
        is20 = (sub["mkt"] == "20cm").to_numpy(bool)
        ds_arr = sub["date"].to_numpy()
        lim = np.where(is_st, np.where(is20, 0.20, np.where(ds_arr < "2026-07-06", 0.05, 0.10)), np.where(is20, 0.20, 0.10))
        zt_px = np.floor(pc_raw * (1.0 + lim) * 100.0 + 0.5) / 100.0
        op_at_zt = (op_raw >= zt_px - 0.011) & ((op_raw / np.maximum(pc_raw, 1e-6) - 1.0) >= lim - 0.005)

        ht[ti, jj] = True
        ao[ti, jj] = (op_raw / qfq).astype(np.float32)
        ac_ff[ti, jj] = ac_raw.astype(np.float32)
        buy_o[ti, jj] = (~is_st) & (~is_yz) & (~op_at_zt) & (op_raw > 0)
        sell_c[ti, jj] = ~is_dt
        clean_sig[ti, jj] = (~is_st) & (sub["listed_days"].to_numpy(np.int32) >= 60)
        l2_idx_m[ti, jj] = sub["l2_id"].map(k2i).fillna(-1).to_numpy(dtype=np.int16)
        del sfc, sub
        _free_mem()

    del elo
    _free_mem()

    for t in range(1, T):
        m_na = np.isnan(ac_ff[t]) & np.isfinite(ac_ff[t - 1])
        if m_na.any():
            ac_ff[t, m_na] = ac_ff[t - 1, m_na]

    sell_px = np.full((T, N), np.nan, dtype=np.float32)
    cur_s = np.full(N, np.nan, dtype=np.float32)
    for t in range(T - 1, -1, -1):
        ok_s = ht[t] & sell_c[t] & np.isfinite(ac_ff[t])
        cur_s = np.where(ok_s, ac_ff[t], cur_s)
        sell_px[t] = cur_s

    d_arr = np.array(dates)
    valid_track = l2_res["l2_valid"]
    eval_methods = ("资金反身性与强一致", "综合主线速度总榜", "结构错位与资金迁徙")
    out: list[dict[str, Any]] = []

    for m_name in eval_methods:
        sc_m = l2_res["l2_scores"][m_name]
        for win_name, lo, hi in WINDOWS:
            t_idxs = np.flatnonzero((d_arr >= lo) & (d_arr <= hi))
            for H in (7, 10, 15):
                tk_rets: dict[int, list[float]] = {1: [], 3: [], 5: []}
                tk_mkts: dict[int, list[float]] = {1: [], 3: [], 5: []}
                for t in t_idxs:
                    if t + H >= T:
                        continue
                    ok_t = valid_track[t] & np.isfinite(sc_m[t])
                    if ok_t.sum() < 15:
                        continue
                    ok_stk = clean_sig[t] & buy_o[t + 1] & np.isfinite(ao[t + 1]) & np.isfinite(sell_px[t + H]) & (ao[t + 1] > 0)
                    if ok_stk.sum() < 100:
                        continue
                    r_stk = (sell_px[t + H, ok_stk] / ao[t + 1, ok_stk]) - 1.0
                    l2_stk = l2_idx_m[t, ok_stk]
                    m_day = float(np.mean(r_stk))
                    ord_l2 = np.flatnonzero(ok_t)[np.argsort(-sc_m[t, ok_t])]
                    for topk in (1, 3, 5):
                        sel_l2 = set(ord_l2[:topk].tolist())
                        in_sel = np.array([int(x) in sel_l2 for x in l2_stk], dtype=bool)
                        if in_sel.any():
                            tk_rets[topk].append(float(np.mean(r_stk[in_sel])))
                            tk_mkts[topk].append(m_day)
                for topk in (1, 3, 5):
                    ra = np.asarray(tk_rets[topk], dtype=np.float64)
                    ma = np.asarray(tk_mkts[topk], dtype=np.float64)
                    out.append({
                        "method": m_name,
                        "window": win_name,
                        "horizon": H,
                        "topk": topk,
                        "n_days": len(ra),
                        "t1o_const_ret_pct": round(float(np.mean(ra) * 100.0), 3) if len(ra) else np.nan,
                        "mkt_all_t1o_pct": round(float(np.mean(ma) * 100.0), 3) if len(ma) else np.nan,
                        "ex_mkt_t1o_pct": round(float(np.mean(ra - ma) * 100.0), 3) if len(ra) else np.nan,
                    })
    del ao, ac_ff, sell_px, ht, buy_o, sell_c, clean_sig, l2_idx_m
    _free_mem()
    return out


def run_truncation_audit(full_res: dict[str, Any]) -> dict[str, Any]:
    trunc_res = run_l2_and_l1(cutoff=TRUNC_DATE)
    f_mat, t_mat = full_res["l2_mat"], trunc_res["l2_mat"]
    t_len = len(t_mat["dates"])
    assert f_mat["dates"][:t_len] == t_mat["dates"], "Date grid mismatch on truncation"
    assert f_mat["ids"] == t_mat["ids"], "L2 ID grid mismatch on truncation"

    max_diff = 0.0
    rank_mismatch = 0
    for m_name in METHOD_NAMES:
        fs = full_res["l2_scores"][m_name][:t_len]
        ts = trunc_res["l2_scores"][m_name]
        both = np.isfinite(fs) & np.isfinite(ts)
        diff = float(np.max(np.abs(fs[both] - ts[both]))) if both.any() else 0.0
        max_diff = max(max_diff, diff)
        for ti in range(t_len):
            if np.isfinite(fs[ti]).sum() >= 15:
                f_top5 = tuple(np.argsort(-np.nan_to_num(fs[ti], nan=-1e9))[:5].tolist())
                t_top5 = tuple(np.argsort(-np.nan_to_num(ts[ti], nan=-1e9))[:5].tolist())
                if f_top5 != t_top5:
                    rank_mismatch += 1
    del trunc_res
    _free_mem()
    return {
        "trunc_date": TRUNC_DATE,
        "checked_dates": t_len,
        "max_abs_score_diff": max_diff,
        "top5_rank_mismatch_days": rank_mismatch,
        "passed": (max_diff == 0.0) and (rank_mismatch == 0),
    }


def run_mc50_perturbation(l2_res: dict[str, Any], n_runs: int = 50) -> list[dict[str, Any]]:
    l2_mat = l2_res["l2_mat"]
    fwd10 = l2_res["l2_fwd"][(1, 10)]
    cum10, mkt10 = fwd10["cum"], fwd10["mkt"]
    d_arr = np.array(l2_mat["dates"])
    rng = np.random.default_rng(20261215)

    w_counts = {
        "主线动量加涨停广度": 4,
        "资金反身性与强一致": 8,
        "持续政策主线识别": 9,
        "低位新点火主线": 7,
        "综合主线速度总榜": 11,
        "结构错位与资金迁徙": 4,
    }
    target_wins = [
        ("DEV21至25", "2021-04-01", "2025-12-31"),
        ("2026 OOS", "2026-01-01", "2026-12-14"),
        ("26H2 去7月", "2026-08-01", "2026-12-14"),
    ]
    store: dict[tuple[str, str], list[tuple[float, float]]] = {
        (m, w): [] for m in METHOD_NAMES for w, _, _ in target_wins
    }

    for _ in range(n_runs):
        pw = {m: rng.uniform(0.85, 1.15, size=cnt) for m, cnt in w_counts.items()}
        sc_p, valid_p = compute_6_track_scores(
            l2_mat["r1"], l2_mat["tw_r1"], l2_mat["ex1"], l2_mat["ex5"], l2_mat["l1_ex5"],
            l2_mat["amt"], l2_mat["amt_surge"], l2_mat["breadth"], l2_mat["zt_cnt"],
            l2_mat["ge5_cnt"], l2_mat["mcnt"], l2_mat["inst_net"], l2_mat["rzj_net"],
            l2_mat["lasa_m"], l2_mat["fh_m"], l2_mat["big_net"], l2_mat["yz_amt"],
            l2_mat["news_d5"], l2_mat["ir_z60"], l2_mat["brk_z60"], l2_mat["sp_brk"],
            l2_mat["z_avail"], l2_mat["z_all"], l2_mat["z_min"], l2_mat["z_ord"],
            l2_mat["mkt_r1"], pert_weights=pw,
        )
        for m in METHOD_NAMES:
            sc = sc_p[m]
            for w_name, lo, hi in target_wins:
                t_idxs = np.flatnonzero((d_arr >= lo) & (d_arr <= hi))
                ex_list, hit_list = [], []
                for t in t_idxs:
                    ok = valid_p[t] & np.isfinite(sc[t]) & np.isfinite(cum10[t]) & np.isfinite(mkt10[t])
                    if ok.sum() < 15:
                        continue
                    sel = np.argsort(-sc[t, ok])[:3]
                    y = cum10[t, ok]
                    ex_list.append(float(np.mean(y[sel]) - np.median(y)))
                    rks = pd.Series(y).rank(pct=True).to_numpy(dtype=np.float64)
                    hit_list.append(float(np.mean(rks[sel] >= 0.75) * 100.0))
                store[(m, w_name)].append((float(np.mean(ex_list) * 100.0), float(np.mean(hit_list))))

    rows = []
    for m in METHOD_NAMES:
        for w_name, _, _ in target_wins:
            vals = np.array(store[(m, w_name)], dtype=np.float64)
            ex_v, ht_v = vals[:, 0], vals[:, 1]
            rows.append({
                "method": m,
                "window": w_name,
                "ex_med10_p50_pct": round(float(np.median(ex_v)), 3),
                "ex_med10_p10_pct": round(float(np.percentile(ex_v, 10)), 3),
                "ex_med10_p90_pct": round(float(np.percentile(ex_v, 90)), 3),
                "hit25_p50_pct": round(float(np.median(ht_v)), 2),
                "pos_runs_of_50": int((ex_v > 0).sum()),
            })
    return rows


def extract_l2_live_boards(l2_res: dict[str, Any]) -> dict[str, Any]:
    l2_mat = l2_res["l2_mat"]
    dates, ids, names = l2_mat["dates"], l2_mat["ids"], l2_mat["names"]
    tot_amt = np.nansum(l2_mat["amt"], axis=1, keepdims=True)
    amt_sh = l2_mat["amt"] / np.maximum(tot_amt, 1.0)
    amt_sh_2d = _roll_mean(amt_sh, 2)
    amt_sh_2d_chg = np.full_like(amt_sh, 0.0)
    amt_sh_2d_chg[2:] = amt_sh_2d[2:] - amt_sh_2d[:-2]
    inst_2d_yi = _roll_sum(l2_mat["inst_net"], 2)

    watch_keys = {
        "L2_ROB_CORE_HARDWARE", "L2_ROB_BODY_OEM", "L2_ROB_BRAIN_SOFTWARE", "L2_ROB_DATA_TEST_SENSOR",
        "L2_AUTO_PARTS", "L2_DS_DEPLOY_ECO", "L2_DS_AGENT_SAAS", "L2_SG_GRID_EXPORT",
        "L2_CON_BAIJIU_FOOD", "L2_CON_NEW_EMOTION", "L2_CON_AGRI_HOG",
        "L2_OAI_OPTICAL_INTERCONNECT", "L2_DA_CHIP_ASCEND", "L2_SEMI_EQUIP", "L2_SEMI_MATERIALS",
    }
    extra = {
        "r1_pct": l2_mat["r1"] * 100.0,
        "ex5_pct": l2_mat["ex5"] * 100.0,
        "amt_share_pct": amt_sh * 100.0,
        "amt_sh_2d_chg_pct": amt_sh_2d_chg * 100.0,
        "big_core_net": l2_mat["big_net"],
        "inst_2d_yi": inst_2d_yi,
        "zt_cnt": l2_mat["zt_cnt"],
        "ge5_cnt": l2_mat["ge5_cnt"],
        "breadth_pct": l2_mat["breadth"] * 100.0,
        "fh_pct": l2_mat["fh_m"],
    }
    return {
        "l2_m6_20261211": _extract_layer_live_ranks(dates, ids, names, l2_res["l2_scores"], l2_res["l2_valid"], extra, "2026-12-11", "结构错位与资金迁徙", watch_keys),
        "l2_m6_20261214": _extract_layer_live_ranks(dates, ids, names, l2_res["l2_scores"], l2_res["l2_valid"], extra, "2026-12-14", "结构错位与资金迁徙", watch_keys),
        "l2_m2_20261214": _extract_layer_live_ranks(dates, ids, names, l2_res["l2_scores"], l2_res["l2_valid"], extra, "2026-12-14", "资金反身性与强一致", watch_keys),
        "l2_m5_20261214": _extract_layer_live_ranks(dates, ids, names, l2_res["l2_scores"], l2_res["l2_valid"], extra, "2026-12-14", "综合主线速度总榜", watch_keys),
    }


def _fmt_num(v: float) -> str:
    if v < 0:
        return f"负{abs(v):.2f}%"
    return f"+{v:.2f}%"


def _fmt_num3(v: float) -> str:
    if v < 0:
        return f"负{abs(v):.3f}%"
    return f"+{v:.3f}%"


def generate_markdown_report(summary: dict[str, Any]) -> str:
    l2_tbl = pd.DataFrame(summary["l2_82_results"])
    l1_tbl = pd.DataFrame(summary["l1_32_results"])
    mr_sub = pd.DataFrame(summary["mainline_sub_theme_results"])
    mr_sw2 = pd.DataFrame(summary["mainline_sw2_results"])
    t1o = pd.DataFrame(summary["constituent_t1o_crossval"])
    mc50 = pd.DataFrame(summary["mc50_perturbation"])
    trunc = summary["truncation_audit"]
    live_l2 = summary["live_l2"]
    live_mr = summary["live_mr"]

    def _pick(tbl: pd.DataFrame, m: str, w: str, h: int = 10, k: int = 3) -> pd.Series:
        sub = tbl[(tbl["method"] == m) & (tbl["window"] == w) & (tbl["horizon"] == h) & (tbl["topk"] == k)]
        if "start_mode" in sub.columns:
            sub = sub[sub["start_mode"] == "T+1起算"]
        return sub.iloc[0]

    m2_dev = _pick(l2_tbl, "资金反身性与强一致", "DEV21至25")
    m2_oos = _pick(l2_tbl, "资金反身性与强一致", "2026 OOS")
    m2_h2 = _pick(l2_tbl, "资金反身性与强一致", "26H2 去7月")
    m6_dev = _pick(l2_tbl, "结构错位与资金迁徙", "DEV21至25")
    m6_oos = _pick(l2_tbl, "结构错位与资金迁徙", "2026 OOS")
    m6_h2 = _pick(l2_tbl, "结构错位与资金迁徙", "26H2 去7月")
    m6_sub_oos = _pick(mr_sub, "结构错位与资金迁徙", "2026 OOS")
    m5_oos = _pick(l2_tbl, "综合主线速度总榜", "2026 OOS")

    lines: list[str] = [
        "# RD069 第 1 路实证报告：纯赛道选拔与 7 至 15 日上涨速度验证（含周末长图结构错位选法）",
        "",
        (
            f"**核心结论**：在 82 细分赛道、32 大行业与 60 细分题材三层全样本严格盲盒外推里，真正扛住 `2026 OOS` 且不用死硬门的是「资金流与强一致」和「结构错位与资金迁徙」思路："
            f"`资金反身性与强一致` 前 3 名在 82 赛道上 10 日跑赢中位数 `DEV21至25 = {_fmt_num(m2_dev['ex_med_pct'])}`、`2026 OOS = {_fmt_num(m2_oos['ex_med_pct'])}`（前 25% 命中率 `{m2_oos['hit_top25_pct']:.1f}%`）、`26H2 去7月 = {_fmt_num(m2_h2['ex_med_pct'])}`；"
            f"新加入翻译周末长图 4 维度的 `结构错位与资金迁徙` 在 82 赛道上 10 日跑赢中位数 `DEV21至25 = {_fmt_num(m6_dev['ex_med_pct'])}`、`2026 OOS = {_fmt_num(m6_oos['ex_med_pct'])}`、`26H2 去7月 = {_fmt_num(m6_h2['ex_med_pct'])}`，在 60 细分题材上 `2026 OOS = {_fmt_num(m6_sub_oos['ex_med_pct'])}`；"
            f"而重罚 60 日涨幅与涨停数的 `综合主线速度总榜` 虽在 `DEV21至25` 虚高，却因错杀 2026 年强主线而在 `2026 OOS` 跌至 `{_fmt_num(m5_oos['ex_med_pct'])}`。"
        ),
        "",
        "## 一、数据边界与严格防前视核验",
        "",
        "* **标的与时间范围**：82 条细分赛道（`daily_l2_ignition_5y_pit`）与 32 大行业（`L1`），覆盖 `2021/04/01 至 2026/12/14`（60 日暖身期起自 `2021/02/01`）；同步交叉核验 `mainline_reflexivity_pit` 60 条细分题材（`SUB_THEME`）与 131 个申万二级（`SW2`），严禁读取任何 `fwd_*` 列、严禁 `import yfinance`。",
        "* **成分股微观特征 strictly PIT**：用 `merge_asof(..., direction='backward')` 仅取 `as_of_date <= trade_date` 且 `stock_ml_rank == 1` 的最新归属，以及 `sw_2021_pit_clean` 历史申万二级映射，按年流式聚合非 ST 非北交所（剔除 `30cm`）且上市满 60 日个股的龙虎榜机构净买、两融净买、核心大票涨跌净值、一字缩量成交占比、拉萨占比、公募占比、催化与纪要热度至当日赛道面板。",
        f"* **`2024/12/31` 物理截断自检**：将全部输入底层表物理截断至 `2024/12/31` 重新建表算分（含 6 套中文选法全量核验），核验 `{trunc['checked_dates']}` 个重叠交易日，结果 `max|score_diff| = {trunc['max_abs_score_diff']:.6f}`，每日 Top 5 赛道排名不一致天数 `= {trunc['top5_rank_mismatch_days']}` 天（{'通过' if trunc['passed'] else '未通过'}）。",
        f"* **峰值内存**：脚本按年流式分块运行且 `OMP_NUM_THREADS=1`，实测峰值 RSS `{summary['peak_rss_mb']:.1f} MB`。",
        "",
        "## 二、六套中文纯赛道选法横向对决（82 细分赛道 · T+1 起算 · 前 3 名等权）",
        "",
        "| 选法 | 窗口 | 交易日数 | 7日累计(超中位/超300) | 10日累计 | 折合日均速度 | 10日最高触达 | 10日超中位 | 10日超全A | 10日超沪深300 | 横向百分位(前25%命中) | 15日累计(超中位) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    sub_t1_k3 = l2_tbl[(l2_tbl["start_mode"] == "T+1起算") & (l2_tbl["topk"] == 3)]
    for m_name in METHOD_NAMES:
        for w_name, _, _ in WINDOWS:
            r7 = sub_t1_k3[(sub_t1_k3["method"] == m_name) & (sub_t1_k3["window"] == w_name) & (sub_t1_k3["horizon"] == 7)].iloc[0]
            r10 = sub_t1_k3[(sub_t1_k3["method"] == m_name) & (sub_t1_k3["window"] == w_name) & (sub_t1_k3["horizon"] == 10)].iloc[0]
            r15 = sub_t1_k3[(sub_t1_k3["method"] == m_name) & (sub_t1_k3["window"] == w_name) & (sub_t1_k3["horizon"] == 15)].iloc[0]
            lines.append(
                f"| `{m_name}` | `{w_name}` | {r10['n_days']} | {_fmt_num(r7['cum_ret_pct'])} ({_fmt_num(r7['ex_med_pct'])}/{_fmt_num(r7['ex_hs300_pct'])}) "
                f"| {_fmt_num(r10['cum_ret_pct'])} | {_fmt_num3(r10['daily_speed_pct'])} | {_fmt_num(r10['peak_reach_pct'])} "
                f"| {_fmt_num(r10['ex_med_pct'])} | {_fmt_num(r10['ex_ew_pct'])} | {_fmt_num(r10['ex_hs300_pct'])} "
                f"| {r10['pct_rank']:.1f}% ({r10['hit_top25_pct']:.1f}%) | {_fmt_num(r15['cum_ret_pct'])} ({_fmt_num(r15['ex_med_pct'])}) |"
            )

    lines.extend([
        "",
        "## 三、前 1 / 前 3 / 前 5 名集中度与 T+1 收盘起算剥离首日跳空检验（10 日窗口）",
        "",
        "| 选法 | 名额 | 窗口 | T+1起算10日超中位(前25%命中) | T+1收盘起算10日超中位(完全剔除T+1日) | T+1起算15日超中位 |",
        "|---|---|---|---|---|---|",
    ])
    for m_name in METHOD_NAMES:
        for topk in (1, 3, 5):
            for w_name in ("DEV21至25", "2026 OOS", "26H2 去7月"):
                a1 = l2_tbl[(l2_tbl["start_mode"] == "T+1起算") & (l2_tbl["method"] == m_name) & (l2_tbl["topk"] == topk) & (l2_tbl["horizon"] == 10) & (l2_tbl["window"] == w_name)].iloc[0]
                a2 = l2_tbl[(l2_tbl["start_mode"] == "T+1收盘起算") & (l2_tbl["method"] == m_name) & (l2_tbl["topk"] == topk) & (l2_tbl["horizon"] == 10) & (l2_tbl["window"] == w_name)].iloc[0]
                a15 = l2_tbl[(l2_tbl["start_mode"] == "T+1起算") & (l2_tbl["method"] == m_name) & (l2_tbl["topk"] == topk) & (l2_tbl["horizon"] == 15) & (l2_tbl["window"] == w_name)].iloc[0]
                lines.append(
                    f"| `{m_name}` | 前 {topk} 名 | `{w_name}` | {_fmt_num(a1['ex_med_pct'])} ({a1['hit_top25_pct']:.1f}%) "
                    f"| {_fmt_num(a2['ex_med_pct'])} | {_fmt_num(a15['ex_med_pct'])} |"
                )

    lines.extend([
        "",
        "## 四、多层级交叉核验：32 大行业（L1）与 60 细分题材（SUB_THEME）/ 131 申万二级（SW2）",
        "",
        "| 板块体系 | 选法 (前 3 名 · 10日) | DEV21至25 超中位(超沪深300) | 2026 OOS 超中位(超沪深300) | 26H2 去7月 超中位(超沪深300) |",
        "|---|---|---|---|---|",
    ])
    for layer_lbl, tbl_src in [("32大行业(L1)", l1_tbl), ("60细分题材(SUB_THEME)", mr_sub), ("131申万二级(SW2)", mr_sw2)]:
        for m_name in METHOD_NAMES:
            cells = []
            for w_name in ("DEV21至25", "2026 OOS", "26H2 去7月"):
                r0 = _pick(tbl_src, m_name, w_name)
                cells.append(f"{_fmt_num(r0['ex_med_pct'])} ({_fmt_num(r0['ex_hs300_pct'])})")
            lines.append(f"| `{layer_lbl}` | `{m_name}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.extend([
        "",
        "## 五、个股 T+1 开盘真实可买成分股验证（前 K 名赛道内部全部可买股等权）",
        "",
        "| 选法 | 窗口 | 周期 | 前 1 名成分股(超全A) | 前 3 名成分股(超全A) | 前 5 名成分股(超全A) | 全A可买股均值 |",
        "|---|---|---|---|---|---|---|",
    ])
    for m_name in ("资金反身性与强一致", "综合主线速度总榜", "结构错位与资金迁徙"):
        for w_name in ("DEV21至25", "2026 OOS", "26H2 去7月"):
            for H in (7, 10, 15):
                r1 = t1o[(t1o["method"] == m_name) & (t1o["window"] == w_name) & (t1o["horizon"] == H) & (t1o["topk"] == 1)].iloc[0]
                r3 = t1o[(t1o["method"] == m_name) & (t1o["window"] == w_name) & (t1o["horizon"] == H) & (t1o["topk"] == 3)].iloc[0]
                r5 = t1o[(t1o["method"] == m_name) & (t1o["window"] == w_name) & (t1o["horizon"] == H) & (t1o["topk"] == 5)].iloc[0]
                lines.append(
                    f"| `{m_name}` | `{w_name}` | {H}日 | {_fmt_num(r1['t1o_const_ret_pct'])} ({_fmt_num(r1['ex_mkt_t1o_pct'])}) "
                    f"| {_fmt_num(r3['t1o_const_ret_pct'])} ({_fmt_num(r3['ex_mkt_t1o_pct'])}) "
                    f"| {_fmt_num(r5['t1o_const_ret_pct'])} ({_fmt_num(r5['ex_mkt_t1o_pct'])}) | {_fmt_num(r1['mkt_all_t1o_pct'])} |"
                )

    lines.extend([
        "",
        "## 六、50 次权重正负 15% 同时扰动稳健性检验（前 3 名 · 10 日超中位）",
        "",
        "| 选法 | 窗口 | 50次中位超中位 | P10分位 | P90分位 | 前25%命中率中位 | 50次正超额次数 |",
        "|---|---|---|---|---|---|---|",
    ])
    for _, r in mc50.iterrows():
        lines.append(
            f"| `{r['method']}` | `{r['window']}` | {_fmt_num3(r['ex_med10_p50_pct'])} | {_fmt_num3(r['ex_med10_p10_pct'])} "
            f"| {_fmt_num3(r['ex_med10_p90_pct'])} | {r['hit25_p50_pct']:.1f}% | {int(r['pos_runs_of_50'])}/50 |"
        )

    # Section 7: Live boards for 2026-12-11 (Friday, weekend brief) & 2026-12-14 (Monday close)
    lines.extend([
        "",
        "## 七、`结构错位与资金迁徙` 实战榜单：2026/12/11（周五周报时点）与 2026/12/14（周一收盘）",
        "",
    ])

    def _emit_board_section(title: str, brd: dict[str, Any], is_mr: bool = False) -> None:
        lines.extend([f"### {title}", ""])
        if is_mr:
            lines.append("**前 8 名强势方向**：")
            lines.append("")
            lines.append("| 排名 | ID | 名称 | 得分 | 成交占比 | 2日占比变动 | 核心大票净涨 | 2日机构净买(亿) | 前5日超额 | 当日涨幅 |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for r in brd["top8"]:
                lines.append(
                    f"| #{r['rank']} | `{r['id']}` | {r['name']} | {r['score']:.4f} | {r['amt_share_pct']:.2f}% | {r['amt_sh_2d_chg_pct']:+.2f}% "
                    f"| {r['big_core_net']:+.0f} | {r['inst_2d_yi']:+.2f} | {_fmt_num(r['ex_5d_prior_pct'])} | {_fmt_num(r['r1_pct'])} |"
                )
            lines.append("")
            lines.append("**后 5 名回避方向**：")
            lines.append("")
            lines.append("| 排名 | ID | 名称 | 得分 | 成交占比 | 2日占比变动 | 核心大票净涨 | 2日机构净买(亿) | 前5日超额 |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for r in brd["bottom5"]:
                lines.append(
                    f"| #{r['rank']} | `{r['id']}` | {r['name']} | {r['score']:.4f} | {r['amt_share_pct']:.2f}% | {r['amt_sh_2d_chg_pct']:+.2f}% "
                    f"| {r['big_core_net']:+.0f} | {r['inst_2d_yi']:+.2f} | {_fmt_num(r['ex_5d_prior_pct'])} |"
                )
            lines.append("")
            lines.append("**点名观察方向**：")
            lines.append("")
            lines.append("| 排名 | ID | 名称 | 得分 | 成交占比 | 2日占比变动 | 核心大票净涨 | 2日机构净买(亿) | 前5日超额 |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for r in brd["watch_tracks"]:
                lines.append(
                    f"| #{r['rank']}/{r['total']} | `{r['id']}` | {r['name']} | {r['score']:.4f} | {r['amt_share_pct']:.2f}% | {r['amt_sh_2d_chg_pct']:+.2f}% "
                    f"| {r['big_core_net']:+.0f} | {r['inst_2d_yi']:+.2f} | {_fmt_num(r['ex_5d_prior_pct'])} |"
                )
            lines.append("")
        else:
            lines.append("**前 8 名强势赛道**：")
            lines.append("")
            lines.append("| 排名 | 赛道 ID | 赛道名称 | 得分 | 当日涨幅 | 5日超额 | 成交占比 | 2日占比变动 | 核心大票净涨 | 2日机构净买(亿) | 涨停家数 |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for r in brd["top8"]:
                lines.append(
                    f"| #{r['rank']} | `{r['id']}` | {r['name']} | {r['score']:.4f} | {_fmt_num(r['r1_pct'])} | {_fmt_num(r['ex5_pct'])} "
                    f"| {r['amt_share_pct']:.2f}% | {r['amt_sh_2d_chg_pct']:+.2f}% | {r['big_core_net']:+.0f} | {r['inst_2d_yi']:+.2f} | {int(r['zt_cnt'])} |"
                )
            lines.append("")
            lines.append("**后 5 名回避冷门赛道**：")
            lines.append("")
            lines.append("| 排名 | 赛道 ID | 赛道名称 | 得分 | 当日涨幅 | 5日超额 | 成交占比 | 2日占比变动 | 核心大票净涨 | 2日机构净买(亿) |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for r in brd["bottom5"]:
                lines.append(
                    f"| #{r['rank']} | `{r['id']}` | {r['name']} | {r['score']:.4f} | {_fmt_num(r['r1_pct'])} | {_fmt_num(r['ex5_pct'])} "
                    f"| {r['amt_share_pct']:.2f}% | {r['amt_sh_2d_chg_pct']:+.2f}% | {r['big_core_net']:+.0f} | {r['inst_2d_yi']:+.2f} |"
                )
            lines.append("")
            lines.append("**核心点名赛道（机器人 / DeepSeek / 电网出海 / 消费 / 光模块 / 半导体国产算力）**：")
            lines.append("")
            lines.append("| 排名 | 赛道 ID | 赛道名称 | 得分 | 当日涨幅 | 5日超额 | 成交占比 | 2日占比变动 | 核心大票净涨 | 2日机构净买(亿) | 涨停家数 |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for r in brd["watch_tracks"]:
                lines.append(
                    f"| #{r['rank']}/{r['total']} | `{r['id']}` | {r['name']} | {r['score']:.4f} | {_fmt_num(r['r1_pct'])} | {_fmt_num(r['ex5_pct'])} "
                    f"| {r['amt_share_pct']:.2f}% | {r['amt_sh_2d_chg_pct']:+.2f}% | {r['big_core_net']:+.0f} | {r['inst_2d_yi']:+.2f} | {int(r['zt_cnt'])} |"
                )
            lines.append("")

    _emit_board_section("1. 82 细分赛道 · 2026/12/11（周五收盘，对应周日长图时点）", live_l2["l2_m6_20261211"], is_mr=False)
    _emit_board_section("2. 82 细分赛道 · 2026/12/14（周一收盘）", live_l2["l2_m6_20261214"], is_mr=False)
    _emit_board_section("3. 60 细分题材（SUB_THEME）· 2026/12/11（周五收盘）", live_mr["SUB_THEME_live_20261211"], is_mr=True)
    _emit_board_section("4. 60 细分题材（SUB_THEME）· 2026/12/14（周一收盘）", live_mr["SUB_THEME_live_20261214"], is_mr=True)
    _emit_board_section("5. 131 申万二级（SW2）· 2026/12/11（周五收盘）", live_mr["SW2_live_20261211"], is_mr=True)
    _emit_board_section("6. 82 细分赛道 `资金反身性与强一致` · 2026/12/14（周一收盘对照）", live_l2["l2_m2_20261214"], is_mr=False)

    return "\n".join(lines) + "\n"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/6] Loading PIT L2 (82) & L1 (32) matrices (chunked low-RAM)...")
    full_res = run_l2_and_l1(cutoff=None)
    l2_res_table = evaluate_scores_table(
        full_res["l2_mat"]["dates"], full_res["l2_scores"], full_res["l2_valid"], full_res["l2_fwd"],
        horizons=(7, 10, 15), topks=(1, 3, 5), offsets=(1, 2),
    )
    l1_res_table = evaluate_scores_table(
        full_res["l1_mat"]["dates"], full_res["l1_scores"], full_res["l1_valid"], full_res["l1_fwd"],
        horizons=(7, 10, 15), topks=(1, 3, 5), offsets=(1,),
    )

    print("[2/6] Running mainline_reflexivity_pit (SUB_THEME & SW2) + zsxq_theme...")
    mr_res = run_mainline_reflexivity_crossval()

    print("[3/6] Running constituent T+1 open buyable cross-check...")
    t1o_res = run_constituent_t1_open_crossval(full_res)

    print("[4/6] Running 2024-12-31 physical truncation audit (all 6 methods)...")
    trunc_res = run_truncation_audit(full_res)

    print("[5/6] Running 50x +-15% weight perturbation robustness test...")
    mc50_res = run_mc50_perturbation(full_res, n_runs=50)

    print("[6/6] Extracting 2026-12-11 & 2026-12-14 live boards & writing outputs...")
    live_l2 = extract_l2_live_boards(full_res)
    live_mr = {
        k: v for k, v in mr_res.items() if k.endswith(("20261211", "20261214"))
    }

    peak_mb = _rss_mb()
    summary = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 2),
            "peak_rss_mb": round(peak_mb, 1),
            "data_end_date": full_res["l2_mat"]["dates"][-1],
        },
        "peak_rss_mb": round(peak_mb, 1),
        "truncation_audit": trunc_res,
        "l2_82_results": l2_res_table,
        "l1_32_results": l1_res_table,
        "mainline_sub_theme_results": mr_res["SUB_THEME"],
        "mainline_sw2_results": mr_res["SW2"],
        "constituent_t1o_crossval": t1o_res,
        "mc50_perturbation": mc50_res,
        "live_l2": live_l2,
        "live_mr": live_mr,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_MD.write_text(generate_markdown_report(summary), encoding="utf-8")

    print(f"\nDONE in {summary['meta']['elapsed_sec']}s | peak_rss={peak_mb:.1f} MB | trunc_passed={trunc_res['passed']} (max_diff={trunc_res['max_abs_score_diff']}, rank_mismatch={trunc_res['top5_rank_mismatch_days']})")
    df_p = pd.DataFrame(l2_res_table)
    sub = df_p[(df_p["start_mode"] == "T+1起算") & (df_p["topk"] == 3) & (df_p["horizon"] == 10)]
    print("\n=== 82 L2 Top-3 (10d, T+1起算) ===")
    print(sub[["method", "window", "n_days", "cum_ret_pct", "ex_med_pct", "ex_ew_pct", "ex_hs300_pct", "pct_rank", "hit_top25_pct"]].to_string(index=False))

    df_sub = pd.DataFrame(mr_res["SUB_THEME"])
    print("\n=== 60 SUB_THEME Top-3 (10d, T+1起算) ===")
    print(df_sub[(df_sub["topk"] == 3) & (df_sub["horizon"] == 10)][["method", "window", "n_days", "cum_ret_pct", "ex_med_pct", "ex_ew_pct", "ex_hs300_pct", "pct_rank", "hit_top25_pct"]].to_string(index=False))

    for tag, brd in [
        ("L2 结构错位与资金迁徙 2026-12-11", live_l2["l2_m6_20261211"]),
        ("L2 结构错位与资金迁徙 2026-12-14", live_l2["l2_m6_20261214"]),
        ("SUB_THEME 结构错位与资金迁徙 2026-12-11", live_mr["SUB_THEME_live_20261211"]),
        ("SUB_THEME 结构错位与资金迁徙 2026-12-14", live_mr["SUB_THEME_live_20261214"]),
        ("SW2 结构错位与资金迁徙 2026-12-11", live_mr["SW2_live_20261211"]),
    ]:
        print(f"\n=== {tag} Top 8 / Bottom 5 ===")
        for r in brd["top8"]:
            print(f"  TOP #{r['rank']:2d} {r['name']} ({r['id']}): sc={r['score']:.4f}")
        for r in brd["bottom5"]:
            print(f"  BOT #{r['rank']:2d} {r['name']} ({r['id']}): sc={r['score']:.4f}")
        print("  WATCH:")
        for r in brd["watch_tracks"]:
            print(f"    #{r['rank']:2d}/{r['total']} {r['name']} ({r['id']}): sc={r['score']:.4f}")


if __name__ == "__main__":
    main()

#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_pit_data_lib.py — Shared PIT helpers, index loaders, V1.1 9-factor scorer, and 4-branch dynamic exit engine."""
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
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

IDX_CACHE = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
CSI1000_CACHE = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/csi1000_daily.json"
DAILY_TRUTH_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/market_panel_pit.parquet"
FLOW_CHIP_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
FUND_HOLD_PQ = SIM / "data/a_fund_holdings_pit_2015_2026.parquet"
KPL_MERGED = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
W1_IND_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/zsxq_industry_ts_pit.parquet"
W1_EV_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet"
A2_STATE_PQ = SIM / "data/feature_store/zsxq_v2_event_state_pit.parquet"
PB20_IDX_PKL = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204/_cache/daily_idx20_full.pkl"
W2_PKL = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204/_cache/w2_prepared_data.pkl"
BUWEN_PQ = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/pool_buwen_20cm.parquet"
INTRA_PQ = SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204/_cache/scored_20cm_pool.parquet"
US_DB = SIM / "data/us_price_db"

DEV_LO, DEV_HI = "2025-02-13", "2025-12-31"
OOS_LO, OOS_HI = "2026-01-01", "2026-12-03"


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.interp(np.asarray(x, dtype=np.float64), xp, fp)
    return float(res) if np.ndim(x) == 0 else res


def load_benchmarks(max_dt: str = OOS_HI) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    idx = json.loads(IDX_CACHE.read_text(encoding="utf-8"))
    csi300 = {k: float(v) for k, v in idx.get("sh000300", {}).items() if k <= max_dt}
    sz399107 = {k: float(v) for k, v in idx.get("sz399107", {}).items() if k <= max_dt}
    csi1000 = {k: float(v) for k, v in json.loads(CSI1000_CACHE.read_text(encoding="utf-8")).items() if k <= max_dt}
    return csi300, csi1000, sz399107


def compute_v11_factors_and_score(df: pd.DataFrame, sz_map: dict[str, float]) -> pd.DataFrame:
    """Compute astock2 V1.1 9 orthogonal factors strictly PIT on morning 20cm candidates."""
    d = df.copy()
    sz_s = pd.Series(sz_map).sort_index()
    sz_r3 = sz_s.pct_change(3).to_dict()
    # Strictly T-1 prev_dt for 3d index ret
    idx_r3 = d["prev_dt"].map(sz_r3).fillna(0.0).to_numpy(float)
    dist_3d30 = 0.30 - (d["prev_ret_3d"].fillna(0.0).to_numpy(float) - idx_r3)
    op = d["open_ret"].fillna(0.0).to_numpy(float)
    rfm = d["prev_real_free_mcap_yi"].fillna(999.0).to_numpy(float)
    zt60 = d["prev_zt_cnt_60d"].fillna(0.0).to_numpy(float)
    sr = d["prev_seal_ratio"].fillna(0.0).to_numpy(float)
    inst = d["prev_lhb_inst_net_yi"].fillna(0.0).to_numpy(float)
    m10_zt = d["prev_mkt10_zt"].fillna(0.0).to_numpy(float)
    yz20 = d["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    wd = pd.to_datetime(d["dt"]).dt.dayofweek.to_numpy(int)

    f = pd.DataFrame(index=d.index)
    f["v11_F01_open_gap"] = np.where(op < -0.080, -10.0, np.where((op >= -0.070) & (op <= -0.030), 4.0, 0.0))
    f["v11_F02_rfm_le20"] = np.where(rfm <= 20.0, 4.0, 0.0)
    f["v11_F03_dist3d30_ge10"] = np.where(dist_3d30 >= 0.10, 4.0, 0.0)
    f["v11_F04_zt60d_ge2"] = np.where(zt60 >= 2.0, 5.0, 0.0)
    f["v11_F05_seal_pen"] = np.where(sr >= 0.10, -5.0, 0.0)
    f["v11_F06_inst_pos"] = np.where(inst > 0.0, 5.0, 0.0)
    f["v11_F07_mkt10_zt"] = np.where(m10_zt > 70.0, 7.0, np.where(m10_zt > 55.0, 4.0, 0.0))
    f["v11_F08_yizi20_pen"] = np.where(yz20 >= 1.0, -5.0, 0.0)
    f["v11_F09_monday_pen"] = np.where(wd == 0, -8.0, 0.0)
    f["v11_score"] = 70.0 + f.sum(axis=1)
    # Also continuous version (smooth open_gap + rfm + inst + mkt10)
    f["v11_cont_norm"] = (
        pwl(op, [-0.10, -0.08, -0.06, -0.04, -0.01, 0.03], [-8.0, -2.0, 4.0, 4.0, 0.0, -4.0])
        + pwl(rfm, [10.0, 20.0, 45.0, 120.0], [4.0, 4.0, 1.0, -1.0])
        + f["v11_F03_dist3d30_ge10"]
        + pwl(zt60, [1.0, 2.0, 4.0], [0.0, 5.0, 6.0])
        + f["v11_F05_seal_pen"]
        + pwl(inst, [0.0, 0.01, 0.5, 1.5], [0.0, 4.0, 5.0, 6.0])
        + pwl(m10_zt, [30.0, 55.0, 70.0, 100.0], [0.0, 4.0, 7.0, 7.0])
        + f["v11_F08_yizi20_pen"] + f["v11_F09_monday_pen"]
    )
    return f


def sim_v11_4branch_exit(
    dc: dict[str, Any],
    bd: str,
    mkt_risk_by_dt: dict[str, bool],
    stk_inst_by_dt_c6: dict[tuple[str, str], float],
    c6: str,
    fee: float = 0.0030,
    tp_buf: float = 0.0030,
) -> tuple[str, float]:
    """Causal V1.1 4-branch dynamic exit tree (+0.30% TP buffer, inst_dt risk control, is_dt_exact deferment)."""
    if dc is None or bd not in dc["d2i"]:
        return bd, np.nan
    b0 = dc["d2i"][bd]
    n = len(dc["dates"])
    b_px = float(dc["ao"][b0])
    if not np.isfinite(b_px) or b_px <= 0 or b0 + 1 >= n:
        return bd, np.nan

    f1_ac = float(dc["ac"][b0])
    f1_ah = float(dc["high"][b0]) * float(dc["adjf"][b0])
    f1_al = float(dc["low"][b0]) * float(dc["adjf"][b0])
    f1_body = f1_ac / b_px - 1.0
    f1_clv = (f1_ac - f1_al) / (f1_ah - f1_al) if f1_ah > f1_al else 0.5
    prev_ac = float(dc["ac"][b0 - 1]) if b0 > 0 else b_px
    f1_opct = b_px / prev_ac - 1.0 if prev_ac > 0 else 0.0

    # Risk control on D1 (bd) post-close (known before D2 09:25)
    risk_hit = mkt_risk_by_dt.get(bd, False) or (stk_inst_by_dt_c6.get((bd, c6), 0.0) < -0.20)

    def _try_tp(k: int, tp_r: float, ref_px: float) -> tuple[bool, float]:
        if k >= n:
            return False, np.nan
        ao = float(dc["ao"][k])
        ah = float(dc["high"][k]) * float(dc["adjf"][k])
        if not np.isfinite(ao) or not np.isfinite(ah) or bool(dc["is_yizi_dt"][k]):
            return False, np.nan
        tp_px = ref_px * (1.0 + tp_r)
        if ao >= tp_px and not bool(dc["is_dt_exact"][k]):
            return True, ao
        # Approximate ZT price in adjusted terms using previous close
        pac_k = float(dc["ac"][k - 1]) if k > 0 else ref_px
        zt_px_adj = pac_k * 1.20
        need_ah = min(tp_px * (1.0 + tp_buf), zt_px_adj * 0.999)
        if ah >= need_ah:
            return True, tp_px
        return False, np.nan

    sell_k = min(b0 + 1, n - 1)
    s_px = np.nan

    if bool(dc["is_zt"][b0]):
        k = b0 + 1
        while k < n - 1 and (k - b0) < 10:
            if bool(dc["is_zt"][k]):
                k += 1
                continue
            break
        sell_k = min(k, n - 1)
    else:
        is_b4 = (f1_body <= -0.05) or bool(dc["is_dt_exact"][b0])
        is_b2 = (not is_b4) and (f1_body >= 0.06) and (f1_clv >= 0.65)
        if is_b4:
            sell_k = min(b0 + 1, n - 1)
        elif is_b2:
            tp2 = min(0.12, 0.07) if risk_hit else 0.12
            hit, px_h = _try_tp(b0 + 1, tp2, f1_ac)
            if hit:
                sell_k, s_px = b0 + 1, px_h
            elif (not risk_hit) and (b0 + 2 < n):
                if bool(dc["is_zt"][b0 + 1]):
                    k = b0 + 2
                    while k < n - 1 and (k - b0) < 10 and bool(dc["is_zt"][k]):
                        k += 1
                    sell_k = min(k, n - 1)
                else:
                    hit3, px3 = _try_tp(b0 + 2, tp2, float(dc["ac"][b0 + 1]))
                    if hit3:
                        sell_k, s_px = b0 + 2, px3
                    else:
                        sell_k = b0 + 2
            else:
                sell_k = min(b0 + 1, n - 1)
        else:
            tp3 = max(0.06, min(0.15, abs(f1_opct) * 1.5))
            if risk_hit:
                tp3 = min(tp3, 0.07)
            hit, px_h = _try_tp(b0 + 1, tp3, f1_ac)
            if hit:
                sell_k, s_px = b0 + 1, px_h
            else:
                sell_k = min(b0 + 1, n - 1)

    if np.isnan(s_px):
        kd = sell_k
        while kd < n - 1 and bool(dc["is_dt_exact"][kd]):
            kd += 1
        s_px = float(dc["ao"][kd]) if (kd > sell_k and not bool(dc["is_yizi_dt"][kd])) else float(dc["ac"][kd])
        sell_k = kd

    if not np.isfinite(s_px) or s_px <= 0:
        return dc["dates"][sell_k], np.nan
    net_ret = (s_px / b_px) * (1.0 - fee) - 1.0
    return dc["dates"][sell_k], float(net_ret)

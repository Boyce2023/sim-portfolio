#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w1_common.py — Shared strict-PIT primitives, overlaps, and D15 5-regime evaluator for Round 3 W1 (Y1 & Y2)."""
from __future__ import annotations

import json, os, pickle, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_youzi_full_playbook_20261214/w1_emotion_and_kawei"
W3_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt"
TRANS_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"
RD1_W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
BREADTH_PQ = SIM / "data/feature_store/mkt_breadth_daily_pit.parquet"
S5_CAL = RD1_W3 / "s5_daily_occupancy_calendar.parquet"
L52_CAND = SIM / "backtests_astock2/rd061_tgb_theme_cross_audit_20261213/step3_l52_cands_with_tgb.parquet"
L51_TRD = SIM / "backtests_astock2/rd059_xueqiu_l51_audit_20261211/l51_exact_trades_with_xq.parquet"
ML_LIVE = SIM / "data/mainline_master/all_a_mainline_live_master.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"

for _p in (TRANS_DIR, RD1_W3, W3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402

WINDOWS_7 = [
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
    ("E25_26", "2025-01-01", "2026-12-11"),
]


def zt_px_half_up(pre_close: float, mkt: str) -> float:
    if not (np.isfinite(pre_close) and pre_close > 0.0):
        return np.nan
    lim = Decimal("1.20") if mkt == "20cm" else Decimal("1.10")
    return float((Decimal(str(round(pre_close, 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def dt_px_half_up(pre_close: float, mkt: str) -> float:
    if not (np.isfinite(pre_close) and pre_close > 0.0):
        return np.nan
    lim = Decimal("0.80") if mkt == "20cm" else Decimal("0.90")
    return float((Decimal(str(round(pre_close, 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def load_cal_and_hs300() -> tuple[list[str], dict[str, float], dict[str, dict[str, float]]]:
    s5 = pd.read_parquet(S5_CAL, columns=["date", "hs300_ret"])
    cal = sorted(s5["date"].astype(str).str[:10].tolist())
    hs_ret = dict(zip(s5["date"].astype(str).str[:10], s5["hs300_ret"].fillna(0.0).to_numpy(float)))
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    idx_maps: dict[str, dict[str, float]] = {}
    for sym in ("sh000002", "sz399107", "sz399102", "sh000688", "sh000300"):
        mp = raw.get(sym) or {}
        idx_maps[sym] = {str(d)[:10]: float(v["close"] if isinstance(v, dict) else v) for d, v in mp.items()}
    return cal, hs_ret, idx_maps


def load_all_overlaps() -> dict[str, set[tuple[str, str]]]:
    with open(RD1_W3 / "s5_p13_baseline_cache.pkl", "rb") as f:
        s5p = pickle.load(f)
    s5_all = pd.concat([s5p["v2_p13"], s5p["v3_clean"]], ignore_index=True)
    s5_all["buy_date"] = s5_all["buy_date"].astype(str).str[:10]
    s5_all["code6"] = s5_all["code6"].astype(str).str.zfill(6)
    s5_trig = s5_all[~s5_all["is_untrig"].fillna(False)]

    out: dict[str, set[tuple[str, str]]] = {
        "s5_trig": set(zip(s5_trig["buy_date"], s5_trig["code6"])),
        "s5_all_pool": set(zip(s5_all["buy_date"], s5_all["code6"])),
    }
    for sid in ("s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_5ban", "s_high", "s_fangong"):
        sub = s5_all[s5_all["sid"] == sid]
        out[sid] = set(zip(sub["buy_date"], sub["code6"]))

    cal_df = pd.read_parquet(S5_CAL, columns=["date", "s5_code6", "sub_core30_code6", "sub_abn12_code6", "sub_duli4b_code6", "sub_duli20cm_code6"])
    for k, col in [("S5.0_cal", "s5_code6"), ("Core30", "sub_core30_code6"), ("s_abn12", "sub_abn12_code6"), ("s_duli_4b", "sub_duli4b_code6"), ("s_duli_20cm", "sub_duli20cm_code6")]:
        ps = set(zip(cal_df["date"].astype(str).str[:10], cal_df[col].astype(str).str.zfill(6)))
        out[k] = {(d, c) for d, c in ps if c not in ("000000", "000nan", "00None") and c.isdigit()}

    u_led = pd.read_parquet(W3_DIR / "subacct_unified_ledger.parquet")
    for k, sid in [("C3_A14", "A2_C3_AbnCtrl_A14"), ("M5b_A14", "D1_M5b_exS4_A14_T1")]:
        sub = u_led[u_led["subacct_id"] == sid]
        out[k] = set(zip(sub["buy_date"].astype(str).str[:10], sub["code6"].astype(str).str.zfill(6)))

    l52 = pd.read_parquet(L52_CAND, columns=["buy_date", "code6"])
    out["L5.2_cand"] = set(zip(l52["buy_date"].astype(str).str[:10], l52["code6"].astype(str).str.zfill(6)))
    l51 = pd.read_parquet(L51_TRD, columns=["ent_dt", "c6"])
    out["L5.1_exec"] = set(zip(l51["ent_dt"].astype(str).str[:10], l51["c6"].astype(str).str.zfill(6)))
    return out

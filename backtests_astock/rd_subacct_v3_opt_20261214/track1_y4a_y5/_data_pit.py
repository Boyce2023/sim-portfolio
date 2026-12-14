#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_data_pit.py — Shared strict-PIT paths, calendar, A1..A4, and overlaps."""
from __future__ import annotations

import glob, json, os, pickle, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
TRACK_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track1_y4a_y5"
CACHE_DIR = TRACK_DIR / "_cache"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
MB_PQ = SIM / "data/feature_store/mkt_breadth_daily_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
M5_PIT_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
KPL_JSONL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
ZDJK_DIR = SIM / "data/zdjk"
S5_PKL = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
S5_CAL = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_daily_occupancy_calendar.parquet"

WINDOWS_V3 = [
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
    ("IS_21_23", "2021-11-01", "2023-12-31"),
    ("VAL_2024", "2024-01-01", "2024-12-31"),
    ("VAULT_25_26", "2025-01-01", "2026-12-11"),
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
]


def round_half_up_2(arr: np.ndarray) -> np.ndarray:
    return np.floor(arr * 100.0 + 0.5000001) / 100.0


def load_cal_and_idx() -> tuple[list[str], dict[str, dict[str, float]], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    idx_maps: dict[str, dict[str, float]] = {}
    for sym in ("sh000002", "sz399107", "sz399102", "sh000688", "sh000300"):
        mp = raw.get(sym) or {}
        idx_maps[sym] = {str(d)[:10]: float(v["close"] if isinstance(v, dict) else v) for d, v in mp.items()}
    s5 = pd.read_parquet(S5_CAL, columns=["date", "hs300_ret"])
    cal = s5["date"].astype(str).tolist()
    c3 = dict(zip(cal, s5["hs300_ret"].fillna(0.0).to_numpy(float)))
    return cal, idx_maps, c3


def load_zdjk_fn():
    rows: list[tuple[str, str, str, str]] = []
    for fp in sorted(glob.glob(str(ZDJK_DIR / "*.json"))):
        stem = Path(fp).stem
        if len(stem) != 8 or not stem.isdigit():
            continue
        fdt = f"{stem[:4]}-{stem[4:6]}-{stem[6:8]}"
        obj = json.loads(Path(fp).read_text(encoding="utf-8"))
        for it in obj.get("List", []):
            if isinstance(it, (list, tuple)) and len(it) >= 4:
                rows.append((fdt, str(it[0]).strip().zfill(6), str(it[2])[:10], str(it[3])[:10]))
    by_code: dict[str, list[tuple[str, str, str]]] = {}
    for fdt, c6, sdt, edt in rows:
        by_code.setdefault(c6, []).append((fdt, sdt, edt))

    def _is_active(sig_date: str, buy_date: str, code6: str) -> bool:
        c = str(code6).strip().zfill(6)
        return any(fdt <= sig_date and sdt <= buy_date <= edt for fdt, sdt, edt in by_code.get(c, ()))

    return _is_active


def load_overlap_sets() -> dict[str, set[tuple[str, str]]]:
    s5p = pickle.load(open(S5_PKL, "rb"))
    v_all = pd.concat([s5p["v2_p13"], s5p["v3_clean"]], ignore_index=True)
    out = {"ov_s5_all": set(zip(v_all["buy_date"].astype(str).str[:10], v_all["code6"].astype(str).str.zfill(6)))}
    s5c = pd.read_parquet(S5_CAL, columns=["date", "sub_abn12_code6", "sub_duli4b_code6", "sub_duli20cm_code6", "sub_core30_code6"])
    for col, fl in [("sub_abn12_code6", "ov_sabn12"), ("sub_duli4b_code6", "ov_duli4b"), ("sub_duli20cm_code6", "ov_duli20cm"), ("sub_core30_code6", "ov_core30")]:
        ps = set(zip(s5c["date"].astype(str), s5c[col].astype(str).str.zfill(6))) - {(d, "000000") for d in s5c["date"]}
        out[fl] = ps
    fc = pd.read_parquet(SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/final_candidates_ledger.parquet", columns=["pattern_id", "buy_date", "code6"])
    c3 = fc[fc["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"]
    out["ov_c3"] = set(zip(c3["buy_date"].astype(str), c3["code6"].astype(str).str.zfill(6)))
    m5b = pd.read_parquet(SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor/bigcap_anchor_trades.parquet", columns=["strategy_id", "buy_date", "code6"])
    m5b = m5b[m5b["strategy_id"] == "M5b_AbnCtrl_Expand_exS4_A14_T1"]
    out["ov_m5b"] = set(zip(m5b["buy_date"].astype(str), m5b["code6"].astype(str).str.zfill(6)))
    return out

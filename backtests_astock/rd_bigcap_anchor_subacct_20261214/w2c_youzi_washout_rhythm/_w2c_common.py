#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2c_common.py — Shared strict-PIT data, 5m loader, A1..A4/zdjk, and D15 evaluator for Track 2C."""
from __future__ import annotations

import json, math, os, pickle, sys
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
W2C_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w2c_youzi_washout_rhythm"
W2_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor"
W3_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt"
TRANS_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"
RD1_W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
LHB_PQ = SIM / "data/clean_lhb_5y.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"

for _p in (TRANS_DIR, RD1_W3, W3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402

PARQ_5M = [
    SIM / "data/all_strategies_5m_complete_pit.parquet",
    SIM / "data/cand_5m_bars_v15_complete.parquet",
    SIM / "data/wave2_s45_lowopen_5m_pit.parquet",
    SIM / "data/wave2_laiwuying_5m_pit.parquet",
    SIM / "data/wave2_paofu_20cm_5m_pit.parquet",
    SIM / "data/wave2_core30_dip_5m_pit.parquet",
    SIM / "data/wave2_intraday_5m_pit.parquet",
    SIM / "data/wave2_astock2_5m_pit.parquet",
]

WINDOWS_2C = [
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
    ("E25_26", "2025-01-01", "2026-12-11"),
]


def round_half_up_2(val: float) -> float:
    return math.floor(val * 100.0 + 0.5) / 100.0


def calc_zt_px(pre_close: float, mkt: str) -> float:
    if not (np.isfinite(pre_close) and pre_close > 0.0):
        return np.nan
    mult = 1.20 if mkt == "20cm" else 1.10
    return round_half_up_2(pre_close * mult)


def load_cal_and_idx() -> tuple[list[str], dict[str, dict[str, float]], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    idx_maps: dict[str, dict[str, float]] = {}
    for sym in ("sh000002", "sz399107", "sz399102", "sh000688", "sh000300"):
        mp = raw.get(sym) or {}
        idx_maps[sym] = {str(d)[:10]: float(v["close"] if isinstance(v, dict) else v) for d, v in mp.items()}
    c3_px = idx_maps["sh000300"]
    dts = sorted(d for d in c3_px if d >= "2021-01-04")
    c3_ret = {dts[i]: (c3_px[dts[i]] / c3_px[dts[i - 1]] - 1.0) for i in range(1, len(dts)) if c3_px[dts[i - 1]] > 0}
    return dts, idx_maps, c3_ret


def load_verified_5m_bars(
    need_pairs: set[tuple[str, str]],
    op_map: dict[tuple[str, str], float],
    cl_map: dict[tuple[str, str], float],
) -> dict[tuple[str, str], np.ndarray]:
    need_codes = {c for c, _ in need_pairs}
    bars: dict[tuple[str, str], np.ndarray] = {}
    for fp in PARQ_5M:
        if not fp.exists():
            continue
        if len(need_codes) <= 200:
            p5 = pq.read_table(
                fp,
                columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"],
                filters=[("c6", "in", sorted(need_codes))],
            ).to_pandas()
        else:
            p5 = pq.read_table(
                fp,
                columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"],
            ).to_pandas()
            p5 = p5[p5["c6"].astype(str).str.zfill(6).isin(need_codes)]
        if p5.empty:
            continue
        p5["c6"] = p5["c6"].astype(str).str.zfill(6)
        p5["date"] = p5["date"].astype(str).str[:10]
        p5 = p5.sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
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


def load_overlap_sets() -> dict[str, set[tuple[str, str]]]:
    with open(RD1_W3 / "s5_p13_baseline_cache.pkl", "rb") as f:
        s5 = pickle.load(f)
    s5_all = pd.concat([s5["v2_p13"], s5["v3_clean"]], ignore_index=True)
    s5_all["buy_date"] = s5_all["buy_date"].astype(str).str[:10]
    s5_all["code6"] = s5_all["code6"].astype(str).str.zfill(6)
    s5_sh = s5_all[s5_all["sid"] == "s_high"]
    s5_trig = s5_all[~s5_all["is_untrig"].fillna(False)]

    # Also full candidate pool of s_high from univ_full_pit
    u_sh = pq.read_table(
        SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns/_cache/univ_full_pit.parquet",
        columns=["date", "code6", "is_shigh_d1", "is_shigh_exact_pool", "is_abn12_pool"],
    ).to_pandas()
    u_sh["date"] = u_sh["date"].astype(str).str[:10]
    u_sh["code6"] = u_sh["code6"].astype(str).str.zfill(6)

    u_led = pd.read_parquet(W3_DIR / "subacct_unified_ledger.parquet")
    c3 = u_led[u_led["subacct_id"] == "A2_C3_AbnCtrl_A14"]
    m5b = u_led[u_led["subacct_id"] == "D1_M5b_exS4_A14_T1"]
    s4 = u_led[u_led["subacct_id"] == "A1_S4Pure_b35"]
    return {
        "s5_all_pool": set(zip(s5_all["buy_date"], s5_all["code6"])),
        "s5_trig": set(zip(s5_trig["buy_date"], s5_trig["code6"])),
        "s5_shigh": set(zip(s5_sh["buy_date"], s5_sh["code6"])),
        "univ_shigh_exact": set(zip(u_sh.loc[u_sh["is_shigh_exact_pool"].fillna(False), "date"], u_sh.loc[u_sh["is_shigh_exact_pool"].fillna(False), "code6"])),
        "univ_shigh_d1": set(zip(u_sh.loc[u_sh["is_shigh_d1"].fillna(False), "date"], u_sh.loc[u_sh["is_shigh_d1"].fillna(False), "code6"])),
        "abn12": set(zip(s4["buy_date"], s4["code6"])),
        "c3_a14": set(zip(c3["buy_date"], c3["code6"])),
        "m5b_a14": set(zip(m5b["buy_date"], m5b["code6"])),
    }
